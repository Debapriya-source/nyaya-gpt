// Provider-neutral streaming client for OpenAI-compatible chat completions.
import { redactText } from "./redact.mjs";

const GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai";
const GROQ_BASE_URL = "https://api.groq.com/openai/v1";

export function providerName(config) {
  if (config?.gemini) return "gemini";
  if (config?.groq) return "groq";
  return "custom";
}

export function logProvider(stage, config, details = {}) {
  console.info("[llm] " + JSON.stringify({
    stage,
    provider: providerName(config),
    model: config.model,
    ...details,
  }));
}

export function llmConfig(env = process.env) {
  const baseURL = ((env.LLM_BASE_URL || GROQ_BASE_URL).trim()).replace(/\/+$/, "");
  const gemini = /^https:\/\/generativelanguage\.googleapis\.com(?:\/|$)/.test(baseURL);
  const groq = /(^|\/\/|\.)groq\.com/.test(baseURL);
  // Never send one provider's key to another provider.
  const apiKey = gemini
    ? (env.LLM_API_KEY || env.GEMINI_API_KEY || "").trim()
    : env.LLM_API_KEY || env.GROQ_API_KEY || "";
  const model = gemini
    ? (env.LLM_MODEL || "gemini-3.5-flash-lite").trim()
    : env.LLM_MODEL || env.GROQ_MODEL || "openai/gpt-oss-20b";
  const showReasoning = !/^(0|false|off|no)$/i.test(env.LLM_SHOW_REASONING ?? "1");
  const config = { baseURL, apiKey, model, showReasoning, groq };
  if (gemini) config.gemini = true;
  if (gemini && env.GROQ_API_KEY) {
    config.fallback = {
      baseURL: GROQ_BASE_URL,
      apiKey: env.GROQ_API_KEY,
      model: env.GROQ_MODEL || "openai/gpt-oss-20b",
      showReasoning,
      groq: true,
    };
  } else if (groq && env.GEMINI_API_KEY) {
    config.fallback = {
      baseURL: GEMINI_BASE_URL,
      apiKey: env.GEMINI_API_KEY.trim(),
      model: env.GEMINI_MODEL || "gemini-3.5-flash-lite",
      showReasoning,
      groq: false,
      gemini: true,
    };
  }
  return config;
}

export function answersConfigured(env = process.env) {
  const { apiKey, baseURL } = llmConfig(env);
  const code = env.NYAYA_ACCESS_CODE || "";
  // Local servers such as Ollama need no key.
  const local = /^https?:\/\/(localhost|127\.0\.0\.1)(:|\/|$)/.test(baseURL);
  return Boolean((apiKey || local) && code.length >= 20);
}

function redactDeep(value) {
  if (typeof value === "string") return redactText(value);
  if (Array.isArray(value)) return value.map(redactDeep);
  if (value && typeof value === "object")
    return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, redactDeep(v)]));
  return value;
}

// Non-streaming JSON-mode completion using the same provider and model settings.
async function singleJsonChat({ system, data, signal, config = llmConfig(), maxTokens = 1200, titleMode = null, jsonSchema = null, includeMemory = false }) {
  const body = {
    model: config.model,
    temperature: 0.2,
    max_completion_tokens: Math.min(maxTokens, 1200),
    stream: false,
    response_format: { type: "json_object" },
    messages: [
      { role: "system", content: system },
      { role: "user", content: JSON.stringify(redactDeep(data)) },
    ],
  };
  if (config.groq && /gpt-oss/.test(config.model) && jsonSchema) {
    body.response_format = { type: "json_schema", json_schema: jsonSchema };
  } else if (config.groq && /gpt-oss/.test(config.model)) {
    body.response_format = {
      type: "json_schema",
      json_schema: {
        name: "matter_preparation",
        strict: true,
        schema: {
          type: "object",
          properties: {
            steps: { type: "array", items: { type: "string" } },
            summary: { type: "array", items: { type: "string" } },
          },
          required: ["steps", "summary"],
          additionalProperties: false,
        },
      },
    };
  }
  if (config.groq && /gpt-oss/.test(config.model) && includeMemory && !jsonSchema) {
    const schema = body.response_format.json_schema.schema;
    schema.properties.memories = {
      type: "array",
      items: {
        type: "object",
        properties: {
          category: { type: "string" },
          content: { type: "string" },
        },
        required: ["category", "content"],
        additionalProperties: false,
      },
    };
    schema.required = [...new Set([...schema.required, "memories"])];
  }
  if (config.groq && /gpt-oss/.test(config.model) && titleMode) {
    const schema = body.response_format.json_schema.schema;
    if (titleMode === "only") {
      schema.properties = { title: { type: "string" } };
      schema.required = ["title"];
      body.response_format.json_schema.name = "matter_title";
    } else {
      schema.properties.title = { type: "string" };
      schema.required.push("title");
    }
  }
  if (config.gemini) body.reasoning_effort = "minimal";
  // GPT-OSS does not support reasoning_format; the final answer is read from content only.
  if (config.groq && /gpt-oss/.test(config.model)) body.reasoning_effort = "low";
  const headers = { "Content-Type": "application/json" };
  if (config.apiKey) headers.Authorization = "Bearer " + config.apiKey;
  const response = await fetch(config.baseURL + "/chat/completions", {
    method: "POST",
    cache: "no-store",
    signal,
    headers,
    body: JSON.stringify(body),
  });
  if (!response.ok) throw Error("Provider responded " + response.status);
  const json = await response.json();
  const content = json.choices?.[0]?.message?.content;
  if (typeof content !== "string" || !content.trim()) throw Error("Empty provider response");
  return JSON.parse(content.trim().replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, ""));
}

// Yields { type: "reasoning" | "token", text } from an SSE chat completion stream.
async function* singleStreamChat({ messages, signal, config = llmConfig(), maxTokens = 900 }) {
  const body = {
    model: config.model,
    temperature: 0.2,
    max_completion_tokens: maxTokens,
    stream: true,
    // Defence in depth: user and assistant turns are redacted again here, so
    // personal identifiers never leave for the provider even if a caller forgets.
    // System messages hold the legal texts and are left as they are.
    messages: Array.isArray(messages)
      ? messages.map((m) =>
          m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string"
            ? { ...m, content: redactText(m.content) }
            : m,
        )
      : messages,
  };
  if (config.groq) {
    body.reasoning_format = config.showReasoning ? "parsed" : "hidden";
    if (/gpt-oss/.test(config.model)) body.reasoning_effort = "low";
  }
  if (config.gemini) body.reasoning_effort = "minimal";
  const headers = { "Content-Type": "application/json" };
  if (config.apiKey) headers.Authorization = "Bearer " + config.apiKey;
  const response = await fetch(config.baseURL + "/chat/completions", {
    method: "POST",
    cache: "no-store",
    signal,
    headers,
    body: JSON.stringify(body),
  });
  if (!response.ok || !response.body) {
    const error = Error("Provider responded " + response.status);
    if (response.status === 400 || response.status === 413 || response.status === 429) {
      try {
        const body = await response.text();
        if (/context[_ ]length|context window|too many tokens|request too large|reduce the length|tokens per minute/i.test(body))
          error.contextLimit = true;
      } catch {}
    } else {
      try { await response.body?.cancel(); } catch {}
    }
    if (response.status === 429) {
      const retryAfter = Number(response.headers.get("retry-after"));
      if (Number.isFinite(retryAfter) && retryAfter > 0) error.retryAfter = retryAfter;
    }
    throw error;
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const parse = function* (line) {
    line = line.trim();
    if (!line.startsWith("data:")) return;
    const data = line.slice(5).trim();
    if (!data || data === "[DONE]") return;
    let json;
    try {
      json = JSON.parse(data);
    } catch {
      return;
    }
    if (json.error) throw Error("Provider stream error");
    const delta = json.choices?.[0]?.delta || {};
    const reasoning = delta.reasoning ?? delta.reasoning_content;
    if (typeof reasoning === "string" && reasoning)
      yield { type: "reasoning", text: reasoning };
    if (typeof delta.content === "string" && delta.content)
      yield { type: "token", text: delta.content };
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) yield* parse(line);
  }
  buffer += decoder.decode();
  if (buffer) yield* parse(buffer);
}

function issueName(error) {
  const message = String(error?.message || "");
  if (/^Provider responded \d{3}$/.test(message)) return message.replace("Provider responded ", "provider_");
  if (message === "Empty provider response") return "empty_answer";
  if (message === "Provider stream error") return "provider_stream_error";
  if (error?.name === "TimeoutError") return "timeout";
  if (error?.name === "SyntaxError") return "invalid_response";
  if (error instanceof TypeError) return "network_error";
  return "provider_error";
}

export function canFailover(error, signal) {
  if (signal?.aborted) return false;
  const message = String(error?.message || "");
  const status = /^Provider responded (\d{3})$/.exec(message);
  if (status) {
    const code = Number(status[1]);
    return code === 429 || code >= 500 || [400, 401, 403, 404, 408, 413, 422].includes(code);
  }
  if (["Empty provider response", "Provider stream error"].includes(message)) return true;
  if (error?.name === "TimeoutError" || error?.name === "SyntaxError") return true;
  return error instanceof TypeError;
}

function attemptSignal(signal, ms) {
  const controller = new AbortController();
  let timer;
  let timedOut = false;
  const arm = () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort(new DOMException("Provider timed out", "TimeoutError"));
    }, ms);
  };
  arm();
  return {
    signal: signal ? AbortSignal.any([signal, controller.signal]) : controller.signal,
    arm,
    stop: () => clearTimeout(timer),
    error: (error) =>
      timedOut && !signal?.aborted
        ? new DOMException("Provider timed out", "TimeoutError")
        : error,
  };
}

// Hide inline Gemini thought blocks, including tags split across stream chunks.
export function thoughtFilter(emit) {
  let buffer = "";
  let hidden = false;
  let started = false;
  const opens = ["<thought>", "<think>"];
  const closes = ["</thought>", "</think>"];
  return {
    push(text) {
      buffer += text;
      for (;;) {
        if (!buffer) return;
        if (hidden) {
          const matches = closes
            .map((tag) => ({ tag, index: buffer.indexOf(tag) }))
            .filter((m) => m.index >= 0)
            .sort((a, b) => a.index - b.index);
          if (matches.length) {
            const m = matches[0];
            buffer = buffer.slice(m.index + m.tag.length);
            hidden = false;
            continue;
          }
          const keep = closes.reduce((n, tag) => {
            for (let i = 1; i < tag.length; i++)
              if (buffer.endsWith(tag.slice(0, i))) return Math.max(n, i);
            return n;
          }, 0);
          buffer = keep ? buffer.slice(-keep) : "";
          return;
        }
        if (!started) {
          const trimmed = buffer.trimStart();
          const open = opens.find((tag) => trimmed.startsWith(tag));
          if (open) {
            buffer = trimmed.slice(open.length);
            hidden = true;
            continue;
          }
          if (!trimmed || opens.some((tag) => tag.startsWith(trimmed))) return;
          // Preserve ordinary leading whitespace only if it was already part of the text.
        }
        const positions = opens.map((tag) => buffer.indexOf(tag)).filter((i) => i >= 0);
        if (positions.length) {
          const i = Math.min(...positions);
          if (i > 0) {
            emit(buffer.slice(0, i));
            started = true;
          }
          const tag = opens.find((t) => buffer.startsWith(t, i));
          buffer = buffer.slice(i + tag.length);
          hidden = true;
          continue;
        }
        let keep = 0;
        for (const tag of opens)
          for (let i = 1; i < tag.length; i++)
            if (buffer.endsWith(tag.slice(0, i))) keep = Math.max(keep, i);
        const out = keep ? buffer.slice(0, -keep) : buffer;
        buffer = keep ? buffer.slice(-keep) : "";
        if (out) {
          emit(out);
          started = true;
        }
        return;
      }
    },
    finish() {
      if (!hidden && buffer) emit(buffer);
      buffer = "";
    },
  };
}

export async function* streamChat(options) {
  const config = options.config || llmConfig();
  const single = singleStreamChat(options);
  if (!config.gemini) {
    yield* single;
    return;
  }
  let pending = [];
  const filter = thoughtFilter((text) => pending.push({ type: "token", text }));
  try {
    for await (const part of single) {
      if (part.type === "token") filter.push(part.text);
      // Gemini thought summaries are internal planning notes; do not display them.
      for (const item of pending) yield item;
      pending = [];
    }
    filter.finish();
    for (const item of pending) yield item;
  } finally {
    try { await single.return(); } catch {}
  }
}

function reportFailover(stage, config, error) {
  console.warn("[llm] " + JSON.stringify({
    stage,
    failover: true,
    from: providerName(config),
    to: providerName(config.fallback),
    reason: issueName(error),
    ...(/^[A-Z_0-9]{3,60}$/.test(String(error?.cause?.code || ""))
      ? { code: error.cause.code }
      : {}),
  }));
  error.failoverExhausted = true;
}

export async function* failoverStreamChat(options) {
  const config = options.config || llmConfig();
  const stage = options.stage || "generation";
  const providers = [config, ...(config.fallback ? [config.fallback] : [])];
  for (let i = 0; i < providers.length; i++) {
    const current = providers[i];
    const primary = i === 0 && providers.length > 1;
    const attempt = config.fallback
      ? attemptSignal(options.signal, primary ? (config.primaryTimeoutMs || 12000) : 50000)
      : null;
    let emitted = false;
    let collected = "";
    try {
      for await (const part of streamChat({
        ...options,
        messages: options.messages,
        config: current,
        signal: attempt ? attempt.signal : options.signal,
      })) {
        if (part.type === "token") {
          collected += part.text;
          emitted = true;
          if (attempt) attempt.arm();
        }
        yield part;
      }
      if (config.fallback && !collected.replaceAll("[[SEARCH]]", "").trim()) {
        const asksForSearch = options.allowSearchMarker && collected.trimStart().startsWith("[[SEARCH]]");
        if (!asksForSearch) throw Error("Empty provider response");
      }
      logProvider(stage, current, { answered: true, fallback: i > 0 });
      return;
    } catch (raw) {
      const error = attempt ? attempt.error(raw) : raw;
      if (!primary || !canFailover(error, options.signal)) {
        if (config.fallback && error && typeof error === "object") error.failoverExhausted = true;
        throw error;
      }
      reportFailover(stage, config, error);
      options.onFailover?.(current);
      options.fallbackContext?.(error);
      if (emitted) yield { type: "reset" };
    } finally {
      attempt?.stop();
    }
  }
}

function withTimeoutWrapper(signal, ms, fn) {
  const attempt = attemptSignal(signal, ms);
  return fn(attempt.signal)
    .then(
      (value) => value,
      (error) => { throw attempt.error(error); },
    )
    .finally(() => attempt.stop());
}

async function withProviders({ config, signal, stage }, call) {
  if (!config.fallback) {
    const result = await call(config, signal);
    logProvider(stage, config, { answered: true, fallback: false });
    return result;
  }
  try {
    const result = await withTimeoutWrapper(
      signal,
      config.primaryTimeoutMs || (stage === "topic" ? 4000 : 10000),
      (attempt) => call(config, attempt),
    );
    logProvider(stage, config, { answered: true, fallback: false });
    return result;
  } catch (error) {
    if (!canFailover(error, signal)) {
      if (error && typeof error === "object") error.failoverExhausted = true;
      throw error;
    }
    reportFailover(stage, config, error);
  }
  try {
    const result = await call(config.fallback, signal);
    logProvider(stage, config.fallback, { answered: true, fallback: true });
    return result;
  } catch (error) {
    if (error && typeof error === "object") error.failoverExhausted = true;
    throw error;
  }
}

export async function jsonChat(options) {
  const config = options.config || llmConfig();
  return withProviders(
    { config, signal: options.signal, stage: options.stage || "prepare" },
    (current, signal) => singleJsonChat({ ...options, config: current, signal }),
  );
}

export async function topicChat({ system, question, signal, config = llmConfig() }) {
  return withProviders({ config, signal, stage: "topic" }, async (current, attempt) => {
    const body = {
      model: current.model,
      temperature: 0,
      max_completion_tokens: current.gemini ? 256 : 32,
      messages: [
        { role: "system", content: system },
        { role: "user", content: redactText(question) },
      ],
    };
    if (current.gemini) body.reasoning_effort = "minimal";
    const headers = { "Content-Type": "application/json" };
    if (current.apiKey) headers.Authorization = "Bearer " + current.apiKey;
    const response = await fetch(current.baseURL + "/chat/completions", {
      method: "POST",
      cache: "no-store",
      signal: attempt,
      headers,
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      try { await response.body?.cancel(); } catch {}
      throw Error("Provider responded " + response.status);
    }
    const answer = (await response.json()).choices?.[0]?.message?.content;
    if (typeof answer !== "string" || !answer.trim()) throw Error("Empty provider response");
    return answer.trim();
  });
}
