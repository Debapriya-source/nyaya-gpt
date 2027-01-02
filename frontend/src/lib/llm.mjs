// Provider-neutral streaming client for OpenAI-compatible chat completions.
import { redactText } from "./redact.mjs";

export function llmConfig(env = process.env) {
  const baseURL = (env.LLM_BASE_URL || "https://api.groq.com/openai/v1").replace(/\/+$/, "");
  const apiKey = env.LLM_API_KEY || env.GROQ_API_KEY || "";
  const model = env.LLM_MODEL || env.GROQ_MODEL || "openai/gpt-oss-20b";
  const showReasoning = !/^(0|false|off|no)$/i.test(env.LLM_SHOW_REASONING ?? "1");
  return { baseURL, apiKey, model, showReasoning, groq: /(^|\/\/|\.)groq\.com/.test(baseURL) };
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
export async function jsonChat({ system, data, signal, config = llmConfig(), maxTokens = 1200, titleMode = null }) {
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
  if (config.groq && /gpt-oss/.test(config.model)) {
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
export async function* streamChat({ messages, signal, config = llmConfig(), maxTokens = 900 }) {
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
