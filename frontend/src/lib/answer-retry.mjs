import { streamChat, failoverStreamChat } from "./llm.mjs";

const MARKER = "[[SEARCH]]";
export const HISTORY_INSTRUCTION =
  " Earlier turns of this conversation are included for context; use them to understand follow-up questions. Answer the current question using the sources supplied now, and do not copy an earlier answer when the current sources differ.";
const RETRY_INSTRUCTION =
  " Answer the current question directly from the sources supplied here. If the earlier conversation is not included, do not ask the user to repeat it. If the sources do not answer the question, say that you are not sure.";

export function failureReason(error) {
  const message = typeof error?.message === "string" ? error.message : "";
  const provider = /^Provider responded (\d{3})$/.exec(message);
  if (error?.contextLimit) return "provider_context_limit";
  if (provider) return "provider_" + provider[1];
  if (message === "Empty provider response") return "empty_answer";
  if (message === "Provider stream error") return "provider_stream_error";
  if (error?.name === "TimeoutError") return "timeout";
  if (error?.name === "AbortError") return "aborted";
  if (error instanceof TypeError && /fetch|network|terminated|socket/i.test(message)) return "network_error";
  return "internal_error";
}

// Never log questions, answers, tokens or provider response bodies.
export function logAnswerIssue(stage, errorOrReason, details = {}) {
  const reason = typeof errorOrReason === "string" ? errorOrReason : failureReason(errorOrReason);
  console.warn("[api/answer] " + JSON.stringify({ stage, reason, ...details }));
}

const normalize = (s) => String(s || "").normalize("NFKC").toLowerCase().replace(/\s+/g, " ").trim();

// Re-asking the same question should produce a fresh answer from current sources.
export function promptHistory(memory, question) {
  const current = normalize(question);
  return (memory || []).filter((turn) => normalize(turn.question) !== current);
}

export function reducedMessages(messages, error = null) {
  const first = { ...messages[0] };
  const last = messages.at(-1);
  const prior = messages.slice(1, -1);
  const reason = error ? failureReason(error) : "";
  const tooLarge = ["provider_400", "provider_413", "provider_422", "provider_context_limit"].includes(reason);

  const separator = ["\n\nTexts:\n", "\n\nScheme details:\n"].find((s) => first.content.includes(s));
  let head = separator ? first.content.slice(0, first.content.indexOf(separator)) : first.content;
  let rest = separator ? first.content.slice(first.content.indexOf(separator)) : "";
  head = head.replace(HISTORY_INSTRUCTION, " ").replace(RETRY_INSTRUCTION, "");
  head = head.replace(
    / If the supplied texts cannot answer the main question, begin your response with the exact marker \[\[SEARCH\]\] and then write the best answer you can\. Do not use this marker if the supplied texts adequately answer the main question or only a minor detail is missing\./g,
    "",
  );
  head += RETRY_INSTRUCTION;

  if (tooLarge && separator === "\n\nTexts:\n" && rest.length > 6000) {
    rest = rest.slice(0, 6000);
  }
  first.content = head + rest;

  // Keep a short previous question for follow-ups unless the prompt itself was too large.
  // Previous assistant answers are dropped so they cannot anchor the retry.
  let context = [];
  if (prior.length && !tooLarge) {
    const previous = [...prior].reverse().find((m) => m.role === "user");
    if (previous) context = [{ role: "user", content: previous.content.slice(0, 300) }];
  }
  return [first, ...context, last];
}

function abortableDelay(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason || Error("aborted"));
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    function onAbort() {
      clearTimeout(timer);
      reject(signal.reason || Error("aborted"));
    }
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export function retryingChat({ config, signal, requestSignal, maxTokens = 800 }) {
  let retried = false;
  let retryError = null;
  let activeConfig = config;

  return {
    get retried() {
      return retried;
    },
    async *stream(messages, { stage = "generation", allowSearchMarker = false, forceRetry = false, fallbackError = null } = {}) {
      let current = retried ? reducedMessages(messages, retryError) : messages;
      if (forceRetry) {
        if (retried) throw fallbackError || Error("Empty provider response");
        retried = true;
        retryError = fallbackError || Error("Empty provider response");
        logAnswerIssue(stage, retryError, { retry: true, historyMessages: Math.max(0, messages.length - 2) });
        current = reducedMessages(messages, retryError);
      }
      for (;;) {
        let collected = "";
        let emitted = false;
        try {
          let streamMessages = current;
          const chatStream = activeConfig?.fallback
            ? failoverStreamChat({
                maxTokens,
                get messages() { return streamMessages; },
                config: activeConfig,
                signal,
                stage,
                allowSearchMarker,
                onFailover: () => { retried = true; },
                fallbackContext: (error) => {
                  retryError = error;
                  activeConfig = config.fallback;
                  if (["provider_400", "provider_413", "provider_422", "provider_context_limit"].includes(failureReason(error)))
                    streamMessages = reducedMessages(messages, error);
                },
              })
            : streamChat({ maxTokens, messages: current, config: activeConfig, signal });
          for await (const part of chatStream) {
            if (part.type === "reset") {
              collected = "";
              emitted = false;
              yield part;
              continue;
            }
            if (part.type === "token") {
              collected += part.text;
              emitted = true;
            }
            yield part;
          }
          const usable = collected.replaceAll(MARKER, "").trim();
          const asksForSearch = allowSearchMarker && collected.trimStart().startsWith(MARKER);
          if (!usable && !asksForSearch) throw Error("Empty provider response");
          return;
        } catch (error) {
          const reason = failureReason(error);
          const canRetry =
            !retried &&
            !error?.failoverExhausted &&
            !signal?.aborted &&
            !requestSignal?.aborted &&
            reason !== "provider_401" &&
            reason !== "provider_403";
          logAnswerIssue(stage, error, {
            retry: canRetry,
            historyMessages: Math.max(0, messages.length - 2),
          });
          if (!canRetry) throw error;
          retried = true;
          retryError = error;
          if (error?.retryAfter > 0 && error.retryAfter <= 2) {
            await abortableDelay(error.retryAfter * 1000, signal);
          }
          if (emitted) yield { type: "reset" };
          current = reducedMessages(messages, error);
        }
      }
    },
  };
}
