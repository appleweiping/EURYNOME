// Stand-in OpenAI-compatible chat-completions server for EURYNOME's deterministic
// offline E2E loop test (scripts/e2e-agent-loop.mjs) and terminal demo (scripts/demo.mjs).
//
// All tool executions (scg_localize_faults, ducs_branch_control, cdto_verify_witnesses,
// execute_bash, read_file, edit_file) are 100% REAL inside the EURYNOME CLI;
// only the LLM token stream is scripted for zero-key offline reproducibility.

import { createServer } from "node:http";
import { pathToFileURL } from "node:url";

export function slugifyScenario(messages) {
  const lastUser = findLastIndex(messages, (m) => m.role === "user");
  const userText = textOf(messages[lastUser]?.content).toLowerCase();
  const turn = messages.slice(lastUser + 1);
  const toolResults = turn.filter((m) => m.role === "tool").map((m) => textOf(m.content));
  const step = turn.filter((m) => m.role === "assistant").length;

  if (/fail|bug|fix/.test(userText)) {
    if (step === 0) return toolCall("scg_localize_faults", { query: "test.mjs slugify trailing dash failure", top_k: 4 });
    if (step === 1) return toolCall("execute_bash", { command: "node test.mjs" });
    if (step === 2) {
      return toolCall("ducs_branch_control", {
        action: "fork",
        name: "canonical-edge-trim",
        hypothesis: "Trim leading/trailing separator runs via ^-+|-+$ after non-alphanumeric collapse",
      });
    }
    if (step === 3) return toolCall("read_file", { path: "src/slugify.mjs" });
    if (step === 4) {
      return toolCall("edit_file", {
        path: "src/slugify.mjs",
        old_string: '    .replace(/[^a-z0-9]+/g, "-");',
        new_string: '    .replace(/[^a-z0-9]+/g, "-")\n    .replace(/^-+|-+$/g, "");',
      });
    }
    const actual = toolResults[1]?.match(/actual: '([^']*)'/)?.[1];
    const patchId = toolResults[4]?.match(/Patch preview created: (\S+)/)?.[1] ?? "(see /patches)";
    return text(
      [
        actual
          ? `SCG localized \`src/slugify.mjs::slugify\`; \`node test.mjs\` fails because slugify("Hello, World!") returns "${actual}".`
          : "`node test.mjs` fails on the first assertion.",
        "Forked DUCS counterfactual branch `B2 (canonical-edge-trim)`: collapsing non-alphanumeric runs leaves edge hyphens untrimmed.",
        "",
        `Prepared patch ${patchId} stripping leading and trailing hyphen runs (\`/^-+|-+$/g\`).`,
        `Review with /patches, then /apply ${patchId}.`,
      ].join("\n"),
    );
  }

  if (/test|again|re-?run|verify/.test(userText)) {
    if (step === 0) {
      return toolCall("cdto_verify_witnesses", {
        predicted_confidence: 0.95,
        witnesses: [
          { id: "W_pub_suite", kind: "fail_to_pass", command: "node test.mjs", description: "public suite" },
          {
            id: "W_carve_boundary",
            kind: "boundary_probe",
            command: "node --input-type=module -e 'import assert from \"node:assert/strict\"; import { slugify } from \"./src/slugify.mjs\"; assert.equal(slugify(\"---Multiple___Punctuation!!!\"), \"multiple-punctuation\");'",
            description: "carved boundary probe against narrow punctuation overfitting",
          },
        ],
      });
    }
    if (step === 1) return toolCall("execute_bash", { command: "node test.mjs" });
    const output = (toolResults[1] ?? "").trim().split("\n")[0];
    return text(
      `CDTO certified all witnesses (a_k = 1.00, boundary probe PASS). Ran \`node test.mjs\`: ${output}`,
    );
  }

  return text("EURYNOME scripted demo endpoint ready. Try: \"test.mjs fails, find the bug and fix it\".");
}

export function startMockDeepSeek({ port = 0, policy = slugifyScenario } = {}) {
  const requests = [];
  let previousPrompt = "";
  let callCount = 0;

  const server = createServer((req, res) => {
    if (req.method !== "POST" || !req.url?.endsWith("/chat/completions")) {
      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: { type: "not_found", message: "mock only serves /chat/completions" } }));
      return;
    }
    let body = "";
    req.setEncoding("utf8");
    req.on("data", (chunk) => (body += chunk));
    req.on("end", () => {
      let request;
      try {
        request = JSON.parse(body);
      } catch {
        res.writeHead(400, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: { type: "invalid_json" } }));
        return;
      }
      requests.push(request);
      const message = policy(request.messages ?? []);

      const prompt = JSON.stringify(request.messages ?? []);
      const shared = commonPrefixLength(prompt, previousPrompt);
      previousPrompt = prompt;
      const promptTokens = Math.ceil(prompt.length / 4);
      const hitTokens = Math.floor(shared / 4);
      const completionTokens = Math.ceil(JSON.stringify(message).length / 4);

      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        JSON.stringify({
          id: `mock-${++callCount}`,
          object: "chat.completion",
          model: request.model,
          choices: [{ index: 0, message, finish_reason: message.tool_calls ? "tool_calls" : "stop" }],
          usage: {
            prompt_tokens: promptTokens,
            completion_tokens: completionTokens,
            prompt_cache_hit_tokens: hitTokens,
            prompt_cache_miss_tokens: promptTokens - hitTokens,
          },
        }),
      );
    });
  });

  return new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(port, "127.0.0.1", () => {
      const address = server.address();
      resolve({
        url: `http://127.0.0.1:${address.port}`,
        requests,
        close: () => new Promise((done) => server.close(() => done())),
      });
    });
  });
}

function toolCall(name, args) {
  return {
    role: "assistant",
    content: null,
    tool_calls: [{ id: `call_${name}_${Math.random().toString(36).slice(2, 8)}`, type: "function", function: { name, arguments: JSON.stringify(args) } }],
  };
}

function text(content) {
  return { role: "assistant", content };
}

function textOf(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) return content.map((block) => block.text ?? "").join(" ");
  return "";
}

function findLastIndex(items, predicate) {
  for (let index = items.length - 1; index >= 0; index--) if (predicate(items[index])) return index;
  return -1;
}

function commonPrefixLength(a, b) {
  const max = Math.min(a.length, b.length);
  let index = 0;
  while (index < max && a.charCodeAt(index) === b.charCodeAt(index)) index++;
  return index;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  const port = Number(process.argv[2] ?? 7979);
  const mock = await startMockDeepSeek({ port });
  console.log(`mock EURYNOME endpoint on ${mock.url} (scripted, no real model)`);
  console.log(`try: EURYNOME_API_KEY=mock EURYNOME_BASE_URL=${mock.url} eurynome --cwd <demo workspace>`);
}
