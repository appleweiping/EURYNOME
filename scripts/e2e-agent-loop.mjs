// End-to-end test of the whole EURYNOME agent loop: the built CLI talks to the
// scripted mock endpoint, invokes SCG localization + DUCS counterfactual branching,
// runs a real shell command, previews and applies a patch, verifies CDTO carved
// boundary probes, and lists side-git snapshots without polluting .git.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { runDemo, stripAnsi } from "./demo.mjs";

const demo = await runDemo({ keep: true });
try {
  const out = stripAnsi(demo.transcript);

  // Turn 1: SCG localization, failing test observation, and DUCS branching all run.
  assert.match(out, /scg_localize_faults done/);
  assert.match(out, /ducs_branch_control done/);
  assert.match(out, /execute_bash failed/);
  assert.match(out, /returns "hello-world-"/, "the mock quotes the real assertion output");

  // The edit is a preview until /apply.
  const patchId = out.match(/\/apply ([0-9a-f]{8})/)?.[1];
  assert.ok(patchId, "a patch preview id was printed");
  assert.match(out, new RegExp(`Applied patch ${patchId}`));
  const source = readFileSync(join(demo.workspace, "src", "slugify.mjs"), "utf8");
  assert.match(source, /replace\(\/\^-\+\|-\+\$\/g, ""\)/, "the patch reached the file");

  // Turn 2: CDTO carved boundary witness + native test suite both pass.
  assert.match(out, /cdto_verify_witnesses done/);
  assert.match(out, /Ran `node test\.mjs`: 2 tests passed/);

  // Two turns -> four side-git snapshots, and the user's workspace has no .git.
  assert.equal((out.match(/(pre|post)-turn:\d/g) ?? []).length, 4);
  assert.equal(existsSync(join(demo.workspace, ".git")), false);

  // The session was written, and the cost footer was rendered from usage data.
  assert.ok(existsSync(join(demo.home, "sessions", "demo.json")));
  assert.match(out, /\$\d+\.\d{4} · [\d.]+k tok · cache \d+%/);

  // Every request carried EURYNOME's tool definitions and system prompt.
  assert.ok(demo.requests.length >= 8);
  for (const request of demo.requests) {
    assert.equal(request.messages[0].role, "system");
    assert.ok(request.tools.some((tool) => tool.function.name === "edit_file"));
    assert.ok(request.tools.some((tool) => tool.function.name === "scg_localize_faults"));
    assert.ok(request.tools.some((tool) => tool.function.name === "cdto_verify_witnesses"));
    assert.ok(request.tools.some((tool) => tool.function.name === "ducs_branch_control"));
  }
} finally {
  demo.cleanup();
}

console.log("agent loop e2e ok");
