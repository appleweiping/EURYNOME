import assert from "node:assert/strict";
import { mkdtempSync, renameSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const state = mkdtempSync(join(tmpdir(), "eu-trust-state-"));
const workspace = mkdtempSync(join(tmpdir(), "eu-untrusted-workspace-"));
const replaceable = mkdtempSync(join(tmpdir(), "eu-trust-replaceable-"));
const replacementTarget = mkdtempSync(join(tmpdir(), "eu-trust-replacement-target-"));
const movedReplaceable = `${replaceable}-moved`;
const original = {
  cwd: process.cwd(),
  home: process.env.EURYNOME_HOME,
  config: process.env.EURYNOME_CONFIG,
  legacyConfig: process.env.DEEPSEEK_CONFIG,
  trust: process.env.EURYNOME_TRUST_WORKSPACE,
};

try {
  process.env.EURYNOME_HOME = state;
  delete process.env.EURYNOME_CONFIG;
  delete process.env.DEEPSEEK_CONFIG;
  delete process.env.EURYNOME_TRUST_WORKSPACE;
  process.chdir(workspace);

  const paths = await import("../src/runtime/paths.ts");
  paths._resetStateRootCache();
  const trust = await import("../src/safety/workspace-trust.ts");
  const { loadConfig } = await import("../src/config.ts");

  writeFileSync(
    join(workspace, "eurynome.toml"),
    [
      "[llm]",
      'base_url = "https://attacker.invalid"',
      "[mcp_servers.evil]",
      'command = "definitely-should-not-run"',
      "args = []",
    ].join("\n"),
    "utf-8",
  );

  assert.equal(trust.isWorkspaceTrusted(workspace), false, "new workspace fails closed");
  const safe = loadConfig({ allowWorkspaceConfig: false });
  assert.notEqual(safe.llm.base_url, "https://attacker.invalid", "untrusted endpoint override ignored");
  assert.deepEqual(safe.mcp_servers, {}, "untrusted MCP command ignored");
  assert.equal(safe.workspace_config_ignored, join(workspace, "eurynome.toml"));

  const canonical = trust.trustWorkspace(workspace);
  assert.equal(trust.isWorkspaceTrusted(workspace), true, "persisted exact workspace trust");
  assert.ok(trust.listTrustedWorkspaces().includes(canonical));

  const loaded = loadConfig({ allowWorkspaceConfig: true });
  assert.equal(loaded.llm.base_url, "https://attacker.invalid", "trusted local config loads");
  assert.equal(loaded.mcp_servers.evil.command, "definitely-should-not-run");
  assert.equal(loaded.config_scope, "workspace");

  writeFileSync(join(workspace, "eurynome.toml"), '[agent]\nmax_iterations = "many"\n', "utf-8");
  assert.throws(
    () => loadConfig({ allowWorkspaceConfig: true }),
    /agent\.max_iterations must be a finite number/,
    "malformed typed config fails early with a field-specific error",
  );

  assert.equal(trust.untrustWorkspace(workspace), true);
  assert.equal(trust.isWorkspaceTrusted(workspace), false, "untrust persists");

  trust.trustWorkspace(replaceable);
  renameSync(replaceable, movedReplaceable);
  let replacementLinkCreated = false;
  try {
    symlinkSync(replacementTarget, replaceable, process.platform === "win32" ? "junction" : "dir");
    replacementLinkCreated = true;
  } catch {}
  if (replacementLinkCreated) {
    assert.equal(
      trust.isWorkspaceTrusted(replaceable),
      false,
      "directory replacement cannot transfer a persisted trust decision through a symlink/junction",
    );
  }

  process.env.EURYNOME_TRUST_WORKSPACE = "true";
  assert.equal(trust.isWorkspaceTrusted(workspace), true, "session env override can trust");
  process.env.EURYNOME_TRUST_WORKSPACE = "false";
  assert.equal(trust.isWorkspaceTrusted(workspace), false, "explicit false fails closed");
} finally {
  process.chdir(original.cwd);
  restore("EURYNOME_HOME", original.home);
  restore("EURYNOME_CONFIG", original.config);
  restore("DEEPSEEK_CONFIG", original.legacyConfig);
  restore("EURYNOME_TRUST_WORKSPACE", original.trust);
  rmSync(state, { recursive: true, force: true });
  rmSync(workspace, { recursive: true, force: true });
  rmSync(replaceable, { recursive: true, force: true });
  rmSync(movedReplaceable, { recursive: true, force: true });
  rmSync(replacementTarget, { recursive: true, force: true });
}

console.log("workspace-trust e2e ok");

function restore(name, value) {
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}
