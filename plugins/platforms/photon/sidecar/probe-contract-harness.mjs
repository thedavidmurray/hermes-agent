// Opt-in, unary-only diagnostic. Never starts Spectrum or consumes inbound.
// node probe-contract-harness.mjs <new-output.json>
import { readFile, stat, open, mkdir, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { parseEnv } from "node:util";
import { randomUUID, createHash } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import { cloud } from "@spectrum-ts/core";
import { createGrpcClient } from "@photon-ai/advanced-imessage/grpc";
import { createProbeMessageId, classifyProbeRejection } from "./stream-staleness.mjs";

const profile = "/Users/djm/.hermes/profiles/kilo";
const output = resolve(process.argv[2] ?? "");
if (!process.argv[2] || !output.endsWith(".json")) throw new Error("Supply a NEW .json output path");
await mkdir(dirname(output), { recursive: true });
// Exclusive marker deliberately survives crashes: no automatic repeat mint.
await (await open(`${output}.mint-consumed`, "wx", 0o600)).close();
const env = parseEnv(await readFile(`${profile}/.env`, "utf8"));
const projectId = env.PHOTON_PROJECT_ID;
const secret = env.PHOTON_PROJECT_SECRET;
if (createHash("sha1").update(projectId ?? "").digest("hex").slice(0, 8) !== "9df353c9") {
  throw new Error("Refusing non-authorized project");
}
const runtime = JSON.parse(await readFile(`${profile}/photon-sidecar.json`, "utf8"));
const logPath = `${profile}/logs/gateway.log`;
const startStat = await stat(logPath);
let logOffset = startStat.size;
const result = {
  authorization: "t_23e461b0 / Discord 1579326299296628869",
  project_sha1_prefix: "9df353c9", started_at: new Date().toISOString(),
  constraints: { token_exchanges: 0, inbound_subscriptions: 0, outbound_messages: 0, retries: false },
  candidates: [], health: [], gateway_events: [], live_session_effect: "UNMEASURED",
};
const sensitive = [projectId, secret, runtime.token].filter(Boolean);
function redact(value) {
  let text = String(value ?? "");
  for (const token of sensitive) text = text.split(token).join("[REDACTED]");
  return text.replace(/Bearer\s+\S+/gi, "Bearer [REDACTED]")
    .replace(/\+\d{7,15}/g, "[PHONE]")
    .replace(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi, "[EMAIL]");
}
function errorFields(err) {
  return {
    name: redact(err?.name), code: err?.code ?? null, grpcCode: err?.grpcCode ?? null,
    source: err?.source ?? null, requestId_present: Boolean(err?.requestId),
    message: redact(err?.message),
  };
}
async function save() { await writeFile(output, `${JSON.stringify(result, null, 2)}\n`, { mode: 0o600 }); }
async function health(label) {
  try {
    const response = await fetch("http://127.0.0.1:8794/healthz", {
      method: "POST", headers: { "x-hermes-sidecar-token": runtime.token },
      signal: AbortSignal.timeout(5000),
    });
    const body = await response.json();
    const sample = { label, at: new Date().toISOString(), status: response.status,
      ok: body.ok, state: body.stream?.state, stream_ok: body.stream?.ok,
      lastHealthyAt: body.stream?.lastHealthyAt ?? null };
    result.health.push(sample);
    return response.status === 200 && body.ok === true && body.stream?.ok === true;
  } catch (err) {
    result.health.push({ label, at: new Date().toISOString(), error: errorFields(err) });
    return false;
  }
}
async function scanLog() {
  const info = await stat(logPath);
  if (info.ino !== startStat.ino || info.size < logOffset) throw new Error("Gateway log rotated: coverage incomplete");
  const handle = await open(logPath, "r");
  try {
    const bytes = Buffer.alloc(info.size - logOffset);
    await handle.read(bytes, 0, bytes.length, logOffset);
    logOffset = info.size;
    for (const line of bytes.toString().split("\n")) {
      const kinds = [];
      if (/UNAUTHENTICATED/i.test(line)) kinds.push("UNAUTHENTICATED");
      if (/token.*refresh|refresh.*token/i.test(line)) kinds.push("token-refresh");
      if (/photon.*reconnect|reconnect.*photon/i.test(line)) kinds.push("photon-reconnect");
      if (/photon.*disconnect|disconnect.*photon/i.test(line)) kinds.push("photon-disconnect");
      if (kinds.length) result.gateway_events.push({ observed_at: new Date().toISOString(), kinds });
    }
  } finally { await handle.close(); }
}
async function readCandidate(client, label, id) {
  try {
    // Exactly one unary read. Never serialize a successful message body.
    await client.messages.get(id);
    result.candidates.push({ label, resolved: true, verdict: { alive: true, inconclusive: false } });
  } catch (err) {
    result.candidates.push({ label, error: errorFields(err), verdict: classifyProbeRejection(err) });
  }
  await save();
}
let client;
let negative;
let mintedAt;
try {
  if (!await health("before")) throw new Error("Live sidecar unhealthy before mint: refusing");
  result.constraints.token_exchanges = 1;
  mintedAt = Date.now();
  const tokens = await cloud.issueImessageTokens(projectId, secret);
  if (tokens.type !== "shared") throw new Error("Expected authorized shared project; refusing other client topology");
  sensitive.push(tokens.token);
  client = createGrpcClient({
    address: process.env.SPECTRUM_IMESSAGE_ADDRESS ?? "imessage.spectrum.photon.codes:443",
    token: tokens.token, tls: true, retry: false, timeout: 5000,
  });
  const uuid = randomUUID();
  await readCandidate(client, "lowercase-bare-uuid", uuid);
  await readCandidate(client, "uppercase-bare-uuid", uuid.toUpperCase());
  await readCandidate(client, "spectrum-resource-prefixed-uuid", `spc-msg-${uuid}`);
  await readCandidate(client, "actual-createProbeMessageId", createProbeMessageId());
  negative = createGrpcClient({ address: "127.0.0.1:1", token: "negative-control", tls: false, retry: false, timeout: 1000 });
  await readCandidate(negative, "unreachable-negative-control", `spc-msg-${randomUUID()}`);
} catch (err) {
  result.harness_error = errorFields(err);
} finally {
  await client?.close();
  await negative?.close();
  if (mintedAt) {
    const watchStart = Date.now();
    let allHealthy = true;
    do {
      await delay(10000);
      allHealthy = await health("watch") && allHealthy;
      try { await scanLog(); } catch (err) { result.watch_error = errorFields(err); allHealthy = false; }
      await save();
    } while (Date.now() - watchStart < 120000);
    const afterHealthy = await health("after");
    result.watch_duration_ms = Date.now() - watchStart;
    result.live_session_effect = !afterHealthy ? "DISCONNECTED_OR_UNHEALTHY_STOP_NO_REMINT"
      : !allHealthy || result.gateway_events.length || result.watch_error ? "EVENTS_OR_COVERAGE_CHANGE_REQUIRES_REVIEW"
      : "NO_OBSERVED_DISCONNECT_OR_AUTH_REFRESH_RECONNECT_DURING_2_MINUTE_WATCH";
  }
  result.finished_at = new Date().toISOString();
  await save();
}
process.stdout.write(JSON.stringify({ output, candidates: result.candidates, live_session_effect: result.live_session_effect }) + "\n");
process.exitCode = result.harness_error || result.watch_error || !result.candidates.some(x => x.label === "spectrum-resource-prefixed-uuid" && x.verdict.alive) ? 1 : 0;
