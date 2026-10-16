// ComfyLink — workflow catalog sync (manual, user-driven).
//
// The browser extension is the ONLY place that can convert ComfyUI's saved
// UI-graph workflows (nodes/links) into the API prompt format the App needs
// (graphToPrompt). So the browser drives sync: the user opens "Manage
// workflows", picks the ones to upload, and we convert the chosen ones on the
// spot, assemble a manifest, and POST both manifest + blobs to the Python
// plugin (POST /comfylink/sync). Python holds the device token and pushes
// everything to R2 — the browser NEVER sees the token.
//
// This is MANUAL by design. The previous version auto-synced ALL workflows in
// the background (focus / 60s interval / guessed save event / post-pair), which
// was unreliable (depended on the page being open + focused, the save event
// name was a guess, offscreen conversion is finicky) → users reported "my
// workflow updates never show up". Now upload is an explicit click: reliable,
// converted on the spot, failures visible immediately.
//
// IMPORTANT: the manifest we POST contains ONLY the workflows the user selected
// (not every workflow on disk). That is exactly what the App browses, so the
// App shows the user's chosen set. Already-uploaded items are default-checked in
// the UI so they stay in the manifest unless the user deliberately drops them.
//
// Contract: app/docs/workflow-sync.md (manifest schema lines 17-34).
//
// VERIFIED ComfyUI frontend API shapes (confirmed from official
// Comfy-Org/ComfyUI_frontend source on 2026-06-19):
//   - app.api.listUserDataFullInfo(dir) -> [{path,size,modified}], where
//     `path` is RELATIVE to `dir` (e.g. "subdir/My Workflow.json"). It does
//     GET /userdata?dir=...&recurse=true&split=false&full_info=true.
//   - app.api.getUserData(file) -> Promise<Response>, GET
//     /userdata/${encodeURIComponent(file)}. `file` is relative to the user
//     data root, so for workflows the path must be joined as
//     "workflows/" + path.
//   - app.graphToPrompt(graph = this.rootGraph) -> {workflow, output} where
//     `output` is the API prompt { "<nodeId>": {class_type, inputs, _meta} }.
//     It accepts a graph argument, enabling offscreen conversion.
//   - LiteGraph is a global (window.LiteGraph). Offscreen conversion:
//       const g = new LiteGraph.LGraph(); g.configure(uiGraphJson);
//       const { output } = await app.graphToPrompt(g);
//
// Prefer `app.api`, fall back to the standalone `api` module.
import { app } from "../../scripts/app.js";
import { api as apiFallback } from "../../scripts/api.js";

// localStorage key for the last successfully-uploaded manifest. One ComfyUI can
// be paired to several accounts at once, and an upload targets a SET of accounts
// (the ones checked in the panel) — so the "uploaded" flags are an ACCOUNT-LEVEL
// fact, not machine-level. Each account gets its own key, scoped by backend_id,
// so the UI reflects what THAT account has actually received. The list UI shows
// the INTERSECTION across the currently-checked accounts.
const LAST_MANIFEST_PREFIX = "comfylink.lastManifest";
function manifestKey(backendId) {
  return `${LAST_MANIFEST_PREFIX}:${backendId}`;
}

// Hard cap on how many workflows can be uploaded in one go (anti-abuse).
//
// NOTE: this is NOT the only gate. The App enforces its own cap on the total
// number of workflows stored on the device (across all paired ComfyUIs) when
// importing. Both sides block, on purpose: this one is per-upload and per
// machine, the App's is account-wide.
//
// The comment here used to say "the App mirrors the manifest 1:1, so blocking
// here is enough" — that stopped being true when sync became manual pick +
// add/update-only (never mirror-delete). Do not restore that assumption.
//
// Hardcoded on purpose: this runs in the ComfyUI browser frontend, which has no
// authenticated access to GET /v1/me. The cap is NOT tier-dependent — it is a flat
// anti-abuse ceiling, defined as MaxWorkflowsPerAccount in the relay's limits.go
// and mirrored here and in the App's AppLimits.workflowFloor. Raising it means
// hand-editing all three.
const MAX_WORKFLOWS = 100;

// ---- small helpers -------------------------------------------------------

function getApi() {
  // api client is reachable as app.api; apiFallback is the standalone
  // scripts/api.js singleton.
  return app?.api ?? apiFallback;
}

function nameOf(path) {
  // Display name = the workflow's relative path minus the trailing ".json", so
  // workflows that share a filename across subdirs (sdxl/portrait.json vs
  // flux/portrait.json) stay distinguishable instead of both showing "portrait".
  return path.toLowerCase().endsWith(".json") ? path.slice(0, -5) : path;
}

function fingerprintOf(entry) {
  // fingerprint = "<size>:<modified>" (contract line 27).
  return `${entry.size}:${entry.modified}`;
}

// workflowId = stable hex hash of the relative path. SHA-256 of the UTF-8
// path, hex digest, first 32 hex chars (16 bytes). The relay/App MUST agree
// on this hash(path)->hex mapping (contract line 15).
async function workflowId(path) {
  const bytes = new TextEncoder().encode(path);
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const hex = Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
  return hex.slice(0, 32);
}

function loadLastManifest(backendId) {
  try {
    const raw = localStorage.getItem(manifestKey(backendId));
    if (!raw) return null;
    return JSON.parse(raw);
  } catch (e) {
    return null;
  }
}

function saveLastManifest(manifest, backendId) {
  try {
    localStorage.setItem(manifestKey(backendId), JSON.stringify(manifest));
  } catch (e) {
    console.warn("[ComfyLink] failed to persist last manifest", e);
  }
}

// Map of uploaded workflow id -> { at, fingerprint } from the last manifest.
// Only successfully-uploaded (status "ready") entries count — an "error" entry
// was never really pushed. `at` = when it was uploaded; `fingerprint` lets the
// UI detect a workflow that changed on disk since its last upload.
function uploadedIndex(manifest) {
  const map = new Map();
  if (manifest && Array.isArray(manifest.workflows)) {
    for (const w of manifest.workflows) {
      if (w && w.id && w.status === "ready") {
        map.set(w.id, {
          at: w.uploaded_at || manifest.updated_at || "",
          fingerprint: w.fingerprint || "",
        });
      }
    }
  }
  return map;
}

// Bumped whenever this file's behaviour changes. Printed with the diagnostics
// so a stale copy still held by an open tab is obvious at a glance — otherwise
// "it didn't work" and "you're running the old file" look identical.
const SYNC_BUILD = "2026-08-29a";

// ---- conversion ----------------------------------------------------------

// Convert one UI graph JSON to the API prompt.
// Primary path = offscreen LGraph: build a throwaway LGraph, configure it with
// the saved UI graph, and graphToPrompt(thatGraph). This does NOT disturb the
// user's live canvas.
//
// Fallback path = load/convert/restore on the LIVE graph: snapshot the current
// graph, app.loadGraphData(ui), graphToPrompt(), then RESTORE the snapshot in
// a finally so the user's canvas is always put back. Used ONLY if the offscreen
// path throws or yields empty output.
export async function convertUiToApi(ui, diag) {
  // `diag` (optional) collects WHICH path ran and why the primary one was
  // abandoned. Without it the primary failure is swallowed into a console.warn
  // and the caller only ever sees the fallback's symptom, which makes a report
  // like "some workflows fail to update" impossible to act on.
  const note = (k, v) => {
    if (diag) diag[k] = v;
  };
  // --- primary: offscreen ---
  try {
    const LG = (typeof LiteGraph !== "undefined" && LiteGraph) || window.LiteGraph;
    if (!LG || typeof LG.LGraph !== "function") {
      note("primary", "skipped: LiteGraph.LGraph unavailable");
    } else {
      const g = new LG.LGraph();
      g.configure(ui);
      const { output } = await app.graphToPrompt(g);
      if (output && Object.keys(output).length > 0) {
        note("primary", "ok");
        return output;
      }
      note("primary", "empty output");
      // empty output -> fall through to fallback
    }
  } catch (e) {
    note("primary", "threw: " + String((e && e.stack) || (e && e.message) || e));
    // swallow and try fallback
    console.warn("[ComfyLink] offscreen conversion failed, trying fallback", e);
  }

  // --- fallback: load / convert / restore on the live graph ---
  // Snapshot first so finally can always restore, even if conversion throws.
  let snapshot = null;
  try {
    snapshot = await app.graphToPrompt();
  } catch (e) {
    snapshot = null;
  }
  try {
    // ⛔ MUST be awaited: loadGraphData is async. Without the await we call
    // graphToPrompt() while the graph is still being (re)built, so it converts
    // an empty canvas and every fallback ends as "empty conversion output" —
    // i.e. the fallback never actually worked, and any workflow whose primary
    // path failed was guaranteed to fail here too.
    await app.loadGraphData(ui);
    const { output } = await app.graphToPrompt();
    if (!output || Object.keys(output).length === 0) {
      note("fallback", "empty output");
      throw new Error("empty conversion output");
    }
    note("fallback", "ok");
    return output;
  } finally {
    // Restore the user's canvas no matter what. snapshot.workflow is the UI
    // graph form that loadGraphData expects.
    try {
      if (snapshot && snapshot.workflow) {
        // Awaited for the same reason, plus one of its own: this runs inside a
        // loop over several workflows. An un-awaited restore is still rebuilding
        // the canvas when the NEXT workflow starts converting on it.
        await app.loadGraphData(snapshot.workflow);
      }
    } catch (e) {
      console.warn("[ComfyLink] failed to restore canvas after fallback", e);
    }
  }
}

// Drop nodes the conversion could not resolve, and clean up the links into
// them. Returns the dropped node types (for the panel to report).
//
// WHY this is needed at all: a node type that is not registered in this ComfyUI
// (its custom-node pack isn't installed) still converts WITHOUT throwing — it
// just comes out with no `class_type`. JSON.stringify then drops that key
// entirely, so the blob uploads "fine" and the app rejects the WHOLE workflow
// on parse ("a node is missing class_type"). One unusable node therefore cost
// the user the entire workflow.
//
// In practice these are usually UI-only helpers (group bypassers, notes, labels)
// that the user has already bypassed and does not need — so dropping them and
// keeping the workflow is much closer to what they want than refusing it.
//
// ⚠️ It is NOT free: if a dropped node sat in the middle of the graph, its
// downstream loses an input and the render may fail server-side. That is why
// the caller reports every drop instead of doing it silently — and why
// checkWorkflowHealth (below) runs AFTER this, so the holes this cleanup
// creates show up as `missing input` issues in the manifest.
export function dropUnusableNodes(output, ui) {
  const dropped = [];
  const typeById = new Map(
    ((ui && ui.nodes) || []).map((n) => [String(n.id), n.type])
  );
  for (const id of Object.keys(output)) {
    const node = output[id];
    if (node && node.class_type) continue;
    dropped.push(
      typeById.get(id) || (id.includes(":") ? "(node inside a subgraph)" : id)
    );
    delete output[id];
  }
  if (dropped.length) {
    // Same cleanup graphToPrompt does for its own removals: an input pointing at
    // a node that no longer exists would be an invalid link.
    for (const node of Object.values(output)) {
      for (const [name, input] of Object.entries(node.inputs || {})) {
        if (Array.isArray(input) && input.length === 2 && !output[input[0]]) {
          delete node.inputs[name];
        }
      }
    }
  }
  return dropped;
}

// ---- health check --------------------------------------------------------
//
// WHY: a workflow with muted/bypassed branches converts WITHOUT error, but the
// bypassed links come out as nodes missing required inputs. The blob uploads
// fine, the App imports it fine — and the remote run dies with ComfyUI's 400
// `required_input_missing` (the single largest live failure subclass). Same
// story for dropUnusableNodes' own link cleanup: it deletes inputs pointing at
// removed nodes, which can leave a downstream node short of a required input.
// So we inspect the converted prompt against this ComfyUI's node definitions
// at sync time and stamp the verdict into the manifest, so the App can warn
// BEFORE the user burns a remote run.
//
// This is an ENHANCEMENT, never a gate: if node definitions can't be fetched
// the check is skipped and the manifest simply carries no `health` field.

// Caps on the issue list. Mirrors the Python side's bounds for user-facing
// diagnostic lists (jobs.py _MAX_LISTED / _MAX_ITEM_CHARS): at most
// HEALTH_MAX_ISSUES entries spelled out, each clamped to
// HEALTH_MAX_ISSUE_CHARS chars, the overflow folded into one "(+N more)"
// marker entry. The manifest ends up in R2 and on a phone, so everything that
// leaves here is bounded.
const HEALTH_MAX_ISSUES = 5;
const HEALTH_MAX_ISSUE_CHARS = 120;

// Fetch this ComfyUI's node definitions, ONCE per upload run:
//   { "<ClassName>": { input: { required: {name: [...]}, optional: {...} } } }
// Primary = the frontend api client's getNodeDefs() (probed with typeof — it
// exists on current frontends but is not a contract). Fallback = same-origin
// GET /object_info, the endpoint getNodeDefs wraps (same-origin fetch is
// already how this file talks to /comfylink/*). Returns null when neither
// yields a non-empty object — the caller must then SKIP the health check.
async function fetchNodeDefs() {
  const a = getApi();
  if (a && typeof a.getNodeDefs === "function") {
    try {
      const defs = await a.getNodeDefs();
      if (defs && typeof defs === "object" && Object.keys(defs).length) {
        return defs;
      }
    } catch (e) {
      console.warn("[ComfyLink] getNodeDefs failed; trying /object_info", e);
    }
  }
  try {
    const r = await fetch("/object_info");
    if (r && r.ok) {
      const defs = await r.json();
      if (defs && typeof defs === "object" && Object.keys(defs).length) {
        return defs;
      }
    }
  } catch (e) {
    console.warn("[ComfyLink] /object_info failed; health check skipped", e);
  }
  return null;
}

// Health-check ONE converted workflow. PURE: no DOM, no network — testable
// with plain objects.
//   output:       the API prompt { "<nodeId>": {class_type, inputs} }, AFTER
//                 dropUnusableNodes. ⚠️ Order matters: dropUnusableNodes' link
//                 cleanup deletes inputs too, so running this before it would
//                 miss exactly the holes it creates.
//   nodeDefs:     node definitions from fetchNodeDefs() (non-null).
//   droppedTypes: node type names dropUnusableNodes removed from THIS
//                 workflow (they're gone from `output`, so they must be
//                 reported from the side channel).
// -> { health: "ok" | "incomplete", issues: [string] }
// Issue order: dropped types first, then per-node findings — so when the list
// overflows, the visible entries are the ones the user can act on by
// installing something.
export function checkWorkflowHealth(output, nodeDefs, droppedTypes) {
  const issues = [];
  let overflow = 0;
  const push = (msg) => {
    if (issues.length < HEALTH_MAX_ISSUES) {
      issues.push(msg.slice(0, HEALTH_MAX_ISSUE_CHARS));
    } else {
      overflow += 1;
    }
  };

  const dropped = Array.isArray(droppedTypes) ? droppedTypes : [];
  for (const type of dropped) push(`not installed: ${type}`);
  const droppedSet = new Set(dropped);

  for (const node of Object.values(output || {})) {
    if (!node || !node.class_type) continue;
    const def = nodeDefs[node.class_type];
    if (!def) {
      // Registered enough to convert with a class_type, yet absent from the
      // definitions we fetched (and not already reported as dropped) — the
      // server side won't know it either.
      if (!droppedSet.has(node.class_type)) {
        push(`unknown node type: ${node.class_type}`);
      }
      continue;
    }
    // Required-input keys the definition demands minus the keys the converted
    // node actually carries. Widget values are serialized into `inputs` by
    // graphToPrompt, so a required key can only be absent when a link was
    // muted/bypassed away or cleaned up after a drop.
    const required = (def.input && def.input.required) || {};
    const have = (node && node.inputs) || {};
    for (const name of Object.keys(required)) {
      if (!(name in have)) {
        push(`${node.class_type}: missing input '${name}'`);
      }
    }
  }

  if (overflow > 0) issues.push(`(+${overflow} more)`);
  return { health: issues.length ? "incomplete" : "ok", issues };
}

// ---- capability / pairing / transport ------------------------------------

// Returns true if the environment can sync; logs a warn + returns false if a
// required API is missing.
function capabilitiesOk() {
  const a = getApi();
  if (!a || typeof a.listUserDataFullInfo !== "function" || typeof a.getUserData !== "function") {
    console.warn("[ComfyLink] userdata API unavailable; cannot sync workflows.");
    return false;
  }
  if (typeof app.graphToPrompt !== "function") {
    console.warn("[ComfyLink] app.graphToPrompt unavailable; cannot sync workflows.");
    return false;
  }
  return true;
}

// Returns { paired } from the local status endpoint. `paired` is true when this
// machine has at least one paired account. (Upload targets the checked accounts.)
async function pairedStatus() {
  try {
    const r = await fetch(`/comfylink/status?_=${Date.now()}`, { cache: "no-store" });
    const s = await r.json();
    return { paired: !!s.paired };
  } catch (e) {
    return { paired: false };
  }
}

async function postSync(manifest, blobs, backendIds) {
  const r = await fetch("/comfylink/sync", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ manifest, blobs, backend_ids: backendIds }),
  });
  // Python returns { ok, uploaded, results:[{backend_id,account,ok,error?}] }
  // or { ok:false, error, results? }.
  return r.json();
}

// Enumerate the saved workflows on disk. `path` is relative to the "workflows"
// dir. Returns [] (never throws) if the API is missing or the call fails.
async function enumerateWorkflows() {
  if (!capabilitiesOk()) return [];
  const a = getApi();
  let entries;
  try {
    entries = await a.listUserDataFullInfo("workflows");
  } catch (e) {
    console.warn("[ComfyLink] listUserDataFullInfo failed", e);
    return [];
  }
  return Array.isArray(entries) ? entries : [];
}

// ---- public API (consumed by the panel UI) -------------------------------

// List the saved workflows for the management UI.
//   backendIds: the currently-checked accounts; markers are the INTERSECTION of
//     their per-account "uploaded" indexes.
//   -> [{ path, name, fingerprint, uploaded, uploadedAt, changed }]
// `uploaded` = previously uploaded to EVERY checked account (by id = hash(path)),
// so the UI default-checks it only when all targets already have it;
// `uploadedAt` = the most-recent upload time across those accounts; `changed` =
// uploaded to all accounts but the file changed on disk since (its fingerprint
// differs for at least one account) → re-upload to refresh it. Empty backendIds
// → no markers (all unchecked). Sorted by path for stable display. Throws if the
// ComfyUI APIs are unavailable so the UI can surface a clear message.
export async function listWorkflows(backendIds) {
  if (!capabilitiesOk()) {
    throw new Error("ComfyUI workflow APIs are unavailable");
  }
  const ids = (Array.isArray(backendIds) ? backendIds : []).filter(
    (b) => typeof b === "string" && b
  );
  const entries = await enumerateWorkflows();
  // One uploaded index per checked account; markers = intersection across them.
  const indexes = ids.map((b) => uploadedIndex(loadLastManifest(b)));

  const out = [];
  for (const entry of entries) {
    const path = entry && entry.path;
    if (typeof path !== "string" || !path) continue;
    const id = await workflowId(path);
    const fp = fingerprintOf(entry);
    let uploaded = false;
    let changed = false;
    let uploadedAt = "";
    if (ids.length) {
      // Uploaded only when it's in EVERY checked account's manifest.
      uploaded = indexes.every((idx) => idx.has(id));
      if (uploaded) {
        for (const idx of indexes) {
          const up = idx.get(id);
          // Most-recent upload time across the accounts (display only).
          if (up && up.at && up.at > uploadedAt) uploadedAt = up.at;
          // Changed if ANY account's stored fingerprint differs from disk.
          if (up && up.fingerprint !== "" && up.fingerprint !== fp) changed = true;
        }
      }
    }
    out.push({
      path,
      name: nameOf(path),
      fingerprint: fp,
      uploaded,
      uploadedAt,
      changed,
    });
  }
  out.sort((x, y) => x.path.localeCompare(y.path));
  return out;
}

// Upload exactly the selected workflows to a SET of accounts.
//   paths: string[] of workflow-relative paths (from listWorkflows()).
//   backendIds: the checked accounts (backend_id[]) this catalog is pushed to.
//   -> { uploaded, errors: [{ path, error }], warnings, accounts: string[] }
// `warnings` entries come in two shapes the panel renders differently:
//   { path, dropped: [type] }  — uploaded, but unusable nodes were removed;
//   { path, incomplete: true } — uploaded, but the health check found nodes
//                                missing required inputs (mute/bypass holes).
// For each selected path we read its saved UI graph and convert it on the spot
// ONCE; the resulting blobs + manifest are POSTed a single time and the plugin
// fans them out to every target account. Conversion/read failures are recorded
// as status:"error" (no blob) and surfaced in `errors`. The manifest contains
// ONLY the selected items, so each target account's App browses exactly this
// set. On a successful POST the per-account localStorage manifest is saved for
// EACH account that synced OK (from the response's per-account results); accounts
// that failed keep their old marker. `accounts` is the human-readable list of
// successfully-synced accounts. Throws if no account is checked, not paired,
// capabilities are missing, or the POST itself fails outright.
export async function uploadSelected(paths, backendIds) {
  if (!capabilitiesOk()) {
    throw new Error("ComfyUI workflow APIs are unavailable");
  }
  const ids = (Array.isArray(backendIds) ? backendIds : []).filter(
    (b) => typeof b === "string" && b
  );
  if (!ids.length) {
    throw new Error("no account selected");
  }
  const { paired } = await pairedStatus();
  if (!paired) {
    throw new Error("This PC is not paired");
  }
  const selected = (Array.isArray(paths) ? paths : []).filter(
    (p) => typeof p === "string" && p
  );
  // Anti-abuse cap: block (don't upload) when this single batch is over the
  // limit. The App enforces the device-wide total separately (both sides block).
  if (selected.length > MAX_WORKFLOWS) {
    throw new Error(
      `Over the limit: ${selected.length} selected, max ${MAX_WORKFLOWS}. Uncheck some and upload again.`
    );
  }
  const a = getApi();

  // Node definitions for the health check, fetched ONCE per upload run.
  // null → the check is skipped for every workflow in this batch and the
  // manifest entries carry no `health` field. The check is an enhancement,
  // never a gate — a failure to fetch definitions must not block the sync.
  const nodeDefs = await fetchNodeDefs();
  if (!nodeDefs) {
    console.warn("[ComfyLink] node definitions unavailable; health check skipped");
  }

  // Current fingerprints for every workflow on disk (so each manifest entry
  // carries the up-to-date <size>:<modified>).
  const byPath = new Map();
  for (const entry of await enumerateWorkflows()) {
    if (entry && typeof entry.path === "string") byPath.set(entry.path, entry);
  }

  const workflows = []; // manifest entries (ONLY the selected workflows)
  const blobs = {}; // id -> API prompt, only for the ones that converted
  const errors = []; // [{ path, error }] for read/convert failures
  const diags = []; // one row per selected workflow, printed as a table below
  const warnings = []; // [{ path, dropped:[type] }] uploaded, but with nodes removed
  const now = new Date().toISOString(); // upload time, stamped on ready entries

  for (const path of selected) {
    const id = await workflowId(path);
    const name = nameOf(path);
    const entry = byPath.get(path);
    const fingerprint = entry ? fingerprintOf(entry) : "";

    // 1. Read the saved UI graph.
    let ui;
    try {
      const resp = await a.getUserData("workflows/" + path);
      if (!resp || !resp.ok) throw new Error("failed to read file");
      ui = await resp.json();
    } catch (e) {
      const error = "failed to read file";
      workflows.push({ id, path, name, fingerprint, status: "error", error });
      errors.push({ path, error });
      diags.push({ path, status: "error", error });
      continue;
    }

    // 2. Convert UI graph -> API prompt (offscreen, with live-graph fallback).
    const diag = {
      path,
      subgraphs: (((ui && ui.definitions) || {}).subgraphs || []).length,
    };
    diags.push(diag);
    try {
      const output = await convertUiToApi(ui, diag);
      // Keep the workflow usable even when a node type isn't installed here:
      // drop what cannot run and report it, rather than shipping a blob the app
      // will reject wholesale. See dropUnusableNodes.
      const dropped = dropUnusableNodes(output, ui);
      if (dropped.length) warnings.push({ path, dropped });
      // Health check — MUST run after dropUnusableNodes (its link cleanup also
      // removes inputs; checking earlier would miss those holes). Skipped
      // entirely (health stays null) when node definitions were unavailable.
      const health = nodeDefs
        ? checkWorkflowHealth(output, nodeDefs, dropped)
        : null;
      if (health && health.health === "incomplete") {
        // Panel line. The dropped-nodes warning above already covers "not
        // installed" issues, so only add this one when the check found holes
        // the drop report doesn't explain (missing required inputs / unknown
        // types on surviving nodes). With 5+ drops the fold can hide such a
        // hole from this visible-issues test — acceptable: that workflow
        // already carries a loud dropped-nodes line, and the manifest still
        // has the full verdict.
        const beyondDrops = health.issues.some(
          (s) => s.includes(": missing input '") || s.startsWith("unknown node type:")
        );
        if (beyondDrops) warnings.push({ path, incomplete: true });
      }
      blobs[id] = output;
      const nodes = Object.values(output);
      diag.status = "ready";
      diag.dropped = dropped.join(", ");
      diag.nodes = nodes.length;
      if (health) diag.health = health.health;
      // A node whose type is not registered in this ComfyUI converts WITHOUT
      // throwing, but comes out with no class_type — the blob uploads "fine"
      // and only breaks later, in the app. Counting them here is the whole
      // point of this table.
      const entry = {
        id,
        path,
        name,
        fingerprint,
        status: "ready",
        node_count: Object.keys(output).length,
        uploaded_at: now,
      };
      // `health`/`issues` are additive manifest fields: present only when the
      // check actually ran; `issues` only when non-empty. ⛔ They must NEVER
      // touch `status` — the App's isReady (`status == 'ready'`) and
      // uploadedIndex() above both key off its two-value domain.
      if (health) {
        entry.health = health.health;
        if (health.issues.length) entry.issues = health.issues;
      }
      workflows.push(entry);
    } catch (e) {
      const error = String((e && e.message) || e);
      diag.status = "error";
      diag.error = error;
      workflows.push({ id, path, name, fingerprint, status: "error", error });
      errors.push({ path, error });
    }
  }

  // Diagnostic summary. Printed as a table so a user reporting a problem can
  // hand over one screenshot instead of digging through scattered warnings.
  try {
    console.log(
      "[ComfyLink] ---- workflow sync diagnostics (build " + SYNC_BUILD + ") ----"
    );
    console.table(diags);
  } catch (e) {
    console.log("[ComfyLink] diagnostics", diags);
  }

  // 3. Assemble the manifest (selected items only) and POST to Python.
  const manifest = {
    version: 1,
    updated_at: new Date().toISOString(),
    workflows,
  };
  const res = await postSync(manifest, blobs, ids);
  if (!res || !res.ok) {
    throw new Error((res && res.error) || "upload failed");
  }

  // 4. Persist per account that actually synced OK, so a failed account doesn't
  //    poison its "uploaded" flags. Each account's manifest reflects exactly what
  //    THAT account's app now browses. Fall back to all ids if the server didn't
  //    return per-account results (older shape).
  const results = Array.isArray(res.results) ? res.results : [];
  const okResults = results.filter((r) => r && r.ok);
  const okIds = results.length
    ? okResults.map((r) => r.backend_id).filter((b) => typeof b === "string" && b)
    : ids;
  for (const bid of okIds) {
    saveLastManifest(manifest, bid);
  }

  // Human-readable list of the accounts that succeeded (email, else backend_id).
  const accounts = results.length
    ? okResults.map((r) => r.account || r.backend_id)
    : ids;

  return {
    uploaded: Object.keys(blobs).length,
    errors,
    warnings,
    accounts,
  };
}
