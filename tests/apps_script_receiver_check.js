// Runs apps/study/apps_script/Code.gs against a small in-memory fake of Google's services.
// Used by tests/test_study_results.py (skipped if node is missing). Exits non-zero on failure.
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const assert = require("assert");

const code = fs.readFileSync(path.join(__dirname, "..", "apps", "study", "apps_script", "Code.gs"), "utf8");

function makeSheet() {
  const rows = [];
  return { rows,
    getLastRow: () => rows.length, appendRow: r => rows.push(r.slice()),
    getDataRange: () => ({ getValues: () => rows.map(r => r.slice()) }),
    getRange: (row, col, n) => ({ setValues: vals => { vals.forEach((v, i) => { rows[row - 1 + i] = v.slice(); }); } }) };
}
function makeEnv(token) {
  const sheets = {};
  return { sheets, ctx: vm.createContext({
    JSON, Date, String, Math,
    SpreadsheetApp: { getActiveSpreadsheet: () => ({ getSheetByName: n => sheets[n] || null, insertSheet: n => (sheets[n] = makeSheet()) }) },
    PropertiesService: { getScriptProperties: () => ({ getProperty: () => token }) },
    LockService: { getScriptLock: () => ({ waitLock() {}, releaseLock() {} }) },
    ContentService: { MimeType: { JSON: "json" }, createTextOutput: t => ({ text: t, setMimeType() { return this; } }) },
  }) };
}
function participant(overrides = {}) {
  const answers = ["Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence"];
  const shares = ["yes", "not_sure", "no"];
  const trials = Array.from({ length: 15 }, (_, i) => ({ number: i + 1, claim_id: `averitec:dev:${i}`, condition: "evidence_verdict",
    model_verdict_shown: "Refuted", answer: answers[i % 4], confidence: 1 + (i % 5), share: shares[i % 3],
    time_ms: 4000 + i, sources_opened: i < 3 ? [{ source: 1, t_ms: 10 }] : [] }));
  return { token: "secret", study_version: "study-1.0", participant_id: "P101", arm: 3, condition: "evidence_verdict", assignment: "code",
    started_at: "s", finished_at: "f", background: { factcheck_freq: "often" }, post: { helpful: 4, overrelied: 2, would_use: 3, comments: "ok" },
    trials, ...overrides };
}
function post(env, payload) { return JSON.parse(vm.runInContext("doPost", env.ctx)({ postData: { contents: typeof payload === "string" ? payload : JSON.stringify(payload) } }).text); }

vm.runInContext(code, makeEnv("secret").ctx); // parses

// 1. a valid submission writes 12 trial rows, one participant row and one raw row without the token
const env = makeEnv("secret");
vm.runInContext(code, env.ctx);
let r = post(env, participant());
assert.deepStrictEqual(r, { ok: true, stored_trials: 15 });
assert.strictEqual(env.sheets.trials.rows.length, 16);               // header + 15
assert.strictEqual(env.sheets.participants.rows.length, 2);
assert.strictEqual(env.sheets.raw.rows.length, 2);
assert.ok(!env.sheets.raw.rows[1][3].includes("secret"), "token must not be stored");
assert.strictEqual(JSON.parse(env.sheets.raw.rows[1][3]).trials.length, 15);
assert.strictEqual(env.sheets.trials.rows[1][2], 3);                // arm
assert.strictEqual(env.sheets.trials.rows[1][6], "Refuted");        // model_verdict_shown
assert.strictEqual(env.sheets.trials.rows[1][9], "yes");            // share
assert.strictEqual(env.sheets.trials.rows[1][11], 1);               // sources_opened count
assert.strictEqual(env.sheets.participants.rows[1][10], 4);         // helpful

// claim-only arm: no verdict shown, blank cell
const e1 = makeEnv("secret"); vm.runInContext(code, e1.ctx);
const claimOnly = participant({ participant_id: "P102", arm: 1, condition: "claim_only", post: { enough_info: 3, want_tool: 5, comments: "" } });
claimOnly.trials = claimOnly.trials.map(t => ({ ...t, condition: "claim_only", model_verdict_shown: null, sources_opened: [] }));
assert.strictEqual(post(e1, claimOnly).ok, true);
assert.strictEqual(e1.sheets.trials.rows[1][6], "");
assert.strictEqual(e1.sheets.participants.rows[1][8], 3);           // enough_info

// search arm: lookup answer required and stored in the last column
const e5 = makeEnv("secret"); vm.runInContext(code, e5.ctx);
const search = participant({ participant_id: "P201", arm: 4, condition: "claim_search", post: { enough_info: 4, want_tool: 3, comments: "" } });
search.trials = search.trials.map(t => ({ ...t, condition: "claim_search", model_verdict_shown: null, sources_opened: [], lookup: "factcheck" }));
assert.strictEqual(post(e5, search).ok, true);
assert.strictEqual(e5.sheets.trials.rows[0][13], "lookup");
assert.strictEqual(e5.sheets.trials.rows[1][13], "factcheck");
assert.strictEqual(e1.sheets.trials.rows[1][13], "");             // other arms leave it blank
const noLookup = JSON.parse(JSON.stringify(search)); noLookup.finished_at = "z"; delete noLookup.trials[6].lookup;
assert.deepStrictEqual(post(e5, noLookup), { ok: false, error: "bad lookup in trial 7" });

// 2. the same submission twice is stored once
r = post(env, participant());
assert.deepStrictEqual(r, { ok: true, duplicate: true });
assert.strictEqual(env.sheets.trials.rows.length, 16);

// 3. a different person is stored
r = post(env, participant({ participant_id: "P103", finished_at: "g" }));
assert.strictEqual(r.ok, true);
assert.strictEqual(env.sheets.participants.rows.length, 3);

// 4. rejects bad token, bad answer, bad id, bad confidence, junk, oversize
const bad = [
  [participant({ token: "nope" }), "bad token"],
  [participant({ participant_id: "x y" }), "bad participant_id"],
  [participant({ arm: 4 }), "bad arm"],                                   // arm 4 is claim_search
  [participant({ arm: 5, condition: "x" }), "bad arm"],
  [participant({ arm: 1 }), "bad arm"],                                   // arm and condition disagree
  [Object.assign(participant(), { trials: participant().trials.map((t, i) => (i === 4 ? { ...t, share: "maybe" } : t)) }), "bad share in trial 5"],
  [Object.assign(participant(), { trials: participant().trials.map((t, i) => (i === 2 ? { ...t, answer: "Maybe" } : t)) }), "bad answer in trial 3"],
  [Object.assign(participant(), { trials: participant().trials.map((t, i) => (i === 0 ? { ...t, confidence: 7 } : t)) }), "bad confidence in trial 1"],
  ["not json at all", "not json"],
];
for (const [payload, error] of bad) {
  const e2 = makeEnv("secret"); vm.runInContext(code, e2.ctx);
  assert.deepStrictEqual(post(e2, payload), { ok: false, error });
  assert.ok(!e2.sheets.trials, "nothing may be written for: " + error);
}
const e3 = makeEnv("secret"); vm.runInContext(code, e3.ctx);
assert.strictEqual(post(e3, "x".repeat(100001)).error, "too large");

// 5. no token configured on the server: refuse everything
const e4 = makeEnv(null); vm.runInContext(code, e4.ctx);
assert.strictEqual(post(e4, participant()).error, "server has no STUDY_TOKEN set");

// 6. doGet reports counts
assert.deepStrictEqual(JSON.parse(vm.runInContext("doGet", env.ctx)().text), { ok: true, participants: 2, trials: 30 });
console.log("receiver ok");
