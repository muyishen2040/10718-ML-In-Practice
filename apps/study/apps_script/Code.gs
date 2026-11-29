/**
 * Receiver for the Claim Check study page. Paste into a Google Apps Script project that is
 * bound to a Google Sheet (Extensions > Apps Script), run setupToken() once to create STUDY_TOKEN,
 * and deploy as a web app. Steps: docs/USER_STUDY_PILOT.md, "Receiving data in a Google Sheet".
 *
 * Each submission writes three things:
 *   trials        one row per judgement (easy to filter and chart)
 *   participants  one row per person: arm, survey answers, comment
 *   raw           one row per person with the full JSON, which scripts/analyze_study_v1.py reads
 * Names, emails and IP addresses are never collected or stored.
 */

var SHEET_TRIALS = "trials";
var SHEET_PARTICIPANTS = "participants";
var SHEET_RAW = "raw";
var MAX_BODY_CHARS = 100000;
var ANSWERS = ["Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence"];
var SHARE = ["yes", "not_sure", "no"];
var CONDITIONS = { 1: "claim_only", 2: "evidence", 3: "evidence_verdict", 4: "claim_search" };
var LOOKUP = ["none", "searched", "factcheck", "ai"];   // arm 4 only: what the participant looked up

var TRIAL_HEADERS = ["server_time", "participant_id", "arm", "condition", "number", "claim_id",
  "model_verdict_shown", "answer", "confidence", "share", "time_ms", "sources_opened", "study_version", "lookup"];
var PARTICIPANT_HEADERS = ["server_time", "participant_id", "arm", "condition", "assignment", "started_at", "finished_at",
  "factcheck_freq", "enough_info", "want_tool", "helpful", "overrelied", "would_use", "comments", "study_version"];
var RAW_HEADERS = ["server_time", "participant_id", "finished_at", "json"];

// Leave empty when the script is bound to the Sheet (Extensions > Apps Script). For a standalone script
// project, put the Sheet's ID here (the part of its URL between /d/ and /edit).
var SHEET_ID = "";

function book_() {
  return SHEET_ID ? SpreadsheetApp.openById(SHEET_ID) : SpreadsheetApp.getActiveSpreadsheet();
}

/** Run once from the editor: creates the script property STUDY_TOKEN if it is missing and logs it.
 *  Copy the logged value into apps/study/study_config.js. */
function setupToken() {
  var props = PropertiesService.getScriptProperties();
  var token = props.getProperty("STUDY_TOKEN");
  if (!token) {
    token = "study-" + Utilities.getUuid().replace(/-/g, "").slice(0, 10);
    props.setProperty("STUDY_TOKEN", token);
  }
  Logger.log("STUDY_TOKEN = " + token);
  return token;
}

/** Returns an error string, or "" when the submission is acceptable. Pure, so it can be tested. */
function validatePayload_(payload, expectedToken) {
  if (!expectedToken) return "server has no STUDY_TOKEN set";
  if (!payload || payload.token !== expectedToken) return "bad token";
  if (typeof payload.participant_id !== "string" || !/^[A-Za-z0-9_]{1,40}$/.test(payload.participant_id)) return "bad participant_id";
  if (!CONDITIONS[payload.arm] || payload.condition !== CONDITIONS[payload.arm]) return "bad arm";
  if (!payload.trials || payload.trials.length < 1 || payload.trials.length > 30) return "bad trials";
  for (var i = 0; i < payload.trials.length; i++) {
    var t = payload.trials[i];
    if (ANSWERS.indexOf(t.answer) < 0) return "bad answer in trial " + (i + 1);
    if (typeof t.confidence !== "number" || t.confidence < 1 || t.confidence > 5) return "bad confidence in trial " + (i + 1);
    if (SHARE.indexOf(t.share) < 0) return "bad share in trial " + (i + 1);
    if (typeof t.claim_id !== "string") return "bad claim_id in trial " + (i + 1);
    if (payload.arm === 4 && LOOKUP.indexOf(t.lookup) < 0) return "bad lookup in trial " + (i + 1);
  }
  return "";
}

function trialRows_(payload, serverTime) {
  return payload.trials.map(function (t) {
    return [serverTime, payload.participant_id, payload.arm, payload.condition, t.number, t.claim_id,
      t.model_verdict_shown || "", t.answer, t.confidence, t.share, t.time_ms, (t.sources_opened || []).length, payload.study_version || "", t.lookup || ""];
  });
}

function participantRow_(payload, serverTime) {
  var bg = payload.background || {};
  var post = payload.post || {};
  return [serverTime, payload.participant_id, payload.arm, payload.condition, payload.assignment || "", payload.started_at || "",
    payload.finished_at || "", bg.factcheck_freq || "", post.enough_info || "", post.want_tool || "", post.helpful || "",
    post.overrelied || "", post.would_use || "", String(post.comments || "").slice(0, 2000), payload.study_version || ""];
}

/** The stored copy never contains the token. */
function rawRow_(payload, serverTime) {
  var copy = JSON.parse(JSON.stringify(payload));
  delete copy.token;
  return [serverTime, payload.participant_id, payload.finished_at || "", JSON.stringify(copy)];
}

function sheet_(name, headers) {
  var book = book_();
  var sheet = book.getSheetByName(name) || book.insertSheet(name);
  if (sheet.getLastRow() === 0) sheet.appendRow(headers);
  return sheet;
}

function alreadyStored_(sheet, participantId, finishedAt) {
  var rows = sheet.getDataRange().getValues();
  for (var i = 1; i < rows.length; i++) {
    if (rows[i][1] === participantId && String(rows[i][2]) === String(finishedAt || "")) return true;
  }
  return false;
}

function reply_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function doPost(e) {
  var body = (e && e.postData && e.postData.contents) || "";
  if (body.length > MAX_BODY_CHARS) return reply_({ ok: false, error: "too large" });
  var payload;
  try { payload = JSON.parse(body); } catch (err) { return reply_({ ok: false, error: "not json" }); }
  var token = PropertiesService.getScriptProperties().getProperty("STUDY_TOKEN");
  var problem = validatePayload_(payload, token);
  if (problem) return reply_({ ok: false, error: problem });

  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    var raw = sheet_(SHEET_RAW, RAW_HEADERS);
    if (alreadyStored_(raw, payload.participant_id, payload.finished_at)) return reply_({ ok: true, duplicate: true });
    var now = new Date().toISOString();
    var trials = sheet_(SHEET_TRIALS, TRIAL_HEADERS);
    var rows = trialRows_(payload, now);
    trials.getRange(trials.getLastRow() + 1, 1, rows.length, TRIAL_HEADERS.length).setValues(rows);
    sheet_(SHEET_PARTICIPANTS, PARTICIPANT_HEADERS).appendRow(participantRow_(payload, now));
    raw.appendRow(rawRow_(payload, now));
    return reply_({ ok: true, stored_trials: rows.length });
  } finally {
    lock.releaseLock();
  }
}

/** Opening the web app URL in a browser shows counts, so you can confirm the deployment works. */
function doGet() {
  var book = book_();
  var count = function (name) { var s = book.getSheetByName(name); return s ? Math.max(0, s.getLastRow() - 1) : 0; };
  return reply_({ ok: true, participants: count(SHEET_PARTICIPANTS), trials: count(SHEET_TRIALS) });
}
