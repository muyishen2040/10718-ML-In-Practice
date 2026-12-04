"use strict";
/* Claim Check user study page (between-subjects version). Static: shows saved model outputs from
   study_claims.js; no model runs here.
   Each participant is in one arm for every claim, set by the study code (P###-<arm>) or ?a=<arm>&p=<id>:
     1 = claim only, 2 = claim + three source passages, 3 = claim + passages + the model's verdict,
     4 = claim only, but the participant may search the web in another tab (what people do today; added in 1.1).
   Flow: consent -> background -> instructions -> practice -> all claims (seeded order) -> survey -> save.
   The earlier within-subject pilot version is in git history (commit e2e8bab). */

const CONFIG = Object.assign({
  // Settings come from study_config.js (git-ignored; see study_config.example.js). The token is visible in the
  // page source, so it only keeps casual junk out. It is not a secret.
  SUBMIT_URL: "",
  TOKEN: "",
}, window.STUDY_CONFIG || {}, { STUDY_VERSION: "study-1.1" });

const ANSWERS = [
  ["Supported", "Supported", "The claim is true or backed up."],
  ["Refuted", "Refuted", "The claim is false or contradicted."],
  ["Not Enough Evidence", "Not enough evidence", "You cannot tell from what is shown."],
  ["Conflicting Evidence", "Conflicting evidence", "Some evidence supports it and some contradicts it."],
];
const VERDICT_CLASS = { "Supported": "Supported", "Refuted": "Refuted", "Not Enough Evidence": "NEI", "Conflicting Evidence": "Conflicting" };
const VERDICT_ICON = { "Supported": "✓", "Refuted": "✕", "Not Enough Evidence": "?", "Conflicting Evidence": "↔" };

const PRACTICE = {
  claim_id: "practice", claim: "The town of Brookfield banned bicycles on every street in 2019.",
  verdict: "Refuted", uncertainty_note: "The model leaned toward this label, but not strongly. This is a simple baseline model. On the benchmark it agreed with the reference label about half the time, so treat it as a rough lead only.",
  explanation: "A baseline classifier read the claim and the three passages shown and chose this label. It does not give reasons.",
  evidence: [
    { text: "Brookfield's council voted in 2019 to ban bicycles from the main shopping street during market hours only.", url: "https://example.com/brookfield-council" },
    { text: "Cyclists remain free to use all other streets in Brookfield, according to the council's transport office.", url: "https://example.com/brookfield-transport" },
    { text: "A local blog complained about the new cycling rules in the town centre.", url: "https://example.com/brookfield-blog" },
  ],
};

const ARMS = {
  1: { name: "claim_only", sources: false, verdict: false },
  2: { name: "evidence", sources: true, verdict: false },
  3: { name: "evidence_verdict", sources: true, verdict: true },
  4: { name: "claim_search", sources: false, verdict: false, search: true },
};
const LOOKUP = [
  ["none", "I did not look anything up"],
  ["searched", "I searched, but found no fact-check of this claim"],
  ["factcheck", "I found a fact-check article about this claim"],
  ["ai", "I asked an AI assistant"],
];
const SHARE = [["yes", "Yes"], ["not_sure", "Not sure"], ["no", "No"]];

const app = document.getElementById("app");
const state = { pid: "", arm: 0, trials: [], idx: -1, background: {}, post: {}, startedAt: new Date().toISOString(), shownAt: 0, srcOpens: [] };

/* ---------- helpers ---------- */
function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
function render(...nodes) { app.replaceChildren(...nodes); window.scrollTo(0, 0); }
function seededRandom(seed) { // small deterministic PRNG so a participant's order is reproducible
  let h = 1779033703 ^ seed.length;
  for (let i = 0; i < seed.length; i++) { h = Math.imul(h ^ seed.charCodeAt(i), 3432918353); h = (h << 13) | (h >>> 19); }
  return () => { h = Math.imul(h ^ (h >>> 16), 2246822507); h = Math.imul(h ^ (h >>> 13), 3266489909); h ^= h >>> 16; return (h >>> 0) / 4294967296; };
}
function shuffled(arr, rnd) { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }
function button(label, cls, onClick) { const b = el("button", cls, label); b.type = "button"; b.addEventListener("click", onClick); return b; }
function progress(done, total) { const p = el("div", "progress"); const s = el("span"); s.style.width = Math.round(100 * done / total) + "%"; p.append(s); return p; }
function domainOf(u) { try { return new URL(u).hostname.replace(/^www\./, ""); } catch { return "source"; } }

function radioGroup(name, legend, options, onChange) {
  const fs = el("fieldset"); fs.append(el("legend", null, legend));
  options.forEach(([value, title, desc]) => {
    const lab = el("label", "opt"); const input = document.createElement("input");
    input.type = "radio"; input.name = name; input.value = value; input.addEventListener("change", onChange);
    const box = el("div"); box.append(el("b", null, title)); if (desc) box.append(el("span", null, desc));
    lab.append(input, box); fs.append(lab);
  });
  return fs;
}
function scale(name, legend, lo, hi, onChange) {
  const fs = el("fieldset"); fs.append(el("legend", null, legend));
  const row = el("div", "scale");
  for (let v = 1; v <= 5; v++) {
    const lab = el("label"); const input = document.createElement("input");
    input.type = "radio"; input.name = name; input.value = String(v); input.addEventListener("change", onChange);
    lab.append(input, document.createTextNode(String(v))); row.append(lab);
  }
  const ends = el("div", "scale-ends"); ends.append(el("span", null, lo), el("span", null, hi));
  fs.append(row, ends); return fs;
}
function picked(form, name) { const c = form.querySelector(`input[name="${name}"]:checked`); return c ? c.value : null; }

/* ---------- the tool panel (mirrors the browser extension popup) ---------- */
function toolPanel(item, logOpens, showVerdict) {
  const wrap = el("div");
  if (showVerdict) {
    const card = el("div", "card verdict-card " + (VERDICT_CLASS[item.verdict] || ""));
    card.append(el("div", "tag", "Saved model output (not a live check)"));
    const v = el("div", "verdict"); v.append(el("span", "icon", VERDICT_ICON[item.verdict] || "•"), document.createTextNode(item.verdict));
    card.append(v, el("div", null, item.explanation));
    if (item.uncertainty_note) card.append(el("p", "muted", item.uncertainty_note));
    card.append(el("p", "muted", "Preliminary screening only. Read the sources and decide for yourself."));
    wrap.append(card);
  }
  wrap.append(el("h2", null, showVerdict ? "Sources, most relevant first" : "Sources found by a search system, most relevant first"));
  item.evidence.slice(0, 3).forEach((s, i) => {
    const d = el("details", "src"); const sum = el("summary"); const head = el("div", "src-head");
    head.append(el("span", "src-rank", String(i + 1)), el("span", "src-domain", domainOf(s.url)));
    sum.append(head, el("div", "preview", s.text));
    const body = el("div", "src-body"); body.append(el("blockquote", null, s.text), el("div", "url", s.url)); // shown as text, not a link: no searching
    d.append(sum, body);
    d.addEventListener("toggle", () => { if (d.open && logOpens) logOpens(i + 1); });
    wrap.append(d);
  });
  return wrap;
}

/* ---------- screens ---------- */
function screenConsent() {
  const params = new URLSearchParams(location.search);
  const armFromLink = parseInt(params.get("a"), 10);
  const fromLink = ARMS[armFromLink] && params.get("p");
  if (fromLink) { state.arm = armFromLink; state.pid = params.get("p").slice(0, 40); state.assignment = "link"; }
  const nodes = [el("h1", null, "Claim Check study"),
    el("p", null, "You will judge short factual claims that appeared online. It takes about 15 to 25 minutes."),
    el("div", "card", "Taking part is voluntary and you may stop at any time. We record your answers, confidence ratings and timings. "
      + "We do not ask for your name, email or other identifying details. Results are used only for a course project and reported in aggregate.")];
  let code = null;
  if (!fromLink) { // opened without a personal link: the study code from the team, like P101-2
    const fs = el("fieldset"); fs.append(el("legend", null, "Your study code (from the study team)"));
    code = document.createElement("input"); code.type = "text"; code.placeholder = "for example P101-2"; code.autocomplete = "off"; fs.append(code);
    nodes.push(fs);
  }
  const a = el("div", "actions");
  a.append(button("I agree, start", "primary", () => {
    if (code) {
      const m = code.value.trim().match(/^([A-Za-z0-9_]{1,20})-([1-4])$/);
      if (!m) { code.setCustomValidity("Enter the code you were given, for example P101-2"); code.reportValidity(); return; }
      state.pid = m[1]; state.arm = Number(m[2]); state.assignment = "code";
    }
    screenBackground();
  }));
  nodes.push(a);
  render(...nodes);
}

function screenBackground() {
  const form = el("form");
  const check = () => go.disabled = !picked(form, "factcheck_freq");
  form.append(el("h1", null, "A quick question"),
    radioGroup("factcheck_freq", "How often do you check whether a claim you see online is true?",
      [["never", "Almost never"], ["rarely", "Rarely"], ["sometimes", "Sometimes"], ["often", "Often"]], check));
  const go = button("Continue", "primary", () => { state.background = { factcheck_freq: picked(form, "factcheck_freq") }; screenInstructions(); });
  go.disabled = true; form.append(go); render(form);
}

function screenInstructions() {
  const arm = ARMS[state.arm];
  const n = STUDY_DATA.claims.length;
  const what = arm.search ? "For each claim you will see only the claim itself, but you may look it up on the web."
    : !arm.sources ? "For each claim you will see only the claim itself."
    : !arm.verdict ? "Each claim comes with three source passages that a search system found. They may or may not settle the claim."
    : "Each claim comes with the verdict of a checking tool and the three source passages it read. The tool can be wrong; use it as you see fit.";
  render(el("h1", null, "How this works"),
    el("p", null, `You will see ${n} claims, one at a time. For each one, choose the judgement that fits best, say how sure you are, and say whether you would share it.`),
    el("p", null, what),
    arm.search
      ? el("div", "card", "You may search the web in another browser tab, as you normally would (any search engine or website). Please do not ask other people or AI chatbots. After each claim we ask what you looked up. There are no trick questions, and it is fine to say you cannot tell.")
      : el("div", "card", "Important: please do not search the web or look anything up. Judge from what is shown on this page and what you already know. There are no trick questions, and it is fine to say you cannot tell."),
    el("p", "muted", "First, a made-up practice claim."),
    (() => { const a = el("div", "actions"); a.append(button("Start practice", "primary", () => runTrial(PRACTICE, { practice: true, number: 0 }, screenReady))); return a; })());
}

function screenReady() {
  const rnd = seededRandom(state.pid + "|" + state.arm);
  state.trials = shuffled(STUDY_DATA.claims, rnd).map((c, i) => ({ item: c, number: i + 1 }));
  state.idx = -1;
  render(el("h1", null, "Practice done"), el("p", null, ARMS[state.arm].search ? "Now the real claims. Search as much or as little as you like." : "Now the real claims. Remember: no searching."),
    (() => { const a = el("div", "actions"); a.append(button("Begin", "primary", nextTrial)); return a; })());
}

function nextTrial() {
  state.idx += 1;
  if (state.idx >= state.trials.length) return screenSurvey();
  const t = state.trials[state.idx];
  runTrial(t.item, t, nextTrial, t);
}

/* One claim. `record` is the trial object that receives the answer (null for practice). */
function runTrial(item, meta, done, record) {
  const arm = ARMS[state.arm];
  state.srcOpens = [];
  const form = el("form");
  const total = STUDY_DATA.claims.length;
  form.append(progress(meta.practice ? 0 : meta.number - 1, total),
    el("div", "muted", meta.practice ? "Practice (made-up claim)" : `Claim ${meta.number} of ${total}`),
    (() => { const c = el("div", "card"); c.append(el("div", "claim", item.claim)); return c; })());
  if (arm.sources) form.append(toolPanel(item, n => state.srcOpens.push({ source: n, t_ms: Math.round(performance.now() - state.shownAt) }), arm.verdict));
  if (arm.search) form.append(el("p", "muted", "You may search for this claim in another tab."));
  const check = () => next.disabled = !(picked(form, "answer") && picked(form, "confidence") && picked(form, "share")
    && (!arm.search || picked(form, "lookup")));
  form.append(radioGroup("answer", "What is your judgement of this claim?", ANSWERS, check),
    scale("confidence", "How sure are you?", "Not at all sure", "Very sure", check),
    radioGroup("share", "Would you share this claim with others, for example by reposting it?", SHARE, check));
  if (arm.search) form.append(radioGroup("lookup", "What did you look up for this claim?", LOOKUP, check));
  const next = button(meta.number === total ? "Finish claims" : "Next", "primary", () => {
    if (record) {
      record.answer = picked(form, "answer"); record.confidence = Number(picked(form, "confidence")); record.share = picked(form, "share");
      record.time_ms = Math.round(performance.now() - state.shownAt); record.sources_opened = state.srcOpens.slice();
      record.answered_at = new Date().toISOString();
      if (arm.search) record.lookup = picked(form, "lookup");
    }
    done();
  });
  next.disabled = true;
  const a = el("div", "actions"); a.append(next); form.append(a);
  render(form);
  state.shownAt = performance.now();
}

/* Survey items depend on what the participant saw. */
const SURVEY = {
  1: [["enough_info", "I had enough information to judge these claims."],
      ["want_tool", "I would want a tool that shows sources before I share a claim."]],
  2: [["helpful", "The source passages helped me decide."],
      ["would_use", "I would use something like this before sharing a claim."]],
  3: [["helpful", "The tool's verdict and sources helped me decide."],
      ["overrelied", "I may have relied on the tool's verdict more than I should have."],
      ["would_use", "I would use something like this before sharing a claim."]],
  4: [["enough_info", "Searching gave me enough information to judge these claims."],
      ["want_tool", "I would want a tool that shows sources before I share a claim."]],
};

function screenSurvey() {
  const form = el("form");
  const items = SURVEY[state.arm];
  const check = () => go.disabled = !items.every(([n]) => picked(form, n));
  form.append(el("h1", null, "Last few questions"));
  items.forEach(([n, text]) => form.append(scale(n, text, "Strongly disagree", "Strongly agree", check)));
  const fs = el("fieldset"); fs.append(el("legend", null, "Anything confusing or missing? (optional)"));
  const ta = document.createElement("textarea"); ta.rows = 4; fs.append(ta); form.append(fs);
  const go = button("Submit", "primary", () => {
    state.post = Object.fromEntries(items.map(([n]) => [n, +picked(form, n)]));
    state.post.comments = ta.value.trim().slice(0, 2000);
    finish();
  });
  go.disabled = true; const a = el("div", "actions"); a.append(go); form.append(a); render(form);
}

function resultPayload() {
  const arm = ARMS[state.arm];
  return {
    study_version: CONFIG.STUDY_VERSION, data_source: STUDY_DATA.provenance, participant_id: state.pid, arm: state.arm,
    condition: arm.name, assignment: state.assignment, started_at: state.startedAt, finished_at: new Date().toISOString(),
    background: state.background, post: state.post,
    trials: state.trials.map(t => ({ number: t.number, claim_id: t.item.claim_id, condition: arm.name,
      model_verdict_shown: arm.verdict ? t.item.verdict : null, answer: t.answer, confidence: t.confidence, share: t.share,
      time_ms: t.time_ms, sources_opened: t.sources_opened || [], ...(arm.search ? { lookup: t.lookup } : {}) })),
  };
}

/* POST to the receiver. Try a normal request so the reply can be read; if the browser blocks reading it,
   send once more without reading (the receiver ignores a repeat of the same submission). */
async function submit(payload) {
  const body = JSON.stringify({ ...payload, token: CONFIG.TOKEN });
  const opts = { method: "POST", headers: { "Content-Type": "text/plain" }, body };
  try {
    const reply = await (await fetch(CONFIG.SUBMIT_URL, opts)).json();
    return reply.ok ? "confirmed" : "rejected";
  } catch {
    try { await fetch(CONFIG.SUBMIT_URL, { ...opts, mode: "no-cors" }); return "unconfirmed"; } catch { return "failed"; }
  }
}

async function finish() {
  const payload = resultPayload();
  const json = JSON.stringify(payload, null, 1);
  const status = el("p", "muted", CONFIG.SUBMIT_URL ? "Sending your answers…" : "Your answers were not sent anywhere. Please download the file below and send it to the study team.");
  render(el("h1", null, "Thank you"), el("p", null, "That is the end of the study."), status);
  if (CONFIG.SUBMIT_URL) {
    const result = await submit(payload);
    const text = { confirmed: "Your answers were saved. You can also download a copy below.",
      unconfirmed: "Your answers were sent, but we could not confirm they arrived. Please also download the file below and send it to the study team.",
      rejected: "The server did not accept your answers. Please download the file below and send it to the study team.",
      failed: "Sending failed. Please download the file below and send it to the study team." }[result];
    status.textContent = text; status.className = result === "confirmed" ? "muted" : "err";
  }
  const a = el("div", "actions");
  a.append(button("Download my answers", "secondary", () => {
    const url = URL.createObjectURL(new Blob([json], { type: "application/json" }));
    const link = document.createElement("a"); link.href = url; link.download = `claimcheck_${state.pid}.json`; link.click(); URL.revokeObjectURL(url);
  }));
  app.append(a);
  window.__studyResult = payload; // for testing
}

if (typeof STUDY_DATA === "undefined") render(el("p", "err", "Study data missing: study_claims.js did not load."));
else screenConsent();
