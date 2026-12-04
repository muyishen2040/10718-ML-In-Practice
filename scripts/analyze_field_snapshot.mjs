// Standalone field analysis: save as analyze_field_snapshot.mjs
// Usage: node analyze_field_snapshot.mjs raw_tab.csv frozen_distil_dev_predictions.jsonl output.json
// Export the raw sheet tab as CSV. Later submissions are excluded by the fixed snapshot cutoff.
// Source: analysis workbook Field_Dec03_Code; see docs/FINAL_REPRODUCTION.md.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
export function analyzeField(payloadRows, goldRows, frozenRows) {
  if (!payloadRows.length)
    throw Error("No study responses before the snapshot cutoff");
  for (const rows of [goldRows, frozenRows]) {
    if (new Set(rows.map((r) => r.claim_id)).size !== rows.length)
      throw Error("Duplicate prediction IDs");
  }

  const gold = new Map(goldRows.map((r) => [r.claim_id, r.true_label])),
    pred = new Map(frozenRows.map((r) => [r.claim_id, r.predicted_label]));
  const allowed = new Set([
      "Supported",
      "Refuted",
      "Not Enough Evidence",
      "Conflicting Evidence",
    ]),
    conds = {
      1: "claim_only",
      2: "evidence",
      3: "evidence_verdict",
      4: "claim_search",
    };
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length,
    median = (a) => {
      const v = [...a].sort((x, y) => x - y),
        n = v.length;
      return n % 2 ? v[(n - 1) / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    };
  const expectedIds = [
    ...new Set(payloadRows[0].payload.trials.map((t) => t.claim_id)),
  ].sort();
  const perSession = [];
  for (const row of payloadRows) {
    const p = row.payload,
      ids = p.trials.map((t) => t.claim_id).sort();
    if (
      p.trials.length !== 15 ||
      new Set(ids).size !== 15 ||
      JSON.stringify(ids) !== JSON.stringify(expectedIds)
    )
      throw Error("Claim-set mismatch");
    if (!Object.hasOwn(conds, p.arm) || p.condition !== conds[p.arm])
      throw Error("Arm mismatch");
    if (p.data_source !== "baseline_distilbert_bm25_top3")
      throw Error("Model provenance mismatch");
    if (p.participant_id !== row.code) throw Error("Participant code mismatch");
    let S = 0,
      O = 0,
      FR = 0,
      FA = 0,
      four = 0,
      wrongAgreement = 0,
      wrongOpportunities = 0,
      shareOther = 0;
    for (const t of p.trials) {
      const y = gold.get(t.claim_id),
        m = pred.get(t.claim_id);
      if (!allowed.has(y) || !allowed.has(m) || !allowed.has(t.answer))
        throw Error("Invalid label");
      if (t.condition !== p.condition) throw Error("Trial condition mismatch");
      if (
        !(
          Number.isFinite(t.confidence) &&
          t.confidence >= 1 &&
          t.confidence <= 5 &&
          Number.isFinite(t.time_ms) &&
          t.time_ms >= 0
        )
      )
        throw Error("Invalid outcome");
      if (p.condition === "evidence_verdict" && t.model_verdict_shown !== m)
        throw Error("Displayed model differs from saved baseline");
      if (p.condition !== "evidence_verdict" && t.model_verdict_shown !== null)
        throw Error("Verdict unexpectedly displayed");
      const supported = y === "Supported",
        accept = t.answer === "Supported",
        modelAccept = m === "Supported";
      supported ? S++ : O++;
      if (supported && !accept) FA++;
      if (!supported && accept) FR++;
      if (t.answer === y) four++;
      if (modelAccept !== supported) {
        wrongOpportunities++;
        if (accept === modelAccept) wrongAgreement++;
      }
      if (!supported && t.share === "yes") shareOther++;
    }
    if (S !== 5 || O !== 10) throw Error("Gold composition mismatch");
    perSession.push({
      id: row.code,
      row: row.row,
      serverTime: row.server_time,
      finishedAt: p.finished_at,
      condition: p.condition,
      arm: p.arm,
      version: p.study_version,
      supported: S,
      other: O,
      FR,
      FA,
      balancedAccuracy: 1 - 0.5 * (FR / O + FA / S),
      binaryCorrect: 15 - FR - FA,
      fourCorrect: four,
      medianSeconds: median(p.trials.map((t) => t.time_ms / 1000)),
      meanConfidence: mean(p.trials.map((t) => t.confidence)),
      sourceOpenTrials: p.trials.filter((t) =>
        Array.isArray(t.sources_opened)
          ? t.sources_opened.length > 0
          : Number(t.sources_opened) > 0,
      ).length,
      shareOther,
      wrongAgreement,
      wrongOpportunities,
    });
  }
  function summarize(sessions) {
    return Object.values(conds)
      .map((condition) => {
        const a = sessions.filter((x) => x.condition === condition);
        if (!a.length) return null;
        const sum = (k) => a.reduce((s, x) => s + x[k], 0),
          S = sum("supported"),
          O = sum("other"),
          FR = sum("FR"),
          FA = sum("FA"),
          n = a.length,
          ba = mean(a.map((x) => x.balancedAccuracy));
        return {
          condition,
          n,
          judgments: n * 15,
          balancedAccuracy: ba,
          variance:
            n > 1
              ? a.reduce((s, x) => s + (x.balancedAccuracy - ba) ** 2, 0) /
                (n - 1)
              : null,
          FR,
          FRdenominator: O,
          FRrate: FR / O,
          FA,
          FAdenominator: S,
          FArate: FA / S,
          binaryCorrect: sum("binaryCorrect"),
          binaryAccuracy: sum("binaryCorrect") / (15 * n),
          fourCorrect: sum("fourCorrect"),
          fourAccuracy: sum("fourCorrect") / (15 * n),
          medianSeconds: median(a.map((x) => x.medianSeconds)),
          meanConfidence: mean(a.map((x) => x.meanConfidence)),
          fastFlagCount: a.filter((x) => x.medianSeconds < 3).length,
          shareOther: sum("shareOther"),
          shareOtherDenominator: O,
          wrongAgreement: sum("wrongAgreement"),
          wrongOpportunities: sum("wrongOpportunities"),
        };
      })
      .filter(Boolean);
  }
  const ordered = [...perSession].sort(
      (a, b) => a.serverTime.localeCompare(b.serverTime) || a.row - b.row,
    ),
    first = new Map(),
    last = new Map(),
    duplicates = [];
  for (const s of ordered) {
    if (first.has(s.id)) duplicates.push(s);
    else first.set(s.id, s);
    last.set(s.id, s);
  }
  const countsByVersion = (rows) =>
    Object.fromEntries(
      [...new Set(rows.map((x) => x.version))].map((v) => [
        v,
        rows.filter((x) => x.version === v).length,
      ]),
    );
  const selected = [...first.values()],
    latest = [...last.values()];
  return {
    rawSubmissions: perSession.length,
    rawJudgments: perSession.length * 15,
    rawVersionCounts: countsByVersion(perSession),
    retainedVersionCounts: countsByVersion(selected),
    retainedCodes: selected.length,
    retainedJudgments: selected.length * 15,
    excludedLater: duplicates.map((x) => ({
      id: x.id,
      row: x.row,
      condition: x.condition,
      version: x.version,
      serverTime: x.serverTime,
    })),
    snapshotLastServerTime: ordered.at(-1).serverTime,
    claimIds: expectedIds,
    participants: selected,
    summary: summarize(selected),
    latestSensitivity: summarize(latest),
    rawSummary: summarize(perSession),
    scope:
      "Same 15 claims; earliest received submission per code; eligibility, allocation and search protocol require confirmation.",
  };
}
export function fieldWelchIntervals(summary) {
  function logGamma(z) {
    const c = [
      676.5203681218851, -1259.1392167224028, 771.32342877765313,
      -176.6150291621406, 12.507343278686905, -0.13857109526572012,
      9.984369578019572e-6, 1.5056327351493116e-7,
    ];
    if (z < 0.5)
      return (
        Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z)
      );
    z -= 1;
    let x = 0.9999999999998099;
    for (let i = 0; i < c.length; i++) x += c[i] / (z + i + 1);
    const t = z + 7.5;
    return (
      0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x)
    );
  }
  function studentCDF(t, df) {
    if (t === 0) return 0.5;
    const x = Math.abs(t),
      norm = Math.exp(
        logGamma((df + 1) / 2) -
          logGamma(df / 2) -
          0.5 * Math.log(df * Math.PI),
      ),
      N = 4096,
      h = x / N;
    const dens = (u) =>
      norm * Math.exp(-0.5 * (df + 1) * Math.log1p((u * u) / df));
    let s = dens(0) + dens(x);
    for (let i = 1; i < N; i++) s += (i % 2 ? 4 : 2) * dens(i * h);
    return Math.max(0, Math.min(1, 0.5 + (Math.sign(t) * s * h) / 3));
  }
  function critical(df) {
    let lo = 0,
      hi = 20;
    for (let i = 0; i < 55; i++) {
      const m = (lo + hi) / 2;
      if (studentCDF(m, df) < 0.975) lo = m;
      else hi = m;
    }
    return (lo + hi) / 2;
  }
  if (
    Math.abs(critical(5) - 2.5705818356) > 1e-6 ||
    Math.abs(critical(10) - 2.228138852) > 1e-6
  )
    throw Error("t quantile check failed");
  const pairs = [
    ["evidence_verdict", "claim_only"],
    ["evidence", "claim_only"],
    ["evidence_verdict", "evidence"],
    ["evidence_verdict", "claim_search"],
    ["claim_search", "claim_only"],
  ];
  return pairs
    .map(([A, B]) => {
      const a = summary.find((x) => x.condition === A),
        b = summary.find((x) => x.condition === B);
      if (!a || !b) return null;
      const va = a.variance / a.n,
        vb = b.variance / b.n,
        se = Math.sqrt(va + vb),
        df = (va + vb) ** 2 / (va ** 2 / (a.n - 1) + vb ** 2 / (b.n - 1)),
        delta = a.balancedAccuracy - b.balancedAccuracy,
        t = critical(df);
      return {
        A,
        B,
        nA: a.n,
        nB: b.n,
        delta,
        standardError: se,
        df,
        critical: t,
        lower: delta - t * se,
        upper: delta + t * se,
        primary: A === "evidence_verdict" && B === "claim_only",
        caveat:
          "Unadjusted participant-level Welch interval; provisional duplicate rule, fixed selected claims and unverified allocation; not a causal-effect guarantee.",
      };
    })
    .filter(Boolean);
}
export function parseCSV(s) {
  const rows = [];
  let row = [],
    cell = "",
    quoted = false;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === '"') {
      if (quoted && s[i + 1] === '"') {
        cell += '"';
        i++;
      } else quoted = !quoted;
    } else if (c === "," && !quoted) {
      row.push(cell);
      cell = "";
    } else if ((c === "\n" || c === "\r") && !quoted) {
      if (c === "\r" && s[i + 1] === "\n") i++;
      row.push(cell);
      if (row.some((x) => x !== "")) rows.push(row);
      row = [];
      cell = "";
    } else cell += c;
  }
  row.push(cell);
  if (row.some((x) => x !== "")) rows.push(row);
  return rows;
}
if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href
) {
  const paths = process.argv.slice(2);
  if (paths.length !== 3)
    throw Error(
      "Usage: node scripts/analyze_field_snapshot.mjs RAW_CSV FROZEN_PREDICTIONS_JSONL OUTPUT_JSON",
    );
  const rows = parseCSV(readFileSync(paths[0], "utf8").replace(/^\uFEFF/, ""));
  if (
    JSON.stringify(rows[0]?.slice(0, 4)) !==
    JSON.stringify(["server_time", "participant_id", "finished_at", "json"])
  )
    throw Error("Unexpected source columns");
  const cutoff = "2026-12-01T13:20:30.671Z";
  const payloads = rows
    .slice(1)
    .map((r, i) => ({
      row: i + 2,
      server_time: r[0],
      code: r[1],
      finished_at: r[2],
      payload: JSON.parse(r[3]),
    }))
    .filter((r) => r.server_time <= cutoff);
  const frozen = readFileSync(paths[1], "utf8")
    .trim()
    .split(/\r?\n/)
    .map((x) => JSON.parse(x));
  const analysis = analyzeField(payloads, frozen, frozen);
  analysis.comparisons = fieldWelchIntervals(analysis.summary);
  writeFileSync(paths[2], JSON.stringify(analysis, null, 2) + "\n");
  console.log("Saved", paths[2]);
}
