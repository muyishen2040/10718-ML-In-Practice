import assert from "node:assert/strict";
import test from "node:test";
import { runUncertaintyStudy } from "../scripts/run_cached_uncertainty_study.mjs";
import {
  analyzeField,
  fieldWelchIntervals,
  parseCSV,
} from "../scripts/analyze_field_snapshot.mjs";

const labels = [
  "Supported",
  "Refuted",
  "Not Enough Evidence",
  "Conflicting Evidence",
];
function probabilityRows(prefix, n) {
  return Array.from({ length: n }, (_, i) => {
    const supported = i % 2 === 0;
    const p = supported ? (i % 6 ? 0.65 : 0.35) : i % 5 ? 0.2 : 0.55;
    return {
      claim_id: prefix + i,
      true_label: supported ? "Supported" : "Refuted",
      predicted_label: p > 0.5 ? "Supported" : "Refuted",
      probabilities: {
        Supported: p,
        Refuted: (1 - p) * 0.7,
        "Not Enough Evidence": (1 - p) * 0.2,
        "Conflicting Evidence": (1 - p) * 0.1,
      },
    };
  });
}
function dataset() {
  const one = {
    holdout: probabilityRows("train:", 40),
    dev: probabilityRows("dev:", 20),
  };
  return { qa: structuredClone(one), raw: structuredClone(one) };
}
const config = { qa: {}, raw: {} };

test("calibration and cutoffs do not use dev labels or change verdicts", () => {
  const source = dataset(),
    changed = structuredClone(source);
  for (const model of ["qa", "raw"]) {
    [changed[model].dev[0].true_label, changed[model].dev[1].true_label] = [
      changed[model].dev[1].true_label,
      changed[model].dev[0].true_label,
    ];
  }
  const a = runUncertaintyStudy(source, config),
    b = runUncertaintyStudy(changed, config);
  assert.equal(new Set([...a.split.cal, ...a.split.threshold]).size, 40);
  assert.equal(a.split.cal.length, 20);
  assert.equal(a.split.threshold.length, 20);
  for (let i = 0; i < 2; i++) {
    assert.equal(a.models[i].temperature, b.models[i].temperature);
    assert.deepEqual(a.models[i].platt, b.models[i].platt);
    assert.deepEqual(
      a.models[i].fixedValidationCutoffs.map((r) => r.cutoff),
      b.models[i].fixedValidationCutoffs.map((r) => r.cutoff),
    );
    assert.deepEqual(
      a.models[i].devDetails.map((r) => r.predicted_label),
      source[["qa", "raw"][i]].dev.map((r) => r.predicted_label),
    );
    assert.deepEqual(
      a.models[i].matchedCoverage.find(
        (r) => r.method === "binaryRaw" && r.targetCoverage === 0.8,
      ).keptIds,
      a.models[i].matchedCoverage.find(
        (r) => r.method === "binaryTemperature" && r.targetCoverage === 0.8,
      ).keptIds,
    );
  }
});

test("uncertainty analysis rejects overlapping claims and invalid probabilities", () => {
  const overlap = dataset();
  for (const model of ["qa", "raw"]) overlap[model].dev[0].claim_id = "train:0";
  assert.throws(() => runUncertaintyStudy(overlap, config), /overlap/);
  const bad = dataset();
  bad.raw.dev[0].probabilities.Supported = NaN;
  assert.throws(() => runUncertaintyStudy(bad, config), /probability/);
  const mismatch = dataset();
  mismatch.raw.dev.pop();
  assert.throws(() => runUncertaintyStudy(mismatch, config), /differ/);
});

const frozen = Array.from({ length: 15 }, (_, i) => ({
  claim_id: "claim:" + i,
  true_label: i < 5 ? "Supported" : "Refuted",
  predicted_label: i < 3 || i === 5 ? "Supported" : "Refuted",
}));
function response(code, arm, time, perfect = true, row = 2) {
  const condition = {
    1: "claim_only",
    2: "evidence",
    3: "evidence_verdict",
    4: "claim_search",
  }[arm];
  return {
    code,
    row,
    server_time: time,
    payload: {
      participant_id: code,
      arm,
      condition,
      study_version: "study-1.1",
      data_source: "baseline_distilbert_bm25_top3",
      finished_at: time,
      trials: frozen.map((r, i) => ({
        claim_id: r.claim_id,
        condition,
        answer: perfect ? r.true_label : "Supported",
        confidence: 4,
        time_ms: 4000 + i,
        model_verdict_shown: arm === 3 ? r.predicted_label : null,
        sources_opened: [],
        share: "no",
      })),
    },
  };
}

test("field snapshot keeps earliest code and uses both error denominators", () => {
  const a = response("A", 1, "2026-12-01T10:00:00Z");
  const later = response("A", 1, "2026-12-01T11:00:00Z", false, 4);
  const b = response("B", 2, "2026-12-01T10:30:00Z", false, 3);
  const result = analyzeField([later, b, a], frozen, frozen);
  assert.equal(result.rawSubmissions, 3);
  assert.equal(result.retainedCodes, 2);
  assert.equal(result.retainedJudgments, 30);
  assert.equal(result.excludedLater[0].row, 4);
  assert.equal(result.summary[0].balancedAccuracy, 1);
  assert.equal(result.summary[1].FR, 10);
  assert.equal(result.summary[1].FRdenominator, 10);
  assert.equal(result.summary[1].FAdenominator, 5);
  assert.equal(result.summary[1].balancedAccuracy, 0.5);
});

test("field analysis rejects missing model predictions and altered displayed verdicts", () => {
  const r = response("A", 3, "2026-12-01T10:00:00Z");
  assert.throws(
    () => analyzeField([r], frozen, frozen.slice(1)),
    /Invalid label/,
  );
  r.payload.trials[0].model_verdict_shown = "Refuted";
  assert.throws(() => analyzeField([r], frozen, frozen), /Displayed model/);
});

test("CSV export parser preserves quoted JSON, commas and line breaks", () => {
  assert.deepEqual(
    parseCSV('code,json\r\n"A","{""x"":""a,b""}"\r\n"B","two\nlines"\r\n'),
    [
      ["code", "json"],
      ["A", '{"x":"a,b"}'],
      ["B", "two\nlines"],
    ],
  );
});

test("Welch interval matches a known participant-level calculation", () => {
  const result = fieldWelchIntervals([
    {
      condition: "evidence_verdict",
      n: 10,
      balancedAccuracy: 0.79,
      variance: 0.002666666666666667,
    },
    {
      condition: "claim_only",
      n: 10,
      balancedAccuracy: 0.55,
      variance: 0.015555555555555552,
    },
  ])[0];
  assert.ok(Math.abs(result.delta - 0.24) < 1e-12);
  assert.ok(Math.abs(result.lower - 0.14698989286952063) < 1e-8);
  assert.ok(Math.abs(result.upper - 0.3330101071304789) < 1e-8);
});
