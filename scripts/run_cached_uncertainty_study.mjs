// Standalone reproduction: save as run_cached_uncertainty_study.mjs
// Usage: node run_cached_uncertainty_study.mjs qa_holdout.jsonl qa_dev.jsonl raw_holdout.jsonl raw_dev.jsonl results.json
// Exact inputs and provenance: docs/FINAL_REPRODUCTION.md, configs/uncertainty_study.json.
// Transferred from the analysis workbook's Code tab; input validation added.
// No model inference or external package is needed.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
export function runUncertaintyStudy(datasets, configs) {
  validateDatasets(datasets, configs);
  const EPS = 1e-8,
    labels = [
      "Supported",
      "Refuted",
      "Not Enough Evidence",
      "Conflicting Evidence",
    ];
  const clamp = (p) => Math.max(EPS, Math.min(1 - EPS, p));
  const sigmoid = (z) =>
    z >= 0 ? 1 / (1 + Math.exp(-z)) : Math.exp(z) / (1 + Math.exp(z));
  const logit = (p) => Math.log(clamp(p) / (1 - clamp(p)));
  const fnv = (s) => {
    let h = 2166136261;
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return h >>> 0;
  };
  const nll = (rows, predict) =>
    rows.reduce((s, r) => {
      const p = clamp(predict(r));
      return s - (r.y ? Math.log(p) : Math.log1p(-p));
    }, 0) / rows.length;
  function golden(f, lo, hi) {
    const phi = (Math.sqrt(5) - 1) / 2;
    let a = lo,
      b = hi,
      c = b - phi * (b - a),
      d = a + phi * (b - a),
      fc = f(c),
      fd = f(d);
    for (let i = 0; i < 120; i++) {
      if (fc < fd) {
        b = d;
        d = c;
        fd = fc;
        c = b - phi * (b - a);
        fc = f(c);
      } else {
        a = c;
        c = d;
        fc = fd;
        d = a + phi * (b - a);
        fd = f(d);
      }
    }
    return (a + b) / 2;
  }
  function split(rows) {
    const cal = [],
      threshold = [];
    for (const y of [0, 1]) {
      const g = rows
        .filter((r) => r.y === y)
        .sort(
          (a, b) =>
            fnv("718:" + a.id) - fnv("718:" + b.id) || a.id.localeCompare(b.id),
        );
      g.forEach((r, i) => (i % 2 === 0 ? cal : threshold).push(r));
    }
    return { cal, threshold };
  }
  function fitPlatt(rows) {
    const lambda = 0.001;
    const objective = (a, b) =>
      nll(rows, (r) => sigmoid(a * r.z + b)) + 0.5 * lambda * a * a;
    let a = 1,
      b = 0;
    for (let iter = 0; iter < 100; iter++) {
      let ga = lambda * a,
        gb = 0,
        haa = lambda,
        hab = 0,
        hbb = 1e-9;
      for (const r of rows) {
        const q = sigmoid(a * r.z + b),
          w = q * (1 - q),
          e = q - r.y;
        ga += (e * r.z) / rows.length;
        gb += e / rows.length;
        haa += (w * r.z * r.z) / rows.length;
        hab += (w * r.z) / rows.length;
        hbb += w / rows.length;
      }
      const det = haa * hbb - hab * hab;
      const da = (hbb * ga - hab * gb) / det,
        db = (haa * gb - hab * ga) / det;
      let step = 1,
        ok = false,
        na = a,
        nb = b;
      const old = objective(a, b);
      for (let j = 0; j < 30; j++) {
        na = Math.max(0, a - step * da);
        nb = b - step * db;
        if (objective(na, nb) <= old + 1e-12) {
          ok = true;
          break;
        }
        step *= 0.5;
      }
      if (!ok) break;
      const delta = Math.max(Math.abs(na - a), Math.abs(nb - b));
      a = na;
      b = nb;
      if (delta < 1e-10) break;
    }
    return { slope: a, intercept: b, lambda, objective: objective(a, b) };
  }
  function calibration(rows, score) {
    const bins = Array.from({ length: 10 }, (_, i) => ({
      lower: i / 10,
      upper: (i + 1) / 10,
      count: 0,
      sumP: 0,
      sumY: 0,
    }));
    let brier = 0;
    for (const r of rows) {
      const p = score(r);
      brier += (p - r.y) ** 2;
      const bin = bins[Math.min(9, Math.floor(p * 10))];
      bin.count++;
      bin.sumP += p;
      bin.sumY += r.y;
    }
    const reliability = bins.map((b) => ({
      lower: b.lower,
      upper: b.upper,
      n: b.count,
      meanProbability: b.count ? b.sumP / b.count : null,
      supportedFraction: b.count ? b.sumY / b.count : null,
    }));
    return {
      n: rows.length,
      nll: nll(rows, score),
      binaryBrier: brier / rows.length,
      ece: reliability.reduce(
        (s, b) =>
          s +
          (b.n
            ? (b.n / rows.length) *
              Math.abs(b.meanProbability - b.supportedFraction)
            : 0),
        0,
      ),
      bins: reliability,
    };
  }
  function scoreRows(rows) {
    const n = rows.length,
      S = rows.filter((r) => r.y === 1).length,
      O = n - S,
      FR = rows.filter((r) => r.y === 0 && r.accept).length,
      FA = rows.filter((r) => r.y === 1 && !r.accept).length;
    return {
      n,
      supported: S,
      other: O,
      correct: n - FR - FA,
      errors: FR + FA,
      errorRate: n ? (FR + FA) / n : null,
      accuracy: n ? 1 - (FR + FA) / n : null,
      balancedAccuracy: S && O ? 1 - 0.5 * (FR / O + FA / S) : null,
      FR,
      FRdenominator: O,
      FRrate: O ? FR / O : null,
      FA,
      FAdenominator: S,
      FArate: S ? FA / S : null,
    };
  }
  function coverageMetrics(all, kept) {
    const m = scoreRows(kept),
      S = all.filter((r) => r.y === 1).length;
    return {
      ...m,
      total: all.length,
      abstained: all.length - kept.length,
      coverage: kept.length / all.length,
      supportedCoverage: S ? m.supported / S : null,
      otherCoverage: all.length - S ? m.other / (all.length - S) : null,
      keptIds: kept.map((r) => r.id),
    };
  }
  const summarizeModels = [];
  let commonSplit = null;
  for (const model of ["qa", "raw"]) {
    const adapt = (r) => ({
      id: r.claim_id,
      y: r.true_label === "Supported" ? 1 : 0,
      accept: r.predicted_label === "Supported",
      p: clamp(r.probabilities.Supported),
      z: logit(r.probabilities.Supported),
      fourConfidence: Math.max(...labels.map((l) => r.probabilities[l])),
      predicted: r.predicted_label,
      trueLabel: r.true_label,
    });
    const holdout = datasets[model].holdout.map(adapt),
      dev = datasets[model].dev.map(adapt);
    const { cal, threshold } = split(holdout);
    if (
      commonSplit &&
      JSON.stringify(commonSplit.cal) !== JSON.stringify(cal.map((r) => r.id))
    )
      throw Error("Calibrator partitions differ between models");
    commonSplit = {
      cal: cal.map((r) => r.id),
      threshold: threshold.map((r) => r.id),
    };
    const logT = golden(
        (v) => nll(cal, (r) => sigmoid(r.z / Math.exp(v))),
        Math.log(0.05),
        Math.log(20),
      ),
      T = Math.exp(logT),
      platt = fitPlatt(cal);
    const scores = {
      raw: (r) => r.p,
      temperature: (r) => sigmoid(r.z / T),
      platt: (r) => sigmoid(platt.slope * r.z + platt.intercept),
    };
    const confidence = {
      fourWayMax: (r) => r.fourConfidence,
      binaryRaw: (r) => (r.accept ? r.p : 1 - r.p),
      binaryTemperature: (r) =>
        r.accept ? scores.temperature(r) : 1 - scores.temperature(r),
      binaryPlatt: (r) => (r.accept ? scores.platt(r) : 1 - scores.platt(r)),
    };
    const calResults = {},
      thresholdResults = {},
      devCalibration = {};
    for (const [name, score] of Object.entries(scores)) {
      calResults[name] = calibration(cal, score);
      thresholdResults[name] = calibration(threshold, score);
      devCalibration[name] = calibration(dev, score);
    }
    const matched = [],
      operating = [];
    for (const [method, conf] of Object.entries(confidence)) {
      for (const target of [1, 0.9, 0.8, 0.5]) {
        const k = Math.round(dev.length * target),
          ranked = [...dev].sort(
            (a, b) => conf(b) - conf(a) || a.id.localeCompare(b.id),
          ),
          kept = ranked.slice(0, k);
        matched.push({
          method,
          targetCoverage: target,
          diagnosticOnly:
            "Cutoff uses unlabeled dev score ordering; not a deployed fixed threshold",
          ...coverageMetrics(dev, kept),
        });
      }
      for (const target of [0.9, 0.8, 0.5]) {
        const k = Math.round(threshold.length * target),
          ranked = [...threshold].sort(
            (a, b) => conf(b) - conf(a) || a.id.localeCompare(b.id),
          );
        const cutoff = conf(ranked[Math.max(0, k - 1)]),
          kept = dev.filter((r) => conf(r) >= cutoff),
          held = threshold.filter((r) => conf(r) >= cutoff);
        operating.push({
          method,
          targetValidationCoverage: target,
          cutoff,
          validationCovered: held.length,
          validationN: threshold.length,
          validationCoverage: held.length / threshold.length,
          ...coverageMetrics(dev, kept),
        });
      }
    }
    const getRanking = (score) =>
      [...dev]
        .sort((a, b) => score(b) - score(a) || a.id.localeCompare(b.id))
        .map((r) => r.id)
        .join("|");
    const rankingChecks = {
      temperaturePreservesSupportedRanking:
        getRanking(scores.raw) === getRanking(scores.temperature),
      plattPreservesSupportedRanking:
        getRanking(scores.raw) === getRanking(scores.platt),
    };
    const details = dev.map((r) => ({
      claim_id: r.id,
      true_label: r.trueLabel,
      predicted_label: r.predicted,
      raw_supported_score: r.p,
      temperature_supported_score: scores.temperature(r),
      platt_supported_score: scores.platt(r),
      confidence: Object.fromEntries(
        Object.entries(confidence).map(([k, v]) => [k, v(r)]),
      ),
    }));
    summarizeModels.push({
      model,
      checkpoint: configs[model].checkpoint,
      weightHashes: configs[model].weight_hashes,
      calibrationN: cal.length,
      calibrationSupported: cal.filter((r) => r.y).length,
      thresholdN: threshold.length,
      thresholdSupported: threshold.filter((r) => r.y).length,
      temperature: T,
      platt,
      holdout: scoreRows(holdout),
      dev: scoreRows(dev),
      calibrationFit: calResults,
      thresholdSplitCalibration: thresholdResults,
      devCalibration,
      rankingChecks,
      matchedCoverage: matched,
      fixedValidationCutoffs: operating,
      devDetails: details,
    });
  }
  return {
    analysis: "Cached probability uncertainty study",
    version: "uq_cached_probabilities_v1",
    seed: 718,
    scope:
      "Pre-refit training-selected reader and corrected raw control; trained weights and argmax decisions frozen",
    split: {
      ...commonSplit,
      method:
        "FNV-1a hash of 718:claim_id; sort within binary label; alternate calibration and threshold split",
      randomTemporalCaveat:
        "This is the earlier grouped training holdout, not the Spring/Summer temporal models; dev is later and repeatedly inspected",
    },
    primaryReferenceCoverage: 0.8,
    models: summarizeModels,
  };
}
export function addPairedBrierIntervals(result) {
  let state = 718;
  const rand = () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  };
  const quant = (v, p) => {
    const x = [...v].sort((a, b) => a - b),
      i = (x.length - 1) * p,
      l = Math.floor(i);
    return x[l] + (i - l) * (x[Math.min(l + 1, x.length - 1)] - x[l]);
  };
  for (const m of result.models) {
    m.pairedBrierIntervals = {};
    for (const method of ["temperature", "platt"]) {
      const groups = [0, 1].map((y) =>
        m.devDetails.filter(
          (r) => (r.true_label === "Supported" ? 1 : 0) === y,
        ),
      );
      const dif = (r) => {
        const y = r.true_label === "Supported" ? 1 : 0;
        return (
          (r[method + "_supported_score"] - y) ** 2 -
          (r.raw_supported_score - y) ** 2
        );
      };
      const draws = [];
      for (let b = 0; b < 3000; b++) {
        let sum = 0;
        for (const g of groups)
          for (let j = 0; j < g.length; j++)
            sum += dif(g[Math.floor(rand() * g.length)]);
        draws.push(sum / m.devDetails.length);
      }
      m.pairedBrierIntervals[method] = {
        delta:
          m.devCalibration[method].binaryBrier -
          m.devCalibration.raw.binaryBrier,
        lower: quant(draws, 0.025),
        upper: quant(draws, 0.975),
        bootstrapReplicates: 3000,
        caveat:
          "Class-stratified paired claim bootstrap with calibration/model fixed; excludes fitting uncertainty, dependent claims and repeated dev inspection.",
      };
    }
  }
  return result;
}
function validateDatasets(datasets, configs) {
  const canonical = new Set([
    "Supported",
    "Refuted",
    "Not Enough Evidence",
    "Conflicting Evidence",
  ]);
  for (const model of ["qa", "raw"]) {
    for (const partition of ["holdout", "dev"]) {
      const rows = datasets[model][partition];
      if (
        !rows.length ||
        new Set(rows.map((r) => r.claim_id)).size !== rows.length
      )
        throw Error(
          `${model}/${partition}: empty input or duplicate claim IDs`,
        );
      for (const r of rows) {
        if (
          !r.claim_id ||
          !canonical.has(r.true_label) ||
          !canonical.has(r.predicted_label)
        )
          throw Error("Missing claim ID or invalid label");
        const probabilities = [...canonical].map((l) => r.probabilities?.[l]);
        if (
          probabilities.some((p) => !Number.isFinite(p) || p < 0 || p > 1) ||
          Math.abs(probabilities.reduce((s, p) => s + p, 0) - 1) > 1e-5
        )
          throw Error("Invalid four-class probability map");
      }
      const expected = configs?.[model]?.holdout_ids;
      if (
        partition === "holdout" &&
        expected &&
        JSON.stringify([...expected].sort()) !==
          JSON.stringify(rows.map((r) => r.claim_id).sort())
      )
        throw Error("Holdout IDs differ from the recorded checkpoint");
    }
    const held = new Set(datasets[model].holdout.map((r) => r.claim_id));
    if (datasets[model].dev.some((r) => held.has(r.claim_id)))
      throw Error("Calibration/threshold claims overlap evaluation claims");
  }
  for (const partition of ["holdout", "dev"]) {
    const qa = new Map(
      datasets.qa[partition].map((r) => [r.claim_id, r.true_label]),
    );
    if (
      qa.size !== datasets.raw[partition].length ||
      datasets.raw[partition].some((r) => qa.get(r.claim_id) !== r.true_label)
    )
      throw Error("Model evaluation IDs or labels differ");
  }
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href
) {
  const paths = process.argv.slice(2);
  if (paths.length !== 5)
    throw Error(
      "Usage: node scripts/run_cached_uncertainty_study.mjs QA_HOLDOUT QA_DEV RAW_HOLDOUT RAW_DEV OUTPUT_JSON",
    );
  const read = (p) =>
    readFileSync(p, "utf8")
      .trim()
      .split(/\r?\n/)
      .map((x) => JSON.parse(x));
  const datasets = {
    qa: { holdout: read(paths[0]), dev: read(paths[1]) },
    raw: { holdout: read(paths[2]), dev: read(paths[3]) },
  };
  const configs = JSON.parse(
    readFileSync(
      new URL("../configs/uncertainty_study.json", import.meta.url),
      "utf8",
    ),
  );
  const results = addPairedBrierIntervals(
    runUncertaintyStudy(datasets, configs),
  );
  writeFileSync(paths[4], JSON.stringify(results, null, 2) + "\n");
  console.log("Saved", paths[4]);
}
