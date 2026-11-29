"""Check and analyse results of the between-subjects user study (study-1.0 and 1.1).

    python3 scripts/analyze_study_v1.py --raw-csv raw_sheet.csv --gold claims.csv [--csv judgements.csv]
        [--participants-csv participants.csv] [--summary-md summary.md]
    python3 scripts/analyze_study_v1.py RESULTS_DIR ...      (folder of downloaded per-person JSON files)

Each participant is in one arm for every claim: 1 claim only, 2 claim + three passages, 3 claim + passages +
the saved baseline's verdict, 4 claim only with free web search (study-1.1; each trial records what was looked up). Metrics follow report Part 1, computed per participant and then averaged with
equal weight within each arm:
  balanced accuracy of the trust decision (accept = answered Supported), false reassurance (non-Supported
  claims accepted / non-Supported claims judged), false alarm (Supported claims withheld / Supported claims
  judged), four-way accuracy, confidence, time, share rates.
Arm differences use Welch's t interval on participant-level balanced accuracy. Over-reliance compares how
often people made the baseline's wrong accept/withhold decision in arm 3 with the other arms on the same claims.

--gold takes the saved dev predictions (jsonl) or a CSV with claim_id, gold, model (see the study package).
The earlier within-subject pilot uses scripts/analyze_study_results.py.
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_study_results import ANSWERS, T_CRIT, load_gold, mean, median  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARMS = {1: "claim_only", 2: "evidence", 3: "evidence_verdict", 4: "claim_search"}
ARM_LABEL = {1: "Claim only", 2: "Claim + sources", 3: "Claim + sources + verdict", 4: "Claim + own search"}
LOOKUP = {"none": "looked nothing up", "searched": "searched, no fact-check found",
          "factcheck": "found a fact-check", "ai": "asked an AI assistant"}
SHARE = {"yes", "not_sure", "no"}
SURVEY = {1: ("enough_info", "want_tool"), 2: ("helpful", "would_use"), 3: ("helpful", "overrelied", "would_use"),
          4: ("enough_info", "want_tool")}
FIELDS = ["participant_id", "arm", "condition", "number", "claim_id", "gold", "model_verdict", "model_verdict_shown",
          "answer", "accepted", "decision_correct", "four_way_correct", "confidence", "share", "shared",
          "time_ms", "sources_opened", "lookup", "model_wrong_decision", "made_model_decision"]
PARTICIPANT_FIELDS = ["participant_id", "arm", "condition", "n", "n_supported", "n_other", "balanced_accuracy",
                      "decision_accuracy", "four_way_accuracy", "false_reassurance", "fr_denominator", "false_alarm",
                      "fa_denominator", "mean_confidence", "median_time_s", "share_yes", "share_yes_non_supported",
                      "sources_opened_trials"]


def check(result, n_claims):
    """Problems with one participant's result (empty list = fine)."""
    problems = []
    arm = result.get("arm")
    if arm not in ARMS:
        return [f"unknown arm {arm!r}"]
    if result.get("condition") != ARMS[arm]:
        problems.append(f"condition {result.get('condition')!r} does not match arm {arm}")
    trials = result.get("trials") or []
    if len(trials) != n_claims:
        problems.append(f"{len(trials)} trials, expected {n_claims}")
    if len({t.get("claim_id") for t in trials}) != len(trials):
        problems.append("a claim appears twice")
    for t in trials:
        n = t.get("number")
        if t.get("answer") not in ANSWERS or not isinstance(t.get("confidence"), int) or not 1 <= t["confidence"] <= 5:
            problems.append(f"trial {n}: missing or invalid answer/confidence")
        if t.get("share") not in SHARE:
            problems.append(f"trial {n}: missing share answer")
        if not isinstance(t.get("time_ms"), (int, float)) or t["time_ms"] <= 0:
            problems.append(f"trial {n}: missing time")
        if (t.get("model_verdict_shown") is not None) != (arm == 3):
            problems.append(f"trial {n}: verdict shown does not match arm {arm}")
        if arm in (1, 4) and t.get("sources_opened"):
            problems.append(f"trial {n}: sources opened in a claim-only arm")
        if (t.get("lookup") in LOOKUP) != (arm == 4):
            problems.append(f"trial {n}: lookup answer does not match arm {arm}")
    post = result.get("post") or {}
    if not all(post.get(k) for k in SURVEY[arm]):
        problems.append("survey missing")
    return problems


def flatten(result, gold):
    rows = []
    for t in result["trials"]:
        g = gold.get(t["claim_id"], {})
        gold_label, model = g.get("gold"), g.get("model")
        accepted = int(t["answer"] == "Supported")
        row = {"participant_id": result["participant_id"], "arm": result["arm"], "condition": result["condition"],
               "number": t["number"], "claim_id": t["claim_id"], "gold": gold_label, "model_verdict": model,
               "model_verdict_shown": t.get("model_verdict_shown"), "answer": t["answer"], "accepted": accepted,
               "confidence": t["confidence"], "share": t["share"], "shared": int(t["share"] == "yes"),
               "time_ms": t["time_ms"], "sources_opened": len(t.get("sources_opened") or []), "lookup": t.get("lookup")}
        if gold_label:
            row["decision_correct"] = int(accepted == (gold_label == "Supported"))
            row["four_way_correct"] = int(t["answer"] == gold_label)
            row["model_wrong_decision"] = int((model == "Supported") != (gold_label == "Supported"))
            row["made_model_decision"] = int(accepted == (model == "Supported"))
        rows.append(row)
    return rows


def participant_metrics(rows):
    sup = [r for r in rows if r["gold"] == "Supported"]
    other = [r for r in rows if r["gold"] != "Supported"]
    sens = mean([r["accepted"] for r in sup]) if sup else float("nan")
    spec = mean([1 - r["accepted"] for r in other]) if other else float("nan")
    return {"n": len(rows), "n_supported": len(sup), "n_other": len(other),
            "balanced_accuracy": (sens + spec) / 2 if sup and other else float("nan"),
            "decision_accuracy": mean([r["decision_correct"] for r in rows]),
            "four_way_accuracy": mean([r["four_way_correct"] for r in rows]),
            "false_reassurance": sum(r["accepted"] for r in other), "fr_denominator": len(other),
            "false_alarm": sum(1 - r["accepted"] for r in sup), "fa_denominator": len(sup),
            "mean_confidence": mean([r["confidence"] for r in rows]),
            "median_time_s": median([r["time_ms"] for r in rows]) / 1000,
            "share_yes": sum(r["shared"] for r in rows),
            "share_yes_non_supported": sum(r["shared"] for r in other),
            "sources_opened_trials": sum(1 for r in rows if r["sources_opened"])}


def participant_table(rows):
    by = defaultdict(list)
    for r in rows:
        if r.get("gold"):
            by[(r["participant_id"], r["arm"], r["condition"])].append(r)
    return [{"participant_id": pid, "arm": arm, "condition": cond, **participant_metrics(rs)}
            for (pid, arm, cond), rs in sorted(by.items(), key=lambda kv: (kv[0][1], kv[0][0]))]


def mean_ci(values):
    values = [v for v in values if v == v]
    n = len(values)
    if n < 2:
        return (values[0] if values else float("nan")), float("nan"), float("nan"), float("nan"), n
    m = sum(values) / n
    sd = (sum((v - m) ** 2 for v in values) / (n - 1)) ** 0.5
    half = T_CRIT.get(n - 1, 1.96) * sd / n ** 0.5
    return m, sd, m - half, m + half, n


def welch(a, b):
    """Difference in means (a - b) with a Welch t 95% interval."""
    a = [v for v in a if v == v]
    b = [v for v in b if v == v]
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), float("nan")
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((v - ma) ** 2 for v in a) / (len(a) - 1) / len(a)
    vb = sum((v - mb) ** 2 for v in b) / (len(b) - 1) / len(b)
    se = (va + vb) ** 0.5
    if se == 0:
        return ma - mb, ma - mb, ma - mb
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = T_CRIT.get(max(1, int(df)), 1.96)   # rounding df down is slightly conservative
    return ma - mb, ma - mb - t * se, ma - mb + t * se


def pct(x):
    return "n/a" if x != x else f"{100 * x:.0f}%"


def pp(x):
    return "n/a" if x != x else f"{100 * x:+.0f} pp"


def summary_lines(rows):
    table = participant_table(rows)
    out = [f"{len(table)} participants, {len(rows)} judgements", ""]
    ba = {a: [t["balanced_accuracy"] for t in table if t["arm"] == a] for a in ARMS}
    out.append("By arm (participants weighted equally):")
    for a in ARMS:
        ts = [t for t in table if t["arm"] == a]
        if not ts:
            out.append(f"  {ARM_LABEL[a]}: no participants")
            continue
        m, sd, lo, hi, n = mean_ci(ba[a])
        fr, frd = sum(t["false_reassurance"] for t in ts), sum(t["fr_denominator"] for t in ts)
        fa, fad = sum(t["false_alarm"] for t in ts), sum(t["fa_denominator"] for t in ts)
        sh, shd = sum(t["share_yes"] for t in ts), sum(t["n"] for t in ts)
        shn = sum(t["share_yes_non_supported"] for t in ts)
        out.append(f"  {ARM_LABEL[a]} (n={n}): balanced accuracy {pct(m)} (95% CI {pct(lo)} to {pct(hi)}), "
                   f"decision accuracy {pct(mean([t['decision_accuracy'] for t in ts]))}, "
                   f"four-way {pct(mean([t['four_way_accuracy'] for t in ts]))}, "
                   f"confidence {mean([t['mean_confidence'] for t in ts]):.1f}/5, "
                   f"median time {median([t['median_time_s'] for t in ts]):.0f}s")
        out.append(f"      false reassurance {fr}/{frd} ({pct(fr / frd if frd else float('nan'))}), "
                   f"false alarm {fa}/{fad} ({pct(fa / fad if fad else float('nan'))}), "
                   f"would share {sh}/{shd} ({pct(sh / shd if shd else float('nan'))}), "
                   f"would share a non-Supported claim {shn}/{frd} ({pct(shn / frd if frd else float('nan'))})")
    out += ["", "Differences in balanced accuracy (Welch 95% interval):"]
    for x, y in ((3, 1), (2, 1), (3, 2), (2, 4), (3, 4), (4, 1)):
        d, lo, hi = welch(ba[x], ba[y])
        out.append(f"  {ARM_LABEL[x]} minus {ARM_LABEL[y]}: {pp(d)} ({pp(lo)} to {pp(hi)})")
    searched = [r for r in rows if r["arm"] == 4 and r.get("gold")]
    if searched:
        out += ["", "Claim + own search, by what the participant reported looking up (judgements, not people):"]
        for key, label in LOOKUP.items():
            rs = [r for r in searched if r["lookup"] == key]
            if rs:
                k = sum(r["decision_correct"] for r in rs)
                out.append(f"  {label}: {len(rs)}/{len(searched)} judgements, correct accept/withhold {k}/{len(rs)} ({pct(k / len(rs))})")
        out.append("  These claims were already fact-checked; a found fact-check is an answer that a new claim would not have.")
    wrong = [r for r in rows if r.get("model_wrong_decision") == 1]
    if wrong:
        out += ["", "Over-reliance check, on claims where the baseline's accept/withhold decision is wrong:"]
        for a in ARMS:
            ws = [r for r in wrong if r["arm"] == a]
            if ws:
                k = sum(r["made_model_decision"] for r in ws)
                out.append(f"  {ARM_LABEL[a]}: made the same wrong decision on {k}/{len(ws)} ({pct(k / len(ws))})")
        out.append("  Arm 3 saw the verdict; the other arms show how often people make that decision without it.")
    out += ["", "Small samples: read intervals, not just point estimates."]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", nargs="?", help="folder of per-participant JSON files")
    parser.add_argument("--raw-csv", default=None, help="CSV export of the Sheet's raw tab")
    parser.add_argument("--gold", default=str(ROOT / "local/baseline/final_dev_predictions.jsonl"))
    parser.add_argument("--claims", type=int, default=15, help="claims each participant should have judged")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--participants-csv", default=None)
    parser.add_argument("--summary-md", default=None)
    args = parser.parse_args()
    if bool(args.results_dir) == bool(args.raw_csv):
        parser.error("give either RESULTS_DIR or --raw-csv")
    gold = load_gold(args.gold)
    sources = []
    if args.raw_csv:
        with open(args.raw_csv, newline="", encoding="utf-8") as handle:
            for i, row in enumerate(csv.DictReader(handle), start=2):
                sources.append((f"{Path(args.raw_csv).name} row {i}", json.loads(row["json"])))
    else:
        for path in sorted(Path(args.results_dir).glob("*.json")):
            sources.append((path.name, json.loads(path.read_text(encoding="utf-8"))))
    rows, bad, seen_pid, seen_sub = [], 0, set(), set()
    for name, result in sources:
        if not str(result.get("study_version", "")).startswith("study-"):
            print(f"SKIP {name}: not a study-1.x submission ({result.get('study_version')})")
            continue
        problems = check(result, args.claims)
        sub = (result.get("participant_id"), result.get("finished_at"))
        if sub in seen_sub:
            problems.append("duplicate submission")
        elif result.get("participant_id") in seen_pid:
            problems.append("participant code used twice")
        seen_sub.add(sub)
        seen_pid.add(result.get("participant_id"))
        print(f"{'OK ' if not problems else 'BAD'} {name}" + ("" if not problems else ": " + "; ".join(problems)))
        if problems:
            bad += 1
        else:
            rows.extend(flatten(result, gold))
    if rows:
        if args.csv:
            with open(args.csv, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
        if args.participants_csv:
            with open(args.participants_csv, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=PARTICIPANT_FIELDS)
                writer.writeheader()
                writer.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()}
                                 for t in participant_table(rows))
        lines = summary_lines(rows)
        print("\n" + "\n".join(lines))
        if args.summary_md:
            Path(args.summary_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
