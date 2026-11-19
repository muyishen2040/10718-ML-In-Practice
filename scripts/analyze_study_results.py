"""Check and flatten user-study result files (the JSON each participant downloads).

    python3 scripts/analyze_study_results.py RESULTS_DIR [--csv OUT.csv]
    python3 scripts/analyze_study_results.py --raw-csv raw_sheet.csv [--csv OUT.csv]

The second form reads the "raw" tab of the Google Sheet receiver, downloaded as CSV (File >
Download > CSV); its "json" column holds one participant's full result.

For every file it validates the structure (12 trials, 6 assisted and 6 unassisted, groups
match the counterbalancing in docs/USER_STUDY_DESIGN.md, answers and confidence present),
then writes one row per judgement with the gold label joined on, and prints the metrics defined in
Part 1 of the report: per participant and condition, balanced accuracy of the trust decision
(Supported = accept; Refuted, Not Enough Evidence and Conflicting Evidence = withhold trust),
false reassurance (denominator: non-Supported claims) and false alarm (denominator: Supported
claims); then the assisted-minus-control difference with a t-based 95% interval, every participant
weighted equally. With a handful of pilot participants this only shows the pipeline works; it is
not a result.

Gold labels: --gold takes either the saved dev predictions (jsonl with true_label and
predicted_label; default local/baseline/final_dev_predictions.jsonl) or a small CSV with columns
claim_id, gold, model (for example the study package's claims_12.csv).

Optional outputs: --csv (one row per judgement), --participants-csv (one row per participant and
condition), --summary-md (the printed summary as Markdown).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANSWERS = {"Supported", "Refuted", "Not Enough Evidence", "Conflicting Evidence"}
SETS = {1: "A", 2: "A", 3: "B", 4: "B"}      # set shown with the tool, by group
TOOL_FIRST = {1: True, 2: False, 3: True, 4: False}
FIELDS = ["participant_id", "group", "number", "block", "claim_id", "set", "condition", "gold", "model_verdict_shown",
          "model_verdict", "answer", "confidence", "time_ms", "sources_opened", "decision_correct", "four_way_correct",
          "accepted", "followed_model", "model_wrong_decision"]


def load_gold(path):
    gold = {}
    if str(path).endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                gold[row["claim_id"]] = {"gold": row["gold"], "model": row["model"]}
        return gold
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                gold[row["claim_id"]] = {"gold": row["true_label"], "model": row["predicted_label"]}
    return gold


def check(result):
    """Return a list of problems with one participant's file (empty = fine)."""
    problems = []
    trials = result.get("trials") or []
    group = result.get("group")
    if group not in SETS:
        return [f"unknown group {group!r}"]
    if len(trials) != 12:
        problems.append(f"{len(trials)} trials, expected 12")
    assisted = [t for t in trials if t.get("condition") == "assisted"]
    if len(assisted) != 6:
        problems.append(f"{len(assisted)} assisted trials, expected 6")
    for t in trials:
        if t.get("answer") not in ANSWERS or not isinstance(t.get("confidence"), int) or not 1 <= t["confidence"] <= 5:
            problems.append(f"trial {t.get('number')}: missing or invalid answer/confidence")
        if not isinstance(t.get("time_ms"), (int, float)) or t["time_ms"] <= 0:
            problems.append(f"trial {t.get('number')}: missing time")
        want = "assisted" if (t.get("set") == SETS[group]) else "unassisted"
        if t.get("condition") != want:
            problems.append(f"trial {t.get('number')}: condition {t.get('condition')} but group {group} implies {want}")
    first = [t for t in trials if t.get("block") == 1]
    if first and (first[0].get("condition") == "assisted") != TOOL_FIRST[group]:
        problems.append("block order does not match the group")
    if len({t.get("claim_id") for t in trials}) != len(trials):
        problems.append("a claim appears twice")
    if not (result.get("post") or {}).get("helpful"):
        problems.append("survey missing")
    return problems


def flatten(result, gold):
    rows = []
    for t in result["trials"]:
        g = gold.get(t["claim_id"], {})
        gold_label, model = g.get("gold"), g.get("model")
        accepted = t["answer"] == "Supported"
        row = {"participant_id": result["participant_id"], "group": result["group"], "number": t["number"], "block": t["block"],
               "claim_id": t["claim_id"], "set": t["set"], "condition": t["condition"], "gold": gold_label,
               "model_verdict_shown": t.get("model_verdict_shown"), "model_verdict": model, "answer": t["answer"],
               "confidence": t["confidence"], "time_ms": t["time_ms"], "sources_opened": len(t.get("sources_opened") or []),
               "accepted": int(accepted)}
        if gold_label:
            row["decision_correct"] = int(accepted == (gold_label == "Supported"))
            row["four_way_correct"] = int(t["answer"] == gold_label)
            row["model_wrong_decision"] = int((model == "Supported") != (gold_label == "Supported"))
            if t["condition"] == "assisted":
                row["followed_model"] = int(t["answer"] == t.get("model_verdict_shown"))
        rows.append(row)
    return rows


def mean(values):
    values = [v for v in values if v == v]  # drop NaN
    return sum(values) / len(values) if values else float("nan")


def median(values):
    values = sorted(values)
    n = len(values)
    return float("nan") if not n else (values[n // 2] if n % 2 else (values[n // 2 - 1] + values[n // 2]) / 2)


# Two-sided 95% t critical values by degrees of freedom (no SciPy needed).
T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
          11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
          20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
          29: 2.045, 30: 2.042}


def mean_sd_ci(values):
    """mean, sample SD, and a t-based 95% interval; NaN where it cannot be computed."""
    values = [v for v in values if v == v]
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0
    m = sum(values) / n
    if n < 2:
        return m, float("nan"), float("nan"), float("nan"), n
    sd = (sum((v - m) ** 2 for v in values) / (n - 1)) ** 0.5
    half = T_CRIT.get(n - 1, 1.96) * sd / n ** 0.5
    return m, sd, m - half, m + half, n


def arm_metrics(rows):
    """Report Part 1 metrics for one participant's judgements in one condition.

    Trust decision: accept = answered Supported. Balanced accuracy = mean of the share of Supported
    claims accepted and the share of other claims not accepted. False reassurance = non-Supported
    claims accepted; false alarm = Supported claims not accepted."""
    sup = [r for r in rows if r["gold"] == "Supported"]
    other = [r for r in rows if r["gold"] != "Supported"]
    sens = mean([r["accepted"] for r in sup]) if sup else float("nan")
    spec = mean([1 - r["accepted"] for r in other]) if other else float("nan")
    ba = (sens + spec) / 2 if sup and other else float("nan")
    wrong_model = [r for r in rows if r.get("model_wrong_decision") == 1 and r["condition"] == "assisted"]
    model_accepts = lambda r: r["model_verdict"] == "Supported"
    return {"n": len(rows), "n_supported": len(sup), "n_other": len(other), "balanced_accuracy": ba,
            "decision_accuracy": mean([r["decision_correct"] for r in rows]),
            "four_way_accuracy": mean([r["four_way_correct"] for r in rows]),
            "false_reassurance": sum(r["accepted"] for r in other), "fr_denominator": len(other),
            "false_alarm": sum(1 - r["accepted"] for r in sup), "fa_denominator": len(sup),
            "mean_confidence": mean([r["confidence"] for r in rows]),
            "median_time_s": median([r["time_ms"] for r in rows]) / 1000,
            "model_wrong_decision_trials": len(wrong_model),
            "followed_wrong_model_decision": sum(1 for r in wrong_model if (r["accepted"] == 1) == model_accepts(r))}


PARTICIPANT_FIELDS = ["participant_id", "group", "condition", "n", "n_supported", "n_other", "balanced_accuracy",
                      "decision_accuracy", "four_way_accuracy", "false_reassurance", "fr_denominator", "false_alarm",
                      "fa_denominator", "mean_confidence", "median_time_s", "model_wrong_decision_trials",
                      "followed_wrong_model_decision"]


def participant_table(rows):
    """One row per participant and condition."""
    by = defaultdict(list)
    for r in rows:
        if r.get("gold"):
            by[(r["participant_id"], r["group"], r["condition"])].append(r)
    return [{"participant_id": pid, "group": group, "condition": cond, **arm_metrics(rs)}
            for (pid, group, cond), rs in sorted(by.items())]


def pct(x):
    return "n/a" if x != x else f"{100 * x:.0f}%"


def pp(x):
    return "n/a" if x != x else f"{100 * x:+.0f} pp"


def summary_lines(rows):
    table = participant_table(rows)
    people = sorted({t["participant_id"] for t in table})
    out = [f"{len(people)} participants, {len(rows)} judgements ({', '.join(f'{p}' for p in people)})", ""]
    by = {(t["participant_id"], t["condition"]): t for t in table}
    arms = {"unassisted": "Control (claim only)", "assisted": "Assistant (verdict + three passages)"}
    out.append("Per arm, participants weighted equally (mean over participants):")
    for cond, label in arms.items():
        ts = [t for t in table if t["condition"] == cond]
        fr = sum(t["false_reassurance"] for t in ts)
        frd = sum(t["fr_denominator"] for t in ts)
        fa = sum(t["false_alarm"] for t in ts)
        fad = sum(t["fa_denominator"] for t in ts)
        out.append(f"  {label}: balanced accuracy {pct(mean([t['balanced_accuracy'] for t in ts]))}, "
                   f"decision accuracy {pct(mean([t['decision_accuracy'] for t in ts]))}, "
                   f"four-way accuracy {pct(mean([t['four_way_accuracy'] for t in ts]))}, "
                   f"confidence {mean([t['mean_confidence'] for t in ts]):.1f}/5, "
                   f"median time {median([t['median_time_s'] for t in ts]):.0f}s")
        out.append(f"      false reassurance {fr}/{frd} ({pct(fr / frd if frd else float('nan'))} of non-Supported judgements), "
                   f"false alarm {fa}/{fad} ({pct(fa / fad if fad else float('nan'))} of Supported judgements)")
    out += ["", "Assistant minus control, one difference per participant (95% t interval; only n participants):"]
    for key, label in [("balanced_accuracy", "balanced accuracy (primary)"), ("decision_accuracy", "decision accuracy"),
                       ("four_way_accuracy", "four-way accuracy"), ("mean_confidence", "confidence (points)")]:
        diffs = [by[(p, "assisted")][key] - by[(p, "unassisted")][key] for p in people
                 if (p, "assisted") in by and (p, "unassisted") in by]
        m, sd, lo, hi, n = mean_sd_ci(diffs)
        fmt = (lambda v: f"{v:+.1f}") if key == "mean_confidence" else pp
        out.append(f"  {label}: {fmt(m)} (SD {sd if sd != sd else round(sd, 2)}, 95% CI {fmt(lo)} to {fmt(hi)}, n={n})")
    ass = [t for t in table if t["condition"] == "assisted"]
    wrong, followed = sum(t["model_wrong_decision_trials"] for t in ass), sum(t["followed_wrong_model_decision"] for t in ass)
    out += ["", f"Over-reliance: the assistant's accept/withhold decision was wrong on {wrong} assisted judgements; "
                f"the participant made the same wrong decision on {followed}."]
    ratio = []
    for p in people:
        if (p, "assisted") in by and (p, "unassisted") in by and by[(p, "unassisted")]["median_time_s"]:
            ratio.append(by[(p, "assisted")]["median_time_s"] / by[(p, "unassisted")]["median_time_s"])
    if ratio:
        out.append(f"Time: median per-claim time was {mean(ratio):.1f} times longer with the assistant (mean over participants).")
    out += ["", "With few participants and one or two Supported claims per arm, balanced accuracy is very noisy; treat these as a pipeline check."]
    return out


def summarize(rows):
    print("\n" + "\n".join(summary_lines(rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", nargs="?", help="folder of per-participant JSON files")
    parser.add_argument("--raw-csv", default=None, help="CSV export of the Sheet's raw tab")
    parser.add_argument("--gold", default=str(ROOT / "local/baseline/final_dev_predictions.jsonl"))
    parser.add_argument("--csv", default=None, help="write one row per judgement")
    parser.add_argument("--participants-csv", default=None, help="write one row per participant and condition")
    parser.add_argument("--summary-md", default=None, help="write the summary as Markdown")
    args = parser.parse_args()
    gold = load_gold(args.gold)
    if bool(args.results_dir) == bool(args.raw_csv):
        parser.error("give either RESULTS_DIR or --raw-csv")
    sources = []
    if args.raw_csv:
        with open(args.raw_csv, newline="", encoding="utf-8") as handle:
            for i, row in enumerate(csv.DictReader(handle), start=2):
                sources.append((f"{Path(args.raw_csv).name} row {i}", json.loads(row["json"])))
    else:
        for path in sorted(Path(args.results_dir).glob("*.json")):
            sources.append((path.name, json.loads(path.read_text(encoding="utf-8"))))
    rows, bad, seen = [], 0, set()
    for name, result in sources:
        problems = check(result)
        key = (result.get("participant_id"), result.get("finished_at"))
        if key in seen:
            problems.append("duplicate submission")
        seen.add(key)
        print(f"{'OK ' if not problems else 'BAD'} {name}" + ("" if not problems else ": " + "; ".join(problems)))
        if problems:
            bad += 1
        else:
            rows.extend(flatten(result, gold))
    if args.csv and rows:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({k: r.get(k, "") for k in FIELDS} for r in rows)
        print(f"\nwrote {args.csv}")
    if rows:
        summarize(rows)
        if args.participants_csv:
            with open(args.participants_csv, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=PARTICIPANT_FIELDS)
                writer.writeheader()
                writer.writerows({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()} for t in participant_table(rows))
            print(f"wrote {args.participants_csv}")
        if args.summary_md:
            Path(args.summary_md).write_text("\n".join(summary_lines(rows)) + "\n", encoding="utf-8")
            print(f"wrote {args.summary_md}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
