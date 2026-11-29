"""Checks for scripts/analyze_study_v1.py and scripts/make_study_codes.py with made-up participants."""
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(module)
    return module


v1 = load("analyze_study_v1")
codes = load("make_study_codes")
CLAIMS = [c["claim_id"] for c in json.loads((ROOT / "configs" / "user_study_claims_v1.json").read_text())["claims"]]
GOLD = {cid: {"gold": "Supported" if i % 3 == 0 else "Refuted", "model": "Refuted" if i % 3 == 0 else "Supported"}
        for i, cid in enumerate(CLAIMS)}   # 5 Supported, 10 Refuted; the model gets every decision wrong
SURVEY = {1: {"enough_info": 3, "want_tool": 4}, 2: {"helpful": 4, "would_use": 3}, 3: {"helpful": 4, "overrelied": 2, "would_use": 3},
          4: {"enough_info": 4, "want_tool": 3}}


def person(pid, arm, answer="Refuted", share="no", finished="f"):
    trials = [{"number": i + 1, "claim_id": cid, "condition": v1.ARMS[arm],
               "model_verdict_shown": GOLD[cid]["model"] if arm == 3 else None, "answer": answer, "confidence": 3,
               "share": share, "time_ms": 4000 + i, "sources_opened": [{"source": 1, "t_ms": 5}] if arm in (2, 3) else [],
               **({"lookup": "factcheck" if i % 2 else "none"} if arm == 4 else {})}
              for i, cid in enumerate(CLAIMS)]
    return {"study_version": "study-1.0", "participant_id": pid, "arm": arm, "condition": v1.ARMS[arm], "assignment": "code",
            "finished_at": finished, "background": {"factcheck_freq": "often"}, "post": {**SURVEY[arm], "comments": ""},
            "trials": trials}


class StudyV1Test(unittest.TestCase):
    def test_valid_people_pass(self):
        for arm in (1, 2, 3, 4):
            self.assertEqual(v1.check(person("P1", arm), 15), [], arm)

    def test_detects_problems(self):
        p = person("P1", 1)
        p["trials"][0]["model_verdict_shown"] = "Refuted"          # verdict leaked into the claim-only arm
        self.assertTrue(any("verdict shown" in x for x in v1.check(p, 15)))
        p = person("P1", 3)
        p["trials"][2]["share"] = None
        self.assertTrue(any("share" in x for x in v1.check(p, 15)))
        p = person("P1", 2)
        p["condition"] = "claim_only"
        self.assertTrue(any("does not match" in x for x in v1.check(p, 15)))
        p = person("P1", 4)
        del p["trials"][3]["lookup"]
        self.assertTrue(any("lookup" in x for x in v1.check(p, 15)))
        p = person("P1", 1)
        p["trials"][0]["lookup"] = "none"                          # lookup recorded outside the search arm
        self.assertTrue(any("lookup" in x for x in v1.check(p, 15)))
        p = person("P1", 2)
        p["trials"].pop()
        self.assertTrue(any("15" in x for x in v1.check(p, 15)))

    def test_balanced_accuracy_and_errors(self):
        accept_all = v1.participant_table(v1.flatten(person("P1", 1, "Supported", "yes"), GOLD))[0]
        self.assertAlmostEqual(accept_all["balanced_accuracy"], 0.5)
        self.assertEqual((accept_all["false_reassurance"], accept_all["fr_denominator"]), (10, 10))
        self.assertEqual((accept_all["false_alarm"], accept_all["fa_denominator"]), (0, 5))
        self.assertEqual(accept_all["share_yes_non_supported"], 10)
        perfect = person("P2", 3)
        for t in perfect["trials"]:
            t["answer"] = GOLD[t["claim_id"]]["gold"]
        self.assertEqual(v1.participant_table(v1.flatten(perfect, GOLD))[0]["balanced_accuracy"], 1.0)

    def test_welch(self):
        d, lo, hi = v1.welch([0.6, 0.7, 0.8], [0.4, 0.5, 0.6])
        self.assertAlmostEqual(d, 0.2)
        self.assertTrue(lo < 0.2 < hi)
        self.assertTrue(v1.welch([0.5], [0.4])[0] != v1.welch([0.5], [0.4])[0])   # NaN with one value

    def test_codes_balanced_in_blocks(self):
        rows = codes.make_codes(51)
        self.assertEqual(len({r["code"] for r in rows}), 51)
        for b in range(17):
            self.assertEqual(sorted(r["arm"] for r in rows[3 * b:3 * b + 3]), [1, 2, 3])
        self.assertEqual(rows, codes.make_codes(51))   # reproducible

    def test_search_arm_codes(self):
        v1_rows = codes.make_codes(51)
        used = {"P113", "P114", "P115", "P116", "P117", "P118"}
        rows = codes.add_search_arm(v1_rows, used, extra=2)
        self.assertEqual(rows, codes.add_search_arm(v1_rows, used, extra=2))     # reproducible
        self.assertFalse(used & {r["participant_id"] for r in rows})
        old = {r["code"] for r in v1_rows}
        self.assertTrue({r["code"] for r in rows if r["arm"] != 4} <= old)        # v1 codes unchanged
        blocks = [rows[4 * b:4 * b + 4] for b in range(15)]
        for block in blocks:
            self.assertEqual(sorted(r["arm"] for r in block), [1, 2, 3, 4])
        self.assertEqual([r["arm"] for r in rows[60:]], [4, 4])
        main = rows[:52] + rows[60:]                                            # 13 blocks + 2 extra, plus 6 used
        self.assertEqual({a: sum(r["arm"] == a for r in main) for a in (1, 2, 3, 4)}, {1: 13, 2: 13, 3: 13, 4: 15})

    def test_search_arm_summary(self):
        rows = v1.flatten(person("P201", 4), GOLD) + v1.flatten(person("P101", 1), GOLD)
        text = "\n".join(v1.summary_lines(rows))
        self.assertIn("Claim + own search", text)
        self.assertIn("found a fact-check: 7/15", text)

    def test_end_to_end_raw_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            people = [person("P101", 1), person("P102", 2, "Supported", "yes"), person("P103", 3, "Supported", "not_sure"),
                      person("P104", 1, finished="g"), person("P104", 2, finished="h"),          # code reused
                      {"study_version": "pilot-0.1", "participant_id": "P01", "group": 1, "trials": []}]  # pilot row skipped
            with open(tmp / "raw.csv", "w", newline="", encoding="utf-8") as handle:
                w = csv.writer(handle)
                w.writerow(["server_time", "participant_id", "finished_at", "json"])
                for p in people:
                    w.writerow(["now", p["participant_id"], p.get("finished_at", ""), json.dumps(p)])
            with open(tmp / "gold.csv", "w", newline="", encoding="utf-8") as handle:
                w = csv.writer(handle)
                w.writerow(["claim_id", "gold", "model"])
                for cid, g in GOLD.items():
                    w.writerow([cid, g["gold"], g["model"]])
            out = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_study_v1.py"), "--raw-csv", str(tmp / "raw.csv"),
                                  "--gold", str(tmp / "gold.csv"), "--csv", str(tmp / "j.csv"),
                                  "--participants-csv", str(tmp / "p.csv"), "--summary-md", str(tmp / "s.md")],
                                 capture_output=True, text=True)
            self.assertEqual(out.returncode, 1, out.stdout + out.stderr)       # the reused code is flagged
            self.assertIn("participant code used twice", out.stdout)
            self.assertIn("SKIP", out.stdout)
            self.assertEqual(len((tmp / "j.csv").read_text().strip().splitlines()), 1 + 4 * 15)
            summary = (tmp / "s.md").read_text()
            self.assertIn("Claim + sources + verdict minus Claim only", summary)
            self.assertIn("Over-reliance", summary)


if __name__ == "__main__":
    unittest.main()
