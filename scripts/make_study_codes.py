"""Make the study-code list for the between-subjects user study (randomization record).

    python3 scripts/make_study_codes.py --n 51 --out configs/user_study_codes_v1.csv

Codes look like P101-2: participant P101 in arm 2 (1 claim only, 2 claim + sources, 3 claim + sources +
model verdict). Arms are assigned in blocks of three with a seeded random order inside each block, so any
three consecutive codes cover all arms once. Hand codes out in order and never reuse one; a recruiter who
takes a run of consecutive codes (a multiple of three) keeps the arms balanced.
"""
import argparse
import csv
import random

ARMS = {1: "claim_only", 2: "evidence", 3: "evidence_verdict"}


def make_codes(n, seed=718, start=101):
    rng = random.Random(seed)
    rows = []
    while len(rows) < n:
        block = list(ARMS)
        rng.shuffle(block)
        for arm in block:
            if len(rows) == n:
                break
            pid = f"P{start + len(rows)}"
            rows.append({"code": f"{pid}-{arm}", "participant_id": pid, "arm": arm, "condition": ARMS[arm],
                         "block": len(rows) // 3 + 1})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=51)
    parser.add_argument("--seed", type=int, default=718)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = make_codes(args.n, args.seed)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["code", "participant_id", "arm", "condition", "block"])
        writer.writeheader()
        writer.writerows(rows)
    counts = {a: sum(r["arm"] == a for r in rows) for a in ARMS}
    print(f"wrote {len(rows)} codes to {args.out}; per arm {counts}")


if __name__ == "__main__":
    main()
