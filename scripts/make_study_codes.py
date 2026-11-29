"""Make the study-code list for the between-subjects user study (randomization record).

    python3 scripts/make_study_codes.py --n 51 --out configs/user_study_codes_v1.csv
    python3 scripts/make_study_codes.py --add-search-arm --used P113,P114,P115,P116,P117,P118 \
        --extra 2 --out configs/user_study_codes_v2.csv

Codes look like P101-2: participant P101 in arm 2 (1 claim only, 2 claim + sources, 3 claim + sources +
model verdict). Arms are assigned in blocks of three with a seeded random order inside each block, so any
three consecutive codes cover all arms once. Hand codes out in order and never reuse one; a recruiter who
takes a run of consecutive codes (a multiple of three) keeps the arms balanced.

--add-search-arm (study-1.1) adds arm 4, claim only with free web search, after six v1 codes were used. Every
v1 block of three with no used code gets one new P2xx-4 code at a seeded random position, so blocks of four cover
all four arms and arm 4 is recruited alongside the others rather than at the end. --extra adds arm-4 codes after
the blocks, to bring arm 4 level with arms that already had participants. Output keeps the v1 codes unchanged and
lists them in hand-out order; skip codes marked used.
"""
import argparse
import csv
import random
from collections import defaultdict

ARMS = {1: "claim_only", 2: "evidence", 3: "evidence_verdict"}
SEARCH_ARM = (4, "claim_search")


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


def add_search_arm(v1_rows, used, extra=0, seed=7184, start=201):
    """v1 codes in hand-out order with one arm-4 code inserted into each unused block of three."""
    rng = random.Random(seed)
    arm, condition = SEARCH_ARM
    out, next_id, block_no = [], start, 0
    blocks = defaultdict(list)
    for r in v1_rows:
        blocks[r["block"]].append(r)
    for b in sorted(blocks):
        rows = [dict(r) for r in blocks[b]]
        if any(r["participant_id"] in used for r in rows):
            continue
        block_no += 1
        pid = f"P{next_id}"
        next_id += 1
        rows.insert(rng.randrange(len(rows) + 1), {"code": f"{pid}-{arm}", "participant_id": pid, "arm": arm,
                                                    "condition": condition, "block": b})
        for r in rows:
            r["block"] = f"v2-{block_no}"
        out.extend(rows)
    for _ in range(extra):
        pid = f"P{next_id}"
        next_id += 1
        out.append({"code": f"{pid}-{arm}", "participant_id": pid, "arm": arm, "condition": condition, "block": "extra"})
    for i, r in enumerate(out, start=1):
        r["order"] = i
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=51)
    parser.add_argument("--seed", type=int, default=718)
    parser.add_argument("--out", required=True)
    parser.add_argument("--add-search-arm", action="store_true", help="make the study-1.1 list with arm 4")
    parser.add_argument("--used", default="", help="comma-separated v1 participant ids already used")
    parser.add_argument("--extra", type=int, default=0, help="arm-4 codes added after the blocks")
    args = parser.parse_args()
    rows = make_codes(args.n, args.seed)
    fields = ["code", "participant_id", "arm", "condition", "block"]
    if args.add_search_arm:
        rows = add_search_arm(rows, {u.strip() for u in args.used.split(",") if u.strip()}, args.extra)
        fields = ["order"] + fields
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {a: sum(r["arm"] == a for r in rows) for a in sorted({r["arm"] for r in rows})}
    print(f"wrote {len(rows)} codes to {args.out}; per arm {counts}")


if __name__ == "__main__":
    main()
