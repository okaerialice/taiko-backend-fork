#!/usr/bin/env python3
"""Write MOD_STAR / MOD_MAX_PP into Beatmap from tools/fill_mod_attributes.py output.

Usage (from the repository root):
    python tools/apply_mod_attributes.py
    python tools/apply_mod_attributes.py --db result/data.db --results result/mod_attributes.jsonl

The results JSONL contains one record per (beatmap id, mod_int):
    {"bid": 123, "mod": "0", "star": 4.2868, "pp": 285.85006}
Every beatmap of the selected ruleset gets the collected dictionaries written
back as JSON strings. Beatmaps without any recorded combination are reset to
'{}' unless --keep-missing is given.
"""
import argparse
import json
import os
import sqlite3
import sys
from collections import defaultdict


def main(argv=None):
    parser = argparse.ArgumentParser(description="Apply MOD_STAR / MOD_MAX_PP from JSONL to SQLite")
    parser.add_argument("--db", default="result/data.db")
    parser.add_argument("--results", default="result/mod_attributes.jsonl")
    parser.add_argument("--mode", default="taiko", choices=["taiko", "osu"])
    parser.add_argument("--keep-missing", action="store_true",
                        help="do not reset beatmaps without any recorded combination to '{}'")
    args = parser.parse_args(argv)

    if not os.path.exists(args.db):
        raise SystemExit(f"database not found: {args.db}")
    if not os.path.exists(args.results):
        raise SystemExit(f"results not found: {args.results}")

    by_bid = defaultdict(dict)
    with open(args.results, encoding="utf-8") as fd:
        for line in fd:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            by_bid[int(rec["bid"])][str(rec["mod"])] = rec

    conn = sqlite3.connect(args.db)
    try:
        beatmaps = [row[0] for row in conn.execute(
            "SELECT id FROM Beatmap WHERE game_mode = ?", (args.mode,))]
        complete = partial = missing = 0
        with conn:
            for bid in beatmaps:
                mods = by_bid.get(bid, {})
                if not mods:
                    missing += 1
                    if not args.keep_missing:
                        conn.execute("UPDATE Beatmap SET mod_star = '{}', mod_max_pp = '{}' WHERE id = ?", (bid,))
                    continue
                star = {m: mods[m]["star"] for m in mods}
                max_pp = {m: mods[m]["pp"] for m in mods}
                conn.execute("UPDATE Beatmap SET mod_star = ?, mod_max_pp = ? WHERE id = ?", (
                    json.dumps(star, separators=(",", ":")),
                    json.dumps(max_pp, separators=(",", ":")),
                    bid,
                ))
                if len(mods) == 8:
                    complete += 1
                else:
                    partial += 1
        print(f"[apply] mode={args.mode} beatmaps={len(beatmaps)} complete(8)={complete} "
              f"partial={partial} missing={missing}")
        sample = conn.execute(
            "SELECT id, mod_star, mod_max_pp FROM Beatmap WHERE game_mode = ? AND mod_star != '{}' LIMIT 1",
            (args.mode,)).fetchone()
        if sample:
            print(f"[apply] sample {sample[0]}: star={sample[1][:100]} max_pp={sample[2][:100]}")
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
