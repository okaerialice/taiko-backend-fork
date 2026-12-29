#!/usr/bin/env python3
"""Run pipeline.py end-to-end on an already-fetched & backfilled taiko database.

`pipeline.py` hardcodes `data_fetcher.fetch_taiko()` with production defaults
(all ranked maps, 20 country rankings, serial osu-tools backfill). This wrapper
executes `pipeline.py` unmodified via runpy (so backup, ALS training, kNN pass
model, FTS4 index, VACUUM and deploy all run identically) while replacing only
the fetch step:

- Default (`--skip-fetch`): fetch step is a no-op because data was already
  fetched with `tools/fetch_taiko_scale.py` and backfilled concurrently.
- `--fetch`: run a bounded `fetch_mode(..., skip_attributes=True)` first.

Before running pipeline it verifies that every (beatmap, mod) pair in taiko
non-EZ/FL/HT scores has an entry in Beatmap.MOD_MAX_PP, and repairs missing
combinations via `data_fetcher.ensure_beatmap_attributes` so ALS never hits a
KeyError on max_pp.

It also exits non-zero if pipeline.py swallowed an exception (upstream
pipeline.py catches Exception and only prints traceback).
"""
import argparse
import json
import os
import runpy
import sqlite3
import sys
import time

import scale_runtime


def verify_and_repair_coverage(max_repairs=None):
    import data_fetcher

    conn = sqlite3.connect("result/data.db")
    try:
        # Normalize NULL JSON columns so provider json.loads() never sees None
        with conn:
            conn.execute("UPDATE Beatmap SET mod_max_pp='{}' WHERE mod_max_pp IS NULL")
            conn.execute("UPDATE Beatmap SET mod_star='{}' WHERE mod_star IS NULL")

        rows = conn.execute(
            "SELECT id, mod_star, mod_max_pp FROM Beatmap WHERE game_mode='taiko'"
        ).fetchall()
        max_pp_map = {}
        star_map = {}
        for bid, m_star, m_pp in rows:
            try:
                max_pp_map[bid] = set(json.loads(m_pp).keys()) if m_pp else set()
            except Exception:
                max_pp_map[bid] = set()
            try:
                star_map[bid] = json.loads(m_star) if m_star else {}
            except Exception:
                star_map[bid] = {}

        required = set()
        for bid, is_dt, is_hr, is_hd in conn.execute(
            "SELECT beatmap_id, is_dt, is_hr, is_hd FROM Score "
            "WHERE game_mode='taiko' AND NOT is_ez AND NOT is_fl AND NOT is_ht "
            "GROUP BY beatmap_id, is_dt, is_hr, is_hd"
        ):
            mod_int = int(bool(is_dt)) * 64 + int(bool(is_hr)) * 16 + int(bool(is_hd)) * 8
            required.add((int(bid), str(mod_int)))

        def missing_pairs():
            return [(b, m) for (b, m) in sorted(required) if m not in max_pp_map.get(b, set())]

        miss = missing_pairs()
        miss_bids = sorted({b for b, _ in miss})
        print(f"[coverage] required (bid,mod)={len(required)} missing={len(miss)} missing_beatmaps={len(miss_bids)}", flush=True)

        if max_repairs is not None:
            miss_bids = miss_bids[:max_repairs]

        repaired = 0
        for i, bid in enumerate(miss_bids, 1):
            cur_pp_raw = conn.execute("SELECT mod_max_pp FROM Beatmap WHERE id=?", (bid,)).fetchone()[0]
            cur_star_raw = conn.execute("SELECT mod_star FROM Beatmap WHERE id=?", (bid,)).fetchone()[0]
            cur_pp = json.loads(cur_pp_raw) if cur_pp_raw else {}
            cur_star = json.loads(cur_star_raw) if cur_star_raw else {}
            try:
                new_star, new_pp = data_fetcher.ensure_beatmap_attributes(bid, cur_star, cur_pp, "taiko")
            except Exception as exc:
                print(f"[coverage] repair failed for {bid}: {type(exc).__name__}: {exc}", flush=True)
                continue
            with conn:
                conn.execute(
                    "UPDATE Beatmap SET mod_star=?, mod_max_pp=? WHERE id=?",
                    (json.dumps(new_star, separators=(",", ":")),
                     json.dumps(new_pp, separators=(",", ":")), bid),
                )
            max_pp_map[bid] = set(new_pp.keys())
            repaired += 1
            if i % 25 == 0 or i == len(miss_bids):
                print(f"[coverage] repaired {i}/{len(miss_bids)} beatmaps", flush=True)

        miss_after = missing_pairs()
        print(f"[coverage] after repair: repaired={repaired} remaining_missing={len(miss_after)}", flush=True)
        if miss_after:
            print(f"[coverage] sample remaining: {miss_after[:20]}", flush=True)
            return False
        return True
    finally:
        conn.close()


def verify_deploy_artifacts():
    import sqlite3
    if not os.path.exists("result/data_deploy.db"):
        return False, "data_deploy.db missing"
    conn = sqlite3.connect(f"file:{os.path.abspath('result/data_deploy.db')}?mode=ro", uri=True)
    try:
        u_emb = conn.execute("SELECT COUNT(*) FROM UserEmbedding").fetchone()[0]
        b_emb = conn.execute("SELECT COUNT(*) FROM BeatmapEmbedding").fetchone()[0]
        mods = conn.execute("SELECT mod, mod_embedding_alpha FROM ModEmbedding ORDER BY mod").fetchall()
    except Exception as exc:
        return False, f"deploy db query failed: {exc}"
    finally:
        conn.close()
    info = f"UserEmbedding={u_emb} BeatmapEmbedding={b_emb} mod_alphas={mods}"
    return (u_emb > 0 and b_emb > 0), info


def main():
    parser = argparse.ArgumentParser(description="Run taiko pipeline.py with bounded/no-op fetch and coverage check")
    parser.add_argument("--config", default="config/taiko.json")
    parser.add_argument("--fetch", action="store_true", help="run bounded fetch_mode inside pipeline instead of no-op")
    parser.add_argument("--max-page", type=int, default=21)
    parser.add_argument("--max-best-users", type=int, default=1000)
    parser.add_argument("--max-maps", type=int, default=10)
    parser.add_argument("--interval", type=float, default=0.35)
    parser.add_argument("--skip-coverage-check", action="store_true")
    args = parser.parse_args()

    scale_runtime.setup_repo()
    scale_runtime.install_auth_and_pacing(args.interval)

    import data_fetcher

    if not args.skip_coverage_check:
        if not verify_and_repair_coverage():
            print("COVERAGE CHECK FAILED - aborting before training", flush=True)
            return 1

    if args.fetch:
        def bounded_fetch():
            data_fetcher.fetch_mode(
                "taiko", 1, countries=[None], max_page=args.max_page,
                max_best_users=args.max_best_users, max_maps=args.max_maps,
                skip_attributes=True,
            )
        data_fetcher.fetch_taiko = bounded_fetch
    else:
        print("[pipeline] skip-fetch enabled: data_fetcher.fetch_taiko -> no-op", flush=True)
        data_fetcher.fetch_taiko = lambda: None

    deploy_before = os.path.getmtime("result/data_deploy.db") if os.path.exists("result/data_deploy.db") else 0.0
    sys.argv = ["pipeline.py", args.config]
    t0 = time.time()
    runpy.run_path("pipeline.py", run_name="__main__")
    dt = time.time() - t0

    ok, info = verify_deploy_artifacts()
    deploy_after = os.path.getmtime("result/data_deploy.db") if os.path.exists("result/data_deploy.db") else 0.0
    print(f"PIPELINE_WRAPPER_DONE elapsed={dt:.1f}s deploy_updated={deploy_after > deploy_before} ok={ok} | {info}", flush=True)
    return 0 if (ok and deploy_after > deploy_before) else 1


if __name__ == "__main__":
    raise SystemExit(main())
