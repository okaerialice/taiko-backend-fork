#!/usr/bin/env python3
"""Fetch a PP-stratified osu!taiko user sample to extend the trained map pool.

Why country rankings? osu! API v2's global performance leaderboard caps at
10,000 entries (PP >= ~4,000), so it cannot find 1,000-2,000 PP players.
Country rankings (`rankings/taiko/performance?country=<CC>`) reach down to
~200 PP while still providing accurate current PP and global rank.

Users are bucketed by *actual PP* (not page number), sampled with a country
diversity cap, and their Top100 taiko scores are fetched with
`SKIP_ATTRIBUTE_CALCULATION = True` for fast ingest. Pair with
`tools/fill_mod_attributes.py --scope all` + `tools/apply_mod_attributes.py`
and then `tools/run_pipeline_scale.py`.

Example (from repo root):
    python tools/fetch_taiko_stratified.py --interval 0.25
"""
import argparse
import json
import os
import random
import sqlite3
import sys
import time

import scale_runtime

# (country code or None for global, list of 1-based ranking pages)
RANKING_PLAN = [
    (None, [1, 5, 10, 15, 20, 30, 40, 60, 80, 100, 120, 140, 160, 180, 195]),
    ("CN", [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80]),
    ("US", [1, 10, 20, 30, 40, 50, 60, 70, 80, 90]),
    ("JP", [1, 10, 20, 30, 40, 50, 60, 70, 80, 90]),
    ("KR", [1, 10, 20, 30, 40, 50, 60]),
    ("GB", [1, 10, 20, 30, 40, 50, 60]),
    ("DE", [1, 10, 20, 30, 40, 50, 60]),
    ("BR", [1, 10, 20, 30, 40, 50]),
    ("RU", [1, 10, 20, 30, 40, 50]),
    ("CA", [1, 10, 20, 30]),
    ("AU", [1, 10, 20, 30]),
    ("FR", [1, 10, 20, 30]),
]

# (band label, inclusive lower PP, exclusive upper PP, target new users)
PP_BANDS = [
    ("b5000_10000", 5000.0, 10000.0, 300),
    ("b2500_5000", 2500.0, 5000.0, 400),
    ("b1500_2500", 1500.0, 2500.0, 400),
    ("b900_1500", 900.0, 1500.0, 400),
    ("b500_900", 500.0, 900.0, 200),
]


def collect_candidates(api, interval):
    pool = {}
    requests_done = 0
    t0 = time.time()
    for country, pages in RANKING_PLAN:
        for page in pages:
            params = {"cursor[page]": page}
            if country is not None:
                params["country"] = country
            data = None
            for attempt in range(3):
                try:
                    data = api.request_auth_api("rankings/taiko/performance", "GET", params)
                    break
                except Exception as exc:
                    print(f"[ranking] {country or 'GLOBAL'} p{page} attempt {attempt+1} failed: {type(exc).__name__}: {exc}", flush=True)
                    time.sleep(2.0 + attempt * 2.0)
            requests_done += 1
            if not data or not data.get("ranking"):
                continue
            for row in data["ranking"]:
                uid = int(row["user"]["id"])
                if uid in pool:
                    continue
                pool[uid] = {
                    "uid": uid,
                    "username": row["user"]["username"],
                    "pp": float(row["pp"]),
                    "global_rank": row.get("global_rank"),
                    "country": (row["user"].get("country_code") or country or "?"),
                    "source": country or "GLOBAL",
                }
            if requests_done % 25 == 0:
                print(f"[ranking] {requests_done} requests, {len(pool)} unique candidates, {time.time()-t0:.1f}s", flush=True)
    print(f"[ranking] done: {requests_done} requests -> {len(pool)} unique candidates in {time.time()-t0:.1f}s", flush=True)
    return pool


def select_stratified(pool, existing_ids, exclude_ids, seed=42):
    rng = random.Random(seed)
    available = [c for c in pool.values() if c["uid"] not in existing_ids and c["uid"] not in exclude_ids]
    chosen = []
    seen = set()
    for label, lo, hi, quota in PP_BANDS:
        band = [c for c in available if lo <= c["pp"] < hi]
        rng.shuffle(band)
        cap = max(20, int(quota * 0.45))
        counts = {}
        picked = []
        # First pass: cap any single country/ranking source for diversity.
        for c in band:
            if len(picked) >= quota:
                break
            k = c["source"]
            if counts.get(k, 0) >= cap:
                continue
            counts[k] = counts.get(k, 1)
            picked.append(c)
        # Second pass: fill remaining quota if diversity cap was too strict.
        picked_ids = {c["uid"] for c in picked}
        for c in band:
            if len(picked) >= quota:
                break
            if c["uid"] not in picked_ids:
                picked.append(c)
                picked_ids.add(c["uid"])
        print(f"[select] {label:13s} PP [{lo:6.0f},{hi:6.0f}) candidates={len(band):4d} picked={len(picked):4d} sources={dict(sorted(counts.items()))}", flush=True)
        chosen.extend(picked)
        seen.update(c["uid"] for c in picked)
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Fetch PP-stratified taiko users + Top100 (skip attributes)")
    parser.add_argument("--interval", type=float, default=0.25, help="min seconds between osu! API requests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-uids", default="18484921", help="comma-separated UIDs to exclude (cold-start test accounts)")
    parser.add_argument("--dry-run", action="store_true", help="only collect/select plan, do not fetch Top100")
    parser.add_argument("--resume", action="store_true", help="reuse result/stratified_plan.json and skip users with scores")
    args = parser.parse_args()

    scale_runtime.setup_repo()
    scale_runtime.install_auth_and_pacing(args.interval)

    from data import api, repository
    import data_fetcher

    exclude_ids = {int(x) for x in args.exclude_uids.split(",") if x.strip()}
    plan_path = os.path.join("result", "stratified_plan.json")
    conn_ro = sqlite3.connect("file:result/data.db?mode=ro", uri=True)
    existing_ids = {r[0] for r in conn_ro.execute("SELECT id FROM User WHERE game_mode='taiko'")}
    scored_ids = {r[0] for r in conn_ro.execute("SELECT DISTINCT user_id FROM Score")}
    conn_ro.close()
    print(f"[init] existing users={len(existing_ids)} excluded={sorted(exclude_ids)}", flush=True)
    print("[init] before:", scale_runtime.db_stats(), flush=True)

    if args.resume and os.path.isfile(plan_path):
        with open(plan_path, encoding="utf-8") as fh:
            plan = json.load(fh)
        chosen = [c for c in plan["selected"] if c["uid"] not in scored_ids]
        print(f"[resume] plan had {len(plan['selected'])} users, {len(plan['selected'])-len(chosen)} already fetched, {len(chosen)} remaining", flush=True)
    else:
        pool = collect_candidates(api, args.interval)
        chosen = select_stratified(pool, existing_ids, exclude_ids, args.seed)
        print(f"[select] total new users={len(chosen)}", flush=True)
        with open(plan_path, "w", encoding="utf-8") as fh:
            json.dump({"seed": args.seed, "excluded": sorted(exclude_ids),
                       "bands": PP_BANDS, "selected": chosen}, fh, ensure_ascii=False, indent=1)
    if args.dry_run:
        print("[dry-run] plan saved, skipping Top100 fetch", flush=True)
        return 0

    data_fetcher.SKIP_ATTRIBUTE_CALCULATION = True
    conn = repository.get_connection(deploy=False, result_path="result")
    t0 = time.time()
    ok_count = 0
    for i, c in enumerate(chosen, 1):
        uid = c["uid"]
        try:
            user_row = {
                "id": uid,
                "name": c["username"],
                "game_mode": "taiko",
                "variant": 1,
                "pp": c["pp"],
                "rank": c["global_rank"],
                "country": c["country"],
                "dirty": False,
            }
            with conn:
                repository.insert_or_replace(conn, "User", [user_row])
            beatmap_db_data, score_db_data = data_fetcher.fetch_best_performance_for_user("taiko", uid, conn)
            if beatmap_db_data is None or score_db_data is None:
                print(f"[fetch] {i}/{len(chosen)} uid={uid} no scores (skipped)", flush=True)
                continue
            with conn:
                repository.insert_or_replace(conn, "Beatmap", beatmap_db_data)
                data_fetcher.insert_scores(conn, score_db_data)
            ok_count += 1
        except Exception as exc:
            print(f"[fetch] {i}/{len(chosen)} uid={uid} ERROR {type(exc).__name__}: {exc}", flush=True)
            continue
        if i % 50 == 0 or i == len(chosen):
            dt = time.time() - t0
            eta = dt / i * (len(chosen) - i)
            print(f"[fetch] {i}/{len(chosen)} ok={ok_count} elapsed={dt/60:.1f}min eta={eta/60:.1f}min", flush=True)

    # Upstream fetch_mode calls post_process_db_common at the end to fill
    # Score.game_mode and Score.cs from Beatmap; required by all training SQL.
    data_fetcher.post_process_db_common(conn=conn)
    repository.close_all_connections()
    print(f"[fetch] DONE ok={ok_count}/{len(chosen)} in {(time.time()-t0)/60:.1f}min", flush=True)
    print("[fetch] after:", scale_runtime.db_stats(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
