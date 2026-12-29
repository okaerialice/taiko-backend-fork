#!/usr/bin/env python3
"""Fetch a bounded taiko user sample (rankings + Top100) without slow attribute calc.

Replaces the old workspace-root run_sample_fetch_150.py with configurable,
repo-relative parameters. Runs `data_fetcher.fetch_mode(..., skip_attributes=True)`
by default so fetching is pure osu! API calls (fast); pair it with
`tools/fill_mod_attributes.py` + `tools/apply_mod_attributes.py` afterwards for
concurrent Mod attribute backfill.

Example (from repo root):
    python tools/fetch_taiko_scale.py --target-users 1000 --max-maps 10 --interval 0.35
"""
import argparse
import math
import time

import scale_runtime


def main():
    parser = argparse.ArgumentParser(description="Fetch bounded osu!taiko sample (skip serial attribute backfill)")
    parser.add_argument("--target-users", type=int, default=1000, help="approximate number of ranking users (50 per page)")
    parser.add_argument("--max-page", type=int, default=0, help="ranking page bound (exclusive; pages 1..max_page-1). 0=auto")
    parser.add_argument("--max-best-users", type=int, default=0, help="max dirty users whose Top100 to fetch. 0=target-users")
    parser.add_argument("--max-maps", type=int, default=10, help="ranked beatmapset pages to include in Beatmap pool")
    parser.add_argument("--interval", type=float, default=0.35, help="min seconds between osu! API requests")
    parser.add_argument("--countries", default=None, help="comma-separated country codes, or None for global leaderboard")
    parser.add_argument("--with-attributes", action="store_true", help="also run slow in-loop serial attribute backfill")
    args = parser.parse_args()

    scale_runtime.setup_repo()
    scale_runtime.install_auth_and_pacing(args.interval)

    import data_fetcher

    max_page = args.max_page if args.max_page > 0 else max(2, math.ceil(args.target_users / 50) + 1)
    max_best_users = args.max_best_users if args.max_best_users > 0 else args.target_users
    if args.countries is None or args.countries.lower() == "none":
        countries = [None]
    else:
        countries = [c.strip() for c in args.countries.split(",") if c.strip()]

    print("fetch start params:", {
        "countries": countries, "max_page": max_page, "max_best_users": max_best_users,
        "max_maps": args.max_maps, "skip_attributes": not args.with_attributes,
    }, flush=True)
    print("before:", scale_runtime.db_stats(), flush=True)

    t0 = time.time()
    data_fetcher.fetch_mode(
        "taiko", 1,
        countries=countries,
        max_page=max_page,
        max_best_users=max_best_users,
        max_maps=args.max_maps,
        skip_attributes=not args.with_attributes,
    )
    dt = time.time() - t0
    print(f"fetch_mode done in {dt:.1f}s ({dt/60:.1f} min)", flush=True)
    print("after:", scale_runtime.db_stats(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
