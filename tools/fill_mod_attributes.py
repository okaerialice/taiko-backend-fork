#!/usr/bin/env python3
"""Parallel osu!-tools attribute backfill for the taiko fork (stdlib only).

`data_fetcher.ensure_beatmap_attributes()` runs osu-tools once per beatmap per
mod combination inside the main fetch loop, which is slow for larger samples.
This helper runs the same `simulate` invocations concurrently with a resumable
JSONL checkpoint. After it finishes, run `tools/apply_mod_attributes.py` to
write the results into `Beatmap.MOD_STAR` / `Beatmap.MOD_MAX_PP`.

Usage (from the repository root):

    python tools/fill_mod_attributes.py --scope scored --jobs 16
    python tools/apply_mod_attributes.py

Command resolution: `--dotnet` / `--calculator` if given, otherwise derived from
`data/secret.json` -> `osu_tools_command` (same setting data_fetcher uses, e.g.
["dotnet", "<path>/PerformanceCalculator/bin/Release/net10.0/PerformanceCalculator.dll"]).
"""
import argparse
import concurrent.futures as cf
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request

# mod_int -> mod acronym list, identical to osu_utils.STD_MODS / TAIKO_MODS
MOD_ARGS = {
    "0": [],
    "8": ["HD"],
    "16": ["HR"],
    "64": ["DT"],
    "24": ["HD", "HR"],
    "72": ["HD", "DT"],
    "80": ["HR", "DT"],
    "88": ["HR", "HD", "DT"],
}

USER_AGENT = "taiko-backend-fork-attr-fill/1.0"


def resolve_tools(args):
    dotnet = args.dotnet
    calculator = args.calculator
    if not calculator:
        secret_path = os.path.join("data", "secret.json")
        if os.path.exists(secret_path):
            try:
                cmd = json.load(open(secret_path, encoding="utf-8")).get("osu_tools_command") or []
            except Exception:  # noqa: BLE001
                cmd = []
            if len(cmd) >= 2 and str(cmd[1]).lower().endswith(".dll"):
                dotnet = dotnet or cmd[0]
                calculator = cmd[1]
    if not dotnet:
        dotnet = "dotnet"
    if not calculator:
        raise SystemExit(
            "未找到 PerformanceCalculator.dll：请在 data/secret.json 的 osu_tools_command 中配置"
            "（[dotnet, 编译出的 PerformanceCalculator.dll]），或传 --calculator <path.dll>")
    return dotnet, calculator


def load_pairs(db_path, mode, scope):
    conn = sqlite3.connect(db_path)
    try:
        if scope == "all":
            pairs = [(bid, mod) for (bid,) in conn.execute(
                "SELECT id FROM Beatmap WHERE game_mode = ? ORDER BY id", (mode,))
                     for mod in MOD_ARGS]
        else:
            pairs = [(bid, str(mod)) for bid, mod in conn.execute(
                "SELECT DISTINCT s.beatmap_id, (s.is_dt*64 + s.is_hr*16 + s.is_hd*8) "
                "FROM Score s JOIN Beatmap b ON b.id = s.beatmap_id "
                "WHERE b.game_mode = ? ORDER BY s.beatmap_id", (mode,))]
    finally:
        conn.close()
    if scope == "scored":
        # de-duplicate / keep deterministic order
        pairs = sorted(set((int(b), str(m)) for b, m in pairs))
    return pairs


def download_one(bid, cache_dir):
    path = os.path.join(cache_dir, f"{bid}.osu")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return bid, True
    for attempt in range(3):
        try:
            req = urllib.request.Request(f"https://osu.ppy.sh/osu/{bid}",
                                         headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as res:
                content = res.read()
            if content:
                tmp = path + ".part"
                with open(tmp, "wb") as fd:
                    fd.write(content)
                os.replace(tmp, path)
                return bid, True
        except Exception:  # noqa: BLE001
            time.sleep(1 + attempt)
    return bid, False


def main(argv=None):
    parser = argparse.ArgumentParser(description="Concurrent osu-tools backfill for Beatmap MOD_STAR / MOD_MAX_PP")
    parser.add_argument("--db", default="result/data.db", help="SQLite database path")
    parser.add_argument("--results", default="result/mod_attributes.jsonl", help="resumable JSONL checkpoint")
    parser.add_argument("--cache-dir", default="result/cache/maps", help="directory for cached .osu files")
    parser.add_argument("--mode", default="taiko", choices=["taiko", "osu"], help="osu! ruleset")
    parser.add_argument("--scope", default="scored", choices=["scored", "all"],
                        help="scored: (beatmap, mod) pairs present in Score; all: every beatmap x 8 mod combos")
    parser.add_argument("--jobs", type=int, default=16, help="parallel osu-tools workers")
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument("--dotnet", default=None)
    parser.add_argument("--calculator", default=None, help="path to PerformanceCalculator.dll")
    parser.add_argument("--limit", type=int, default=0, help="only process the first N pending pairs (testing)")
    args = parser.parse_args(argv)

    if not os.path.exists(args.db):
        raise SystemExit(f"database not found: {args.db}")
    dotnet, calculator = resolve_tools(args)

    os.makedirs(args.cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.results)), exist_ok=True)

    pairs = load_pairs(args.db, args.mode, args.scope)
    beatmaps = sorted({b for b, _ in pairs})
    print(f"[fill] mode={args.mode} scope={args.scope} pairs={len(pairs)} beatmaps={len(beatmaps)}", flush=True)

    # phase 1: download .osu files (cached on disk)
    t0 = time.time()
    need = [b for b in beatmaps if not (os.path.exists(os.path.join(args.cache_dir, f"{b}.osu"))
                                         and os.path.getsize(os.path.join(args.cache_dir, f"{b}.osu")) > 0)]
    failed_dl = []
    if need:
        print(f"[fill] downloading {len(need)} .osu files ...", flush=True)
        with cf.ThreadPoolExecutor(max_workers=max(1, args.download_workers)) as ex:
            for bid, ok in ex.map(lambda b: download_one(b, args.cache_dir), need):
                if not ok:
                    failed_dl.append(bid)
        print(f"[fill] download done: ok={len(need)-len(failed_dl)} failed={len(failed_dl)} "
              f"in {time.time()-t0:.1f}s", flush=True)
    if failed_dl:
        print(f"[fill] failed beatmaps: {failed_dl[:10]}", flush=True)

    # phase 2: resume + simulate concurrently
    done = set()
    if os.path.exists(args.results):
        with open(args.results, encoding="utf-8") as fd:
            for line in fd:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        done.add((int(rec["bid"]), str(rec["mod"])))
                    except Exception:  # noqa: BLE001
                        pass
    todo = [(b, m) for b, m in pairs
            if (b, m) not in done and os.path.exists(os.path.join(args.cache_dir, f"{b}.osu"))]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[fill] cached={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        print("[fill] nothing to do", flush=True)
        return 0

    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1")
    lock = threading.Lock()
    out_fd = open(args.results, "a", encoding="utf-8")
    failures = []
    counter = 0

    def run_one(item):
        bid, mod = item
        path = os.path.join(args.cache_dir, f"{bid}.osu")
        cmd = [dotnet, calculator, "simulate", args.mode, path, *sum((["-m", m] for m in MOD_ARGS[mod]), []), "-j"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, env=env)
            if proc.returncode != 0:
                return bid, mod, None, (proc.stderr or proc.stdout)[-200:]
            data = json.loads(proc.stdout)
            rec = {
                "bid": bid, "mod": mod,
                "star": round(float(data["difficulty_attributes"]["star_rating"]), 5),
                "pp": round(float(data["performance_attributes"]["pp"]), 5),
            }
            return bid, mod, rec, None
        except Exception as exc:  # noqa: BLE001
            return bid, mod, None, f"{type(exc).__name__}: {exc}"

    t1 = time.time()
    with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        for bid, mod, rec, err in ex.map(run_one, todo):
            counter += 1
            if rec is None:  # one retry
                bid, mod, rec, err = run_one((bid, mod))
            if rec is None:
                failures.append((bid, mod, err))
            else:
                with lock:
                    out_fd.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    out_fd.flush()
            if counter % 500 == 0:
                print(f"[fill] {counter}/{len(todo)} fail={len(failures)} "
                      f"elapsed={time.time()-t1:.0f}s", flush=True)
    out_fd.close()
    print(f"[fill] done: todo={len(todo)} fail={len(failures)} in {time.time()-t1:.1f}s "
          f"-> {args.results}", flush=True)
    if failures:
        print(f"[fill] failure sample: {failures[:5]}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
