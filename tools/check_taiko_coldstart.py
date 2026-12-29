#!/usr/bin/env python3
"""Check a single unseen player's overlap and ML recommendation quality safely.

Copies result/data.db (+ config/taiko.json) into a temporary directory, runs
`data_fetcher.update_single_user` there (so the formal trained DBs are never
touched), and reports:
  - Top100 overlap with BeatmapEmbedding / nonzero-alpha embeddings / >=20-play maps
  - user BP stats and NM/HD/HR/DT top recommendations (star, predicted PP, pass/break)
  - optional comparison with the formula website API (--formula)

Example (from repo root):
    python tools/check_taiko_coldstart.py --uid 18484921 --json-out result/coldstart_18484921.json
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

import scale_runtime


def main():
    parser = argparse.ArgumentParser(description="Isolated cold-start check for a taiko player")
    parser.add_argument("--uid", type=int, required=True, help="osu! numeric user ID to test")
    parser.add_argument("--formula", action="store_true", help="also fetch formula-site recommendation for comparison")
    parser.add_argument("--formula-url", default="https://taiko-personal.app.workbuddy.host/api/analyze?uid={uid}&sharecode=QOVHRNWYLQ")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    scale_runtime.setup_repo()
    scale_runtime.install_auth_and_pacing(0.25)

    from data import api, repository
    # Load gitignored secret into memory once; after chdir to tmp, data/api.py
    # still resolves osu_tools_command without copying secret.json anywhere.
    secret_path = os.path.join(scale_runtime.REPO, "data", "secret.json")
    if os.path.isfile(secret_path):
        with open(secret_path, encoding="utf-8") as fh:
            api.secret_object = json.load(fh)
    from data.model import NetworkConfig, BeatmapEmbedding
    import data_fetcher
    from recommender import PPRecommender

    tmp = tempfile.mkdtemp(prefix="taiko-coldstart-")
    out = {"uid": args.uid}
    try:
        os.makedirs(os.path.join(tmp, "result"), exist_ok=True)
        os.makedirs(os.path.join(tmp, "config"), exist_ok=True)
        shutil.copy2("result/data.db", os.path.join(tmp, "result", "data.db"))
        shutil.copy2("config/taiko.json", os.path.join(tmp, "config", "taiko.json"))
        cwd = os.getcwd()
        os.chdir(tmp)
        config = NetworkConfig.from_config("config/taiko.json")
        data_fetcher.SKIP_ATTRIBUTE_CALCULATION = True

        conn = repository.get_connection(deploy=False, result_path="result")
        t0 = time.time()
        ok, uid = data_fetcher.update_single_user(conn, config, user_id=args.uid)
        conn.commit()
        print(f"[coldstart] uid={args.uid} update_single_user ok={ok} took={time.time()-t0:.1f}s", flush=True)

        # update_single_user inserts new Beatmap rows with empty mod_star / mod_max_pp
        # (SKIP_ATTRIBUTE_CALCULATION=True). Backfill only the played pairs on this
        # temporary DB copy so osu_utils.get_user_bp / PPRecommender never KeyError.
        sandbox_db = os.path.join(tmp, "result", "data.db").replace("\\", "/")
        sandbox_res = os.path.join(tmp, "mod_attributes.jsonl").replace("\\", "/")
        base_res = os.path.join(scale_runtime.REPO, "result", "mod_attributes.jsonl")
        if os.path.isfile(base_res):
            shutil.copy2(base_res, sandbox_res)
        cache_dir = os.path.join(os.path.dirname(scale_runtime.REPO), ".tools", "mapcache").replace("\\", "/")
        subprocess.run([
            sys.executable, "-u", "tools/fill_mod_attributes.py",
            "--db", sandbox_db, "--scope", "scored", "--jobs", "24",
            "--download-workers", "12", "--cache-dir", cache_dir, "--results", sandbox_res,
        ], cwd=scale_runtime.REPO, check=True)
        subprocess.run([
            sys.executable, "-u", "tools/apply_mod_attributes.py",
            "--db", sandbox_db, "--results", sandbox_res,
        ], cwd=scale_runtime.REPO, check=True)
        repository.close_all_connections()
        conn = repository.get_connection(deploy=False, result_path="result")

        score_rows = conn.execute(
            "SELECT DISTINCT beatmap_id FROM Score WHERE user_id=? AND game_mode='taiko'", (args.uid,)
        ).fetchall()
        bp_bids = {int(r[0]) for r in score_rows}
        b_id_col = BeatmapEmbedding.BEATMAP_ID
        b_table = BeatmapEmbedding.TABLE_NAME
        overlap_all = conn.execute(
            f"SELECT COUNT(DISTINCT id) FROM {b_table}"
        ).fetchone()[0]
        in_bemb = {int(r[0]) for r in conn.execute(f"SELECT {b_id_col} FROM {b_table}").fetchall()}
        in_nonzero = {int(r[0]) for r in conn.execute(
            f"SELECT {b_id_col} FROM {b_table} WHERE item_embedding_alpha != 0"
        ).fetchall()}
        maps_ge20 = {int(r[0]) for r in conn.execute(
            "SELECT beatmap_id FROM Score WHERE game_mode='taiko' AND NOT is_ez AND NOT is_fl AND NOT is_ht AND pp>=1 "
            "GROUP BY beatmap_id HAVING COUNT(*) >= 20"
        ).fetchall()}
        out["bp_count"] = len(bp_bids)
        out["overlap_beatmap_embedding"] = len(bp_bids & in_bemb)
        out["overlap_nonzero_alpha"] = len(bp_bids & in_nonzero)
        out["overlap_recallable_ge20"] = len(bp_bids & maps_ge20)
        out["all_beatmap_embeddings"] = overlap_all
        out["recallable_ge20_maps"] = len(maps_ge20)
        print(f"[coldstart] Top100 overlap: BeatmapEmbedding={len(bp_bids & in_bemb)}/{len(bp_bids)} "
              f"nonzero_alpha={len(bp_bids & in_nonzero)}/{len(bp_bids)} >=20play={len(bp_bids & maps_ge20)}/{len(bp_bids)} "
              f"| pool: embeddings={overlap_all}, >=20play={len(maps_ge20)}", flush=True)

        rec = PPRecommender(config, conn)
        user_bp = rec.pp_rule_set.user_bp(args.uid)
        bp_pps = list(user_bp.pp_order_list)
        out["bp_top"] = max(bp_pps) if bp_pps else 0.0
        out["bp_median"] = sorted(bp_pps)[len(bp_pps) // 2] if bp_pps else 0.0
        out["bp_min"] = min(bp_pps) if bp_pps else 0.0
        print(f"[coldstart] user_bp n={len(bp_pps)} top={out['bp_top']:.1f} median={out['bp_median']:.1f} min={out['bp_min']:.1f}", flush=True)

        out["by_mod"] = {}
        for mod in [["NM"], ["HD"], ["HR"], ["DT"]]:
            label = "+".join(mod)
            try:
                data = rec.recall(args.uid, beatmap_ids=[], required_mods=mod,
                                  min_pp=min(bp_pps) if bp_pps else 0, max_size=3000)
                ranked = rec.rank(args.uid, data, user_bp)
                cols = [c for c in ["name", "star", "pred_pp", "pp_gain_expect", "break_prob", "pass_prob"] if c in ranked.columns]
                top8 = ranked.head(8)
                rows = [{k: (float(v) if isinstance(v, (int, float)) else str(v)) for k, v in row.items()}
                        for row in top8[cols].to_dict(orient="records")]
                out["by_mod"][label] = {"candidates": len(ranked), "top": rows}
                print(f"\n[ML {label}] candidates={len(ranked)}")
                if rows:
                    for r in rows[:5]:
                        print(f"  ★{r.get('star', 0):.2f} pred_pp={r.get('pred_pp', 0):.1f} "
                              f"pass={r.get('pass_prob', 0):.2f} break={r.get('break_prob', 0):.2f} gain={r.get('pp_gain_expect', 0):.1f} "
                              f"| {r.get('name', '')[:40]}", flush=True)
            except Exception as exc:
                out["by_mod"][label] = {"error": f"{type(exc).__name__}: {exc}"}
                print(f"[ML {label}] ERROR {type(exc).__name__}: {exc}", flush=True)

        if args.formula:
            try:
                url = args.formula_url.format(uid=args.uid)
                with urllib.request.urlopen(url, timeout=60) as r:
                    formula = json.loads(r.read().decode("utf-8"))
                recs = formula.get("recommendations") or []
                reach = sorted([x for x in recs if x.get("reachable")], key=lambda x: -(x.get("gainExpect") or 0))
                out["formula_profile"] = {k: formula.get("profile", {}).get(k)
                                          for k in ("pp", "plainAcc", "plainStar", "top1Pp", "bp100Pp", "reachableCount")}
                out["formula_reachable_top"] = [
                    {k: x.get(k) for k in ("id", "title", "mods", "star", "ppPred", "gainExpect", "passRate")}
                    for x in reach[:8]
                ]
                print("\n[Formula site — reachable + gainExpect Top 8]", flush=True)
                for x in out["formula_reachable_top"]:
                    print(f"  ★{x['star']:.2f} pred_pp={x.get('ppPred')} gain={x.get('gainExpect')} "
                          f"pass={round((x.get('passRate') or 0)*100)}% mods={x['mods']} | {str(x['title'])[:40]}", flush=True)
            except Exception as exc:
                print(f"[formula] ERROR {type(exc).__name__}: {exc}", flush=True)

        repository.close_all_connections()
        os.chdir(cwd)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        print(f"\nSAVED {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
