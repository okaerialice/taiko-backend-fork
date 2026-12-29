#!/usr/bin/env python3
"""Inference-side smoke & convergence report for taiko on result/data_deploy.db.

Runs on a temporary copy of the deploy database so Score_b / Score_u / embeddings
in the real artifacts are never modified. Reports:

- row counts of trained embeddings and ModEmbedding alpha / vector norms
- for several users spanning different ranks: comfort star from Top100 base
  stars vs predicted top recommendations' star / PP / break / pass distributions
"""
import argparse
import math
import os
import shutil
import statistics
import tempfile
import time
import traceback

import scale_runtime


def main():
    parser = argparse.ArgumentParser(description="Taiko recommender inference smoke + convergence report")
    parser.add_argument("--config", default="config/taiko.json")
    parser.add_argument("--uids", default="", help="comma-separated user IDs (default: 3 users spanning rank range)")
    args = parser.parse_args()

    scale_runtime.setup_repo()

    import pandas as pd
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    from data import repository
    from data.model import NetworkConfig, ModEmbedding
    import osu_utils
    from recommender import PPRecommender

    config = NetworkConfig.from_config(args.config)
    src = "result/data_deploy.db" if os.path.exists("result/data_deploy.db") else "result/data.db"

    tmp = tempfile.TemporaryDirectory(prefix="taiko-smoke-")
    try:
        shutil.copyfile(src, os.path.join(tmp.name, "data_deploy.db"))
        conn = repository.get_connection(deploy=True, result_path=tmp.name)

        n_users = conn.execute("SELECT COUNT(*) FROM UserEmbedding").fetchone()[0]
        n_bmaps = conn.execute("SELECT COUNT(*) FROM BeatmapEmbedding").fetchone()[0]
        n_scores = conn.execute("SELECT COUNT(*) FROM Score WHERE game_mode='taiko'").fetchone()[0]
        print(f"=== deploy DB: UserEmbedding={n_users} BeatmapEmbedding={n_bmaps} taiko scores={n_scores} ===", flush=True)

        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({ModEmbedding.TABLE_NAME})")]
        emb_cols = [c for c in cols if c.startswith("mod_embedding_") and c not in ("mod_embedding_alpha", "mod_embedding_sigma")]
        rows = conn.execute(f"SELECT mod, mod_embedding_alpha, {', '.join(emb_cols)} FROM ModEmbedding ORDER BY CAST(mod AS INT)").fetchall()
        print("\n=== [0] ModEmbedding diagnostics ===", flush=True)
        mod_nonzero_alpha = 0
        for r in rows:
            mod, alpha = r[0], float(r[1] or 0.0)
            vec = [float(v or 0.0) for v in r[2:]]
            norm = math.sqrt(sum(v * v for v in vec))
            if alpha > 0:
                mod_nonzero_alpha += 1
            print(f"  mod={mod:>3} alpha={alpha:.6g} |emb|={norm:.4f}", flush=True)

        # choose UIDs spanning rank range
        if args.uids:
            uids = [int(x.strip()) for x in args.uids.split(",") if x.strip()]
        else:
            ranked = [r[0] for r in conn.execute(
                "SELECT user_id FROM User WHERE game_mode='taiko' ORDER BY rank ASC"
            ).fetchall()]
            if not ranked:
                ranked = [r[0] for r in conn.execute("SELECT DISTINCT user_id FROM UserEmbedding LIMIT 10").fetchall()]
            picks = []
            if ranked:
                for frac in (0.0, 0.5, 0.9):
                    picks.append(int(ranked[min(len(ranked) - 1, int(len(ranked) * frac))]))
            uids = list(dict.fromkeys(picks))

        rec = PPRecommender(config, conn)
        for uid in uids:
            print(f"\n================ UID {uid} ================", flush=True)
            try:
                # base comfort star from non-DT/HT Top100 base star ('0' key in mod_star)
                base_stars = []
                for (m_star,) in conn.execute(
                    "SELECT b.mod_star FROM Score s JOIN Beatmap b ON b.id=s.beatmap_id "
                    "WHERE s.user_id=? AND s.game_mode='taiko' AND s.is_dt=0 AND s.is_ht=0 AND b.mod_star IS NOT NULL",
                    (uid,),
                ):
                    import json
                    try:
                        d = json.loads(m_star)
                        if "0" in d:
                            base_stars.append(float(d["0"]))
                    except Exception:
                        pass
                med_star = statistics.median(base_stars) if base_stars else None

                user_bp = rec.pp_rule_set.user_bp(uid)
                if len(user_bp.pp_order_list) == 0:
                    print("user_bp empty, skip")
                    continue
                print(f"user_bp n={len(user_bp.pp_order_list)} top_pp={max(user_bp.pp_order_list):.1f} "
                      f"min_bp_pp={min(user_bp.pp_order_list):.1f} base_star_median={med_star}", flush=True)

                # check predict_score_std on first BP map for NM
                top_bid = None
                try:
                    r0 = conn.execute(
                        "SELECT bid FROM (SELECT beatmap_id AS bid, MAX(pp) FROM Score WHERE user_id=? AND game_mode='taiko')",
                        (uid,),
                    ).fetchone()
                    top_bid = int(r0[0]) if r0 and r0[0] is not None else None
                except Exception:
                    pass
                if top_bid is not None:
                    ps = osu_utils.predict_score_std(conn, uid, "", config, top_bid, "0")
                    print(f"predict_score_std(uid, bid={top_bid}, NM) -> {ps}", flush=True)

                for mod in [["NM"], ["DT"], ["HD"], ["HR"]]:
                    label = "+".join(mod)
                    t0 = time.time()
                    data = rec.recall(uid, beatmap_ids=[], required_mods=mod,
                                      min_pp=min(user_bp.pp_order_list), max_size=3000)
                    ranked = rec.rank(uid, data, user_bp)
                    top20 = ranked.head(20)
                    mean_star = float(top20["star"].mean()) if len(top20) and "star" in top20 else float("nan")
                    mean_break = float(top20["break_prob"].mean()) if len(top20) and "break_prob" in top20 else float("nan")
                    mean_pass = float(top20["pass_prob"].mean()) if len(top20) and "pass_prob" in top20 else float("nan")
                    print(f"\n[{label}] candidates={len(ranked)} took={time.time()-t0:.2f}s "
                          f"top20_mean_star={mean_star:.2f} mean_break={mean_break:.3f} mean_pass={mean_pass:.3f}", flush=True)
                    if len(ranked):
                        print(ranked.head(5)[["name", "star", "pred_pp", "pp_gain_expect", "break_prob", "pass_prob"]], flush=True)
            except Exception:
                print(f"UID {uid} FAILED:", flush=True)
                traceback.print_exc()

        try:
            simt = rec.similarity_tree(uids[0], "")
            print(f"\nsimilarity_tree(uid={uids[0]}) rows={None if simt is None else len(simt)}", flush=True)
        except Exception:
            traceback.print_exc()

        print(f"\nSMOKE_VERDICT mod_nonzero_alpha={mod_nonzero_alpha}/{len(rows)} UserEmbedding={n_users} BeatmapEmbedding={n_bmaps}", flush=True)
        print("SMOKE DONE", flush=True)
        repository.close_all_connections()
    finally:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
