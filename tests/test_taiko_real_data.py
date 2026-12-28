#!/usr/bin/env python3
"""Real-data tests for the experimental osu!taiko fork.

These tests run against a trained database in ``result/`` (produced by
``pipeline.py config/taiko.json``) and cover the inference-side pieces:

* PP prediction helpers (``map_osu_pp`` round trip, ``predict_score_std``)
* the kNN pass-probability kernel (``estimate_pass_probability``)
* recommender recall / rank / similarity_tree with ``TaikoPP``
* the single-user online update path (``online=True`` provider +
  ``train_personal_embedding_online``)

Run from the repository root with the project dependencies installed:

    pip install -r requirements.txt
    python tests/test_taiko_real_data.py

If the result artifacts or numpy/pandas/scipy/sklearn are missing, the whole
test class is skipped instead of failing (the dependency-free contract tests in
``test_taiko_contract.py`` remain the always-on checks).
"""
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DB = ROOT / "result" / "data_deploy.db"
TRAIN_DB = ROOT / "result" / "data.db"
BALL_TREE = ROOT / "result" / "ball-tree-taiko.pkl"


def _skip_reason():
    try:
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        import scipy  # noqa: F401
        import sklearn  # noqa: F401
    except Exception:
        return "third-party dependencies missing (pip install -r requirements.txt)"
    if not DEPLOY_DB.exists() and not TRAIN_DB.exists():
        return "trained database not found in result/ (run pipeline.py first)"
    if not BALL_TREE.exists():
        return "ball tree not found in result/ (run pipeline.py first)"
    return ""


DB_SOURCE = DEPLOY_DB if DEPLOY_DB.exists() else TRAIN_DB


@unittest.skipIf(bool(_skip_reason()), _skip_reason())
class TaikoRealDataTest(unittest.TestCase):
    UID = 165027
    BID = 5544227  # a map that is in the sample play set (played or recalled)

    @classmethod
    def setUpClass(cls):
        cls._cwd = os.getcwd()
        os.chdir(ROOT)
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

        import numpy as np
        import pandas as pd
        import osu_utils
        import train_pass_kernel
        from data import repository
        from data.model import BeatmapEmbedding, ModEmbedding, NetworkConfig, Score, UserEmbedding
        from recommender import PPRecommender
        from score.taiko_provider import TaikoScoreDataProvider

        cls.np = np
        cls.pd = pd
        cls.osu_utils = osu_utils
        cls.estimate_pass_probability = staticmethod(train_pass_kernel.estimate_pass_probability)
        cls.repository = repository
        cls.NetworkConfig = NetworkConfig
        cls.Score = Score
        cls.UserEmbedding = UserEmbedding
        cls.BeatmapEmbedding = BeatmapEmbedding
        cls.ModEmbedding = ModEmbedding
        cls.PPRecommender = PPRecommender
        cls.TaikoScoreDataProvider = TaikoScoreDataProvider
        cls.config = NetworkConfig.from_config("config/taiko.json")

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._cwd)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        shutil.copyfile(str(DB_SOURCE), os.path.join(self._tmp.name, "data_deploy.db"))
        self.conn = self.repository.get_connection(deploy=True, result_path=self._tmp.name)

    def tearDown(self):
        self.repository.close_all_connections()
        self._tmp.cleanup()

    # ---- PP prediction ----------------------------------------------------

    def test_map_osu_pp_round_trip(self):
        for real_pp in (15.0, 80.0, 250.0, 520.0):
            train_value = self.osu_utils.map_osu_pp(real_pp, real_to_train=True, max_pp=600.0)
            back = self.osu_utils.map_osu_pp(train_value, real_to_train=False, max_pp=600.0)
            self.assertTrue(self.np.isfinite(train_value))
            self.assertAlmostEqual(back, real_pp, delta=1.0, msg=f"round trip failed for {real_pp}")

    def test_predict_score_std_returns_finite_estimate(self):
        mod_alpha = self.conn.execute(
            "SELECT mod_embedding_alpha FROM ModEmbedding WHERE mod = '0'").fetchone()[0]
        result = self.osu_utils.predict_score_std(self.conn, self.UID, "", self.config, self.BID, "0")
        if result is None:
            # predict_score_std only returns None when a Bayesian variance
            # parameter was never trained (alpha == 0). On a tiny sample ALS
            # can stop before epochs 2-3 where mod embeddings are fitted.
            self.assertEqual(mod_alpha, 0.0,
                             "predict_score_std returned None although mod alpha is trained")
            return
        pred_pp, pred_std = result
        self.assertTrue(self.np.isfinite(pred_pp), f"pred_pp not finite: {pred_pp}")
        self.assertTrue(self.np.isfinite(pred_std) and pred_std >= 0, f"pred_std invalid: {pred_std}")

    def test_predict_score_returns_finite_scores(self):
        query_params = {
            self.UserEmbedding.TABLE_NAME + "." + self.UserEmbedding.USER_ID: ("=", self.UID),
            self.UserEmbedding.TABLE_NAME + "." + self.UserEmbedding.GAME_MODE: ("=", self.config.game_mode),
            self.ModEmbedding.TABLE_NAME + "." + self.ModEmbedding.MOD: ("=", "0"),
            self.BeatmapEmbedding.TABLE_NAME + ".item_embedding_alpha": ("!=", 0),
        }
        rows = self.osu_utils.predict_score(
            self.conn, query_params, self.config.embedding_size,
            projection=[self.BeatmapEmbedding.TABLE_NAME + "." + self.BeatmapEmbedding.BEATMAP_ID])
        self.assertGreater(len(rows), 0, "predict_score returned no rows for a trained user")
        for score, _bid in rows:
            self.assertTrue(self.np.isfinite(score), f"non-finite predicted score: {score}")

    # ---- pass-probability kernel -------------------------------------------

    def test_pass_probability_kernel(self):
        bids = [r[0] for r in self.conn.execute(
            "SELECT beatmap_id FROM Score WHERE game_mode = 'taiko' "
            "GROUP BY beatmap_id ORDER BY COUNT(*) DESC LIMIT 6")]
        self.assertEqual(len(bids), 6)

        probs = self.estimate_pass_probability(self.UID, "", bids, 0, self.config, self.conn, is_hr=False)
        self.assertEqual(len(probs), len(bids))
        self.assertTrue(self.np.all(self.np.isfinite(probs)))
        self.assertTrue(self.np.all((probs >= 0) & (probs <= 1)), f"pass probs out of range: {probs}")

        probs_hr = self.estimate_pass_probability(self.UID, "", bids, 0, self.config, self.conn, is_hr=True)
        self.assertEqual(len(probs_hr), len(bids))
        self.assertTrue(self.np.all(self.np.isfinite(probs_hr)))

    # ---- recommender -------------------------------------------------------

    def _recommender(self):
        return self.PPRecommender(self.config, self.conn)

    def test_recommender_recall_and_rank(self):
        rec = self._recommender()
        user_bp = rec.pp_rule_set.user_bp(self.UID)
        self.assertGreater(len(user_bp.pp_order_list), 0, "user_bp is empty")

        data = rec.recall(self.UID, beatmap_ids=[], required_mods=["NM"],
                          min_pp=min(user_bp.pp_order_list), max_size=3000)
        self.assertGreater(len(data), 0, "recall returned no candidates")
        self.assertEqual(list(data.index.names), ["id", "mod"])
        for column in ("star", "max_pp", "pred_pp", "name", "speed", "valid_count"):
            self.assertIn(column, data.columns)

        ranked = rec.rank(self.UID, data.copy(), user_bp)
        expected = {"name", "star", "pred_pp", "break_prob", "pass_prob",
                    "pp_gain_expect", "true_pp", "true_score_id"}
        self.assertTrue(expected.issubset(set(ranked.columns)), set(ranked.columns))
        self.assertTrue((ranked["pp_gain_expect"] >= 0).all())
        self.assertTrue(ranked["pp_gain_expect"].is_monotonic_decreasing)
        for column in ("break_prob", "pass_prob"):
            values = ranked[column].dropna()
            self.assertTrue(((values >= 0) & (values <= 1)).all(), f"{column} out of [0, 1]")

        dt_data = rec.recall(self.UID, beatmap_ids=[], required_mods=["DT"], max_size=3000)
        self.assertGreater(len(dt_data), 0, "DT recall returned no candidates")
        self.assertTrue((dt_data.index.get_level_values("mod") == "64").all())

    def test_similarity_tree(self):
        rec = self._recommender()
        similar = rec.similarity_tree(self.UID, "")
        self.assertIsNotNone(similar)
        self.assertEqual(len(similar), 150)  # k = 150
        self.assertEqual(int(similar.iloc[0]["id"]), self.UID, "nearest neighbour should be the user itself")
        self.assertAlmostEqual(float(similar.iloc[0]["distance"]), 0.0, places=5)
        self.assertTrue(similar["distance"].is_monotonic_increasing)

    # ---- single-user online update path ------------------------------------

    def test_zz_online_single_user_training(self):
        """online=True provider + train_personal_embedding_online on taiko."""
        from data import data_process
        import train_score_als_db

        key = f"{self.UID}-taiko-"
        weights = data_process.load_weight_online(self.config, key, self.conn)
        weights.beatmap_embedding.key_to_embed_id = weights.beatmap_embedding.key_to_embed_id.to_dict()
        weights.user_embedding.key_to_embed_id = weights.user_embedding.key_to_embed_id.to_dict()
        weights.mod_embedding.key_to_embed_id = weights.mod_embedding.key_to_embed_id.to_dict()

        provider = self.TaikoScoreDataProvider(weights, self.config, self.conn, online=True)
        data = provider.provide_user_data(key, 100, ignore_less=False)
        self.assertIsNotNone(data, "online provider returned no data for a user with scores")
        scores, beatmap_emb_ids, mod_emb_ids, regression_weights = data
        self.assertGreater(len(scores), 0)
        self.assertEqual(len(scores), len(beatmap_emb_ids))
        self.assertEqual(len(scores), len(mod_emb_ids))
        self.assertEqual(len(scores), len(regression_weights))
        self.assertTrue(self.np.all(self.np.isfinite(scores)))

        before = self.conn.execute(
            "SELECT neighbor_id FROM UserEmbedding WHERE id = ? AND game_mode = 'taiko'",
            (self.UID,)).fetchone()
        train_score_als_db.train_personal_embedding_online(self.config, key, self.conn)
        after = self.conn.execute(
            "SELECT count, neighbor_id, neighbor_distance FROM UserEmbedding "
            "WHERE id = ? AND game_mode = 'taiko'", (self.UID,)).fetchone()
        self.assertIsNotNone(after, "UserEmbedding row missing after online training")
        self.assertGreater(after[0], 0, "online training did not use any score")
        self.assertIsNotNone(after[1], "neighbors were not updated by online training")
        self.assertIsNotNone(before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
