#!/usr/bin/env python3
"""Dependency-free contract tests for the experimental osu!taiko fork.

Run from the repository root:
    python tests/test_taiko_contract.py
"""
import ast
import importlib.util
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class FetchTaikoStructureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / "data_fetcher.py").read_text(encoding="utf-8"))
        cls.fn = next(
            node for node in cls.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "fetch_mode"
        )

    def _wrapper_call(self, fn_name):
        fn = next(
            node for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == fn_name
        )
        call = next(node for node in ast.walk(fn) if isinstance(node, ast.Call))
        return call

    def test_mode_wrappers(self):
        taiko_call = self._wrapper_call("fetch_taiko")
        self.assertEqual(taiko_call.func.id, "fetch_mode")
        self.assertEqual([ast.literal_eval(arg) for arg in taiko_call.args], ["taiko", 1])
        std_call = self._wrapper_call("fetch_std")
        self.assertEqual(std_call.func.id, "fetch_mode")
        self.assertEqual([ast.literal_eval(arg) for arg in std_call.args], ["osu", 0])

    def test_db_setup_calls_inside_with_block(self):
        with_node = next(node for node in self.fn.body if isinstance(node, ast.With))
        calls = [
            stmt.value.func.attr
            for stmt in with_node.body
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
        ]
        self.assertEqual(calls, ["create", "create", "create", "create"])

    def test_beatmap_select_filters_by_game_mode(self):
        selects = [
            node for node in ast.walk(self.fn)
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "select"
        ]
        self.assertTrue(selects, "fetch_mode should query Beatmap.MOD_STAR")
        has_mode_filter = False
        for call in selects:
            for kw in call.keywords:
                if kw.arg == "where" and isinstance(kw.value, ast.Dict):
                    values = [
                        v for v in kw.value.values
                        if isinstance(v, ast.Name) and v.id == "game_mode"
                    ]
                    if values:
                        has_mode_filter = True
        self.assertTrue(has_mode_filter, "Beatmap select must filter GAME_MODE by game_mode")

    def test_attribute_backfill_uses_batched_commits(self):
        commits = [
            node for node in ast.walk(self.fn)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "commit"
        ]
        self.assertEqual(len(commits), 2, "fetch_mode should commit every 50 rows and once at the end")


    def test_ranking_request_omits_empty_variant(self):
        fn = next(
            node for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "fetch_user_ranking"
        )
        param_keys = []
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Dict)
                and any(isinstance(t, ast.Name) and t.id == "param" for t in node.targets)
            ):
                param_keys = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
        self.assertEqual(param_keys, ["cursor[page]"])
        source = (ROOT / "data_fetcher.py").read_text(encoding="utf-8")
        self.assertIn('if variant:\n            param["variant"] = variant', source)

    def test_skip_attributes_blocks_osu_tools_calls(self):
        source = (ROOT / "data_fetcher.py").read_text(encoding="utf-8")
        self.assertIn("SKIP_ATTRIBUTE_CALCULATION = bool(skip_attributes)", source)
        self.assertIn("if not SKIP_ATTRIBUTE_CALCULATION:", source)


class TaikoProviderTest(unittest.TestCase):
    def setUp(self):
        self._saved = dict(sys.modules)
        score_pkg = types.ModuleType("score")
        score_pkg.__path__ = [str(ROOT / "score")]
        sys.modules["score"] = score_pkg

        std = types.ModuleType("score.std_provider")

        class STDScoreDataProvider:
            def __init__(self, weights, config, connection, online=False):
                self.connection = connection
                self.online = online

        std.STDScoreDataProvider = STDScoreDataProvider
        sys.modules["score.std_provider"] = std

        data_pkg = types.ModuleType("data")
        data_pkg.__path__ = [str(ROOT / "data")]
        sys.modules["data"] = data_pkg

        repo = types.ModuleType("data.repository")
        repo.index_calls = []
        repo.create_index = lambda conn, name, table, cols: repo.index_calls.append((name, table))
        sys.modules["data.repository"] = repo

        model = types.ModuleType("data.model")

        class Score:
            GAME_MODE = "game_mode"
            IS_EZ = "is_ez"
            IS_FL = "is_fl"
            IS_HT = "is_ht"
            TABLE_NAME = "Score"
            USER_ID = "user_id"
            BEATMAP_ID = "beatmap_id"
            PP = "pp"
            IS_DT = "is_dt"
            IS_HR = "is_hr"
            IS_HD = "is_hd"

        model.Score = Score
        model.NetworkConfig = object
        model.ScoreModelWeight = object
        sys.modules["data.model"] = model

    def tearDown(self):
        for key in list(sys.modules):
            if key not in self._saved:
                del sys.modules[key]

    def test_import_and_temp_tables_filter_mode_and_mods(self):
        spec = importlib.util.spec_from_file_location(
            "score.taiko_provider", ROOT / "score" / "taiko_provider.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["score.taiko_provider"] = module
        spec.loader.exec_module(module)
        provider_cls = module.TaikoScoreDataProvider

        conn = sqlite3.connect(":memory:")
        conn.execute(
            "CREATE TABLE Score (user_id INT, beatmap_id INT, pp REAL, is_dt INT, is_hr INT, "
            "is_hd INT, is_ez INT, is_fl INT, is_ht INT, game_mode TEXT)"
        )
        conn.executemany(
            "INSERT INTO Score VALUES (?,?,?,?,?,?,?,?,?,?)",
            [
                (1, 10, 100.0, 0, 0, 0, 0, 0, 0, "taiko"),  # keep
                (2, 10, 80.0, 0, 0, 0, 0, 0, 0, "osu"),      # wrong mode
                (3, 11, 90.0, 0, 0, 0, 1, 0, 0, "taiko"),    # EZ
                (4, 12, 70.0, 0, 0, 0, 0, 1, 0, "taiko"),    # FL
                (5, 13, 60.0, 0, 0, 0, 0, 0, 1, "taiko"),    # HT
                (6, 14, 110.0, 1, 0, 0, 0, 0, 0, "taiko"),   # DT keep
            ],
        )
        provider_cls(None, None, conn, online=False)
        kept = sorted(row[0] for row in conn.execute("SELECT user_id FROM Score_b"))
        self.assertEqual(kept, [1, 6])
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM Score_u").fetchone()[0], 2)
        self.assertEqual(
            sorted(name for name, _ in sys.modules["data.repository"].index_calls),
            ["score_b_beatmap", "score_u_user"],
        )


class TaikoConfigTest(unittest.TestCase):
    def test_config(self):
        cfg = json.loads((ROOT / "config" / "taiko.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["game_mode"], "taiko")
        self.assertGreater(cfg["embedding_size"], 0)
        self.assertTrue(cfg["ball_tree_path"].startswith("result/"))


class PerformanceSettingsTest(unittest.TestCase):
    def test_repository_connection_pragmas(self):
        saved = sys.modules.get("numpy")
        sys.modules["numpy"] = types.ModuleType("numpy")
        try:
            spec = importlib.util.spec_from_file_location(
                "taiko_repository_under_test", ROOT / "data" / "repository.py"
            )
            repo = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(repo)
            with tempfile.TemporaryDirectory() as tmp:
                conn = repo.get_connection(result_path=tmp)
                try:
                    pragma = lambda name: conn.execute(f"PRAGMA {name}").fetchone()[0]
                    self.assertEqual(pragma("journal_mode").lower(), "wal")
                    self.assertEqual(pragma("synchronous"), 1)  # NORMAL
                    self.assertEqual(pragma("temp_store"), 2)  # MEMORY
                    self.assertEqual(pragma("cache_size"), -65536)
                    self.assertEqual(pragma("busy_timeout"), 30000)
                finally:
                    conn.close()
        finally:
            if saved is None:
                sys.modules.pop("numpy", None)
            else:
                sys.modules["numpy"] = saved

    def test_training_cache_enabled_for_user_and_beatmap(self):
        source = (ROOT / "train_score_als_db.py").read_text(encoding="utf-8")
        self.assertIn("cache.clear()", source)
        self.assertIn("if cachable and key in cache:", source)
        lines = [line.strip() for line in source.splitlines()]
        self.assertEqual(sum(line.endswith("cachable=True)") for line in lines), 2)
        self.assertEqual(sum(line.endswith("cachable=False)") for line in lines), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
