#!/usr/bin/env python3
"""Dependency-free contract tests for the experimental osu!taiko fork.

Run from the repository root:
    python tests/test_taiko_contract.py
"""
import ast
import importlib.util
import json
import os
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

    def test_close_all_connections_and_deploy_order(self):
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
                self.assertIn(conn, repo._OPEN_CONNECTIONS)
                repo.close_all_connections()
                self.assertEqual(repo._OPEN_CONNECTIONS, [])
                with self.assertRaises(sqlite3.ProgrammingError):
                    conn.execute("SELECT 1")
            source = (ROOT / "pipeline.py").read_text(encoding="utf-8")
            deploy_block = source[source.index('register_log_output("deploy")'):]
            self.assertIn("PRAGMA wal_checkpoint(TRUNCATE)", deploy_block)
            self.assertIn("repository.close_all_connections()", deploy_block)
            self.assertLess(
                deploy_block.index("repository.close_all_connections()"),
                deploy_block.index("shutil.move(training_db_file, deploy_db_file)"),
                "connections must be closed before the database files are renamed",
            )
        finally:
            if saved is None:
                sys.modules.pop("numpy", None)
            else:
                sys.modules["numpy"] = saved


class EnsureBeatmapAttributesTest(unittest.TestCase):
    """ensure_beatmap_attributes must drive the current osu-tools CLI.

    Current ppy/osu-tools master accepts one mod combination per invocation
    (`simulate <mode> <file> [-m MOD ...] -j`) and prints a single JSON object,
    while the old code called it once with `-m DT -m HD -m HR -p` and expected
    a list of all combinations.
    """

    TAIKO_MODS = {
        "0": ["NM"], "8": ["HD"], "16": ["HR"], "64": ["DT"],
        "24": ["HD", "HR"], "72": ["HD", "DT"], "80": ["HR", "DT"],
        "88": ["HR", "HD", "DT"],
    }

    def setUp(self):
        self._saved = dict(sys.modules)
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        self.simulate_calls = []
        self.downloads = []
        simulate_calls = self.simulate_calls
        downloads = self.downloads

        sys.modules["requests"] = types.ModuleType("requests")

        tqdm_mod = types.ModuleType("tqdm")
        tqdm_mod.tqdm = lambda *a, **k: None
        sys.modules["tqdm"] = tqdm_mod

        dateutil_pkg = types.ModuleType("dateutil")
        dateutil_parser = types.ModuleType("dateutil.parser")
        dateutil_parser.parser = types.SimpleNamespace(parse=lambda s: None)
        dateutil_pkg.parser = dateutil_parser
        sys.modules["dateutil"] = dateutil_pkg
        sys.modules["dateutil.parser"] = dateutil_parser

        osu_utils_mod = types.ModuleType("osu_utils")
        osu_utils_mod.TAIKO_MODS = {k: list(v) for k, v in self.TAIKO_MODS.items()}
        osu_utils_mod.STD_MODS = {k: list(v) for k, v in self.TAIKO_MODS.items()}
        osu_utils_mod.mods_to_db_key = lambda mods: str(sum({"NM": 0, "HD": 8, "HR": 16, "DT": 64}.get(m, 0) for m in mods))
        osu_utils_mod.invoke_osu_tools = lambda *a, **k: 0.0
        sys.modules["osu_utils"] = osu_utils_mod

        als_mod = types.ModuleType("train_score_als_db")
        als_mod.train_personal_embedding_online = lambda *a, **k: None
        sys.modules["train_score_als_db"] = als_mod

        data_pkg = types.ModuleType("data")
        data_pkg.__path__ = [str(ROOT / "data")]
        api_mod = types.ModuleType("data.api")
        api_mod.OSU_WEBSITE = "https://osu.ppy.sh/"
        api_mod.recent_request = ""

        def get_secret_value(key, default=None):
            return {
                "osu_website": "https://osu.ppy.sh/",
                "osu_tools_command": ["dotnet", "PerformanceCalculator.dll"],
            }.get(key, default)

        def request_api(path, method, base, json=True):
            downloads.append((path, method, base))
            return types.SimpleNamespace(content=b"osu file format v14\n")

        api_mod.get_secret_value = get_secret_value
        api_mod.request_api = request_api
        data_pkg.api = api_mod
        sys.modules["data"] = data_pkg
        sys.modules["data.api"] = api_mod

        model_mod = types.ModuleType("data.model")
        model_mod.os = os
        model_mod.sqlite3 = sqlite3
        model_mod.json = json
        model_mod.NetworkConfig = type("NetworkConfig", (), {})
        sys.modules["data.model"] = model_mod

        spec = importlib.util.spec_from_file_location("data_fetcher_under_test", ROOT / "data_fetcher.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.mod = module

        class FakeSubprocess:
            def check_output(inner, cmd):
                simulate_calls.append(list(cmd))
                mods = []
                idx = 0
                while idx < len(cmd):
                    if cmd[idx] == "-m":
                        mods.append(cmd[idx + 1])
                        idx += 2
                    else:
                        idx += 1
                payload = {
                    "score": {"mods": [{"acronym": m} for m in mods]},
                    "performance_attributes": {"pp": 100.0 + 10 * len(mods)},
                    "difficulty_attributes": {"star_rating": 4.0 + len(mods)},
                }
                return json.dumps(payload).encode("utf-8")

        module.subprocess = FakeSubprocess()

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()
        for key in list(sys.modules):
            if key not in self._saved:
                del sys.modules[key]
        for key, value in self._saved.items():
            if sys.modules.get(key) is not value:
                sys.modules[key] = value

    def test_one_simulate_call_per_mod_combination(self):
        stars, max_pp = self.mod.ensure_beatmap_attributes(28306, "{}", "{}", "taiko")

        self.assertEqual(len(self.downloads), 1)
        self.assertEqual(self.downloads[0][0], "osu/28306")
        self.assertEqual(len(self.simulate_calls), 8)

        expected_mods = {
            "0": [], "8": ["HD"], "16": ["HR"], "64": ["DT"],
            "24": ["HD", "HR"], "72": ["HD", "DT"], "80": ["HR", "DT"],
            "88": ["HR", "HD", "DT"],
        }
        for cmd in self.simulate_calls:
            self.assertEqual(cmd[:2], ["dotnet", "PerformanceCalculator.dll"])
            self.assertEqual(cmd[2:4], ["simulate", "taiko"])
            self.assertTrue(cmd[4].endswith("28306.osu"))
            self.assertNotIn("-p", cmd)
            self.assertEqual(cmd[-1], "-j")
            mods = [cmd[i + 1] for i, token in enumerate(cmd) if token == "-m"]
            # every invocation must be a single mod combination, not the union of all mods
            self.assertIn(mods, list(expected_mods.values()))

        self.assertEqual(set(stars.keys()), set(expected_mods.keys()))
        self.assertEqual(set(max_pp.keys()), set(expected_mods.keys()))
        self.assertEqual(stars["0"], 4.0)
        self.assertEqual(stars["88"], 7.0)
        self.assertEqual(max_pp["0"], 100.0)
        self.assertEqual(max_pp["64"], 110.0)
        self.assertEqual(max_pp["88"], 130.0)
        # temporary .osu file must be cleaned up
        self.assertFalse(os.path.exists(os.path.join("result", "cache", "28306.osu")))

    def test_complete_cache_skips_download_and_simulate(self):
        stars = {k: 4.0 for k in self.TAIKO_MODS}
        max_pp = {k: 100.0 for k in self.TAIKO_MODS}
        stars_out, pp_out = self.mod.ensure_beatmap_attributes(
            1, json.dumps(stars), json.dumps(max_pp), "osu")
        self.assertEqual(stars_out, stars)
        self.assertEqual(pp_out, max_pp)
        self.assertEqual(self.downloads, [])
        self.assertEqual(self.simulate_calls, [])

    def test_partial_cache_only_fills_missing_combinations(self):
        stars = {"0": 4.0, "64": 4.0}
        max_pp = {"0": 100.0, "64": 100.0}
        stars_out, pp_out = self.mod.ensure_beatmap_attributes(2, stars, max_pp, "taiko")
        self.assertEqual(len(self.simulate_calls), 6)
        self.assertEqual(len(stars_out), 8)
        self.assertEqual(len(pp_out), 8)

    def test_parse_accepts_single_object_and_legacy_list(self):
        self.assertEqual(self.mod._parse_osu_tools_json(b'{"a": 1}'), {"a": 1})
        self.assertEqual(self.mod._parse_osu_tools_json(b'[{"a": 1}]'), {"a": 1})
        self.assertEqual(self.mod._parse_osu_tools_json('warning\n{"a": 2}'), {"a": 2})


class NearestNeighborsContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("train_utils", ROOT / "train_utils.py")
        cls.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.mod)

    def test_resolve_n_neighbors_small_and_large_samples(self):
        f = self.mod.resolve_n_neighbors
        self.assertEqual(f(1000), 150)
        self.assertEqual(f(150), 150)
        self.assertEqual(f(149), 149)
        self.assertEqual(f(30), 30)
        self.assertEqual(f(1), 1)
        self.assertEqual(f(50, requested=20), 20)
        with self.assertRaises(ValueError):
            f(0)
        with self.assertRaises(ValueError):
            f(10, requested=0)

    def test_pass_kernel_guards_missing_neighbor_row(self):
        src = (ROOT / "train_pass_kernel.py").read_text(encoding="utf-8")
        self.assertIn("if not row or row[0] is None:", src)
        self.assertIn("np.zeros(len(beatmap_ids)", src)

    def test_pass_kernel_uses_adaptive_neighbors(self):
        src = (ROOT / "train_pass_kernel.py").read_text(encoding="utf-8")
        self.assertIn("resolve_n_neighbors(", src)
        self.assertNotIn("NearestNeighbors(n_neighbors=150", src)

    def test_mod_sampling_clause_avoids_starving_rare_mods(self):
        f = self.mod.mod_sampling_clause
        # Rare mod pool (< 30 * 20 = 600 scores): no modulo subsampling -> all rows kept
        self.assertEqual(f(254, 2), ("", []))
        self.assertEqual(f(599, 3), ("", []))
        # Common mod pool: 1/30 subsample preserved with parameterized epoch
        sql_frag, params = f(32774, 2)
        self.assertEqual(params, [2])
        self.assertIn("% 30", sql_frag)
        self.assertEqual(f(600, 3), ("AND score_id % 30 == ?", [3]))
        self.assertEqual(f(100, 1, stride=1), ("", []))

    def test_mod_provider_and_recall_guards(self):
        prov_src = (ROOT / "score" / "std_provider.py").read_text(encoding="utf-8")
        self.assertIn("mod_sampling_clause(", prov_src)
        self.assertNotIn("% 30 == {epoch}\"", prov_src)
        recall_src = (ROOT / "recommend" / "std_pp_ruleset.py").read_text(encoding="utf-8")
        self.assertIn("if mod_int not in max_pp_dict or mod_int not in star_dict:", recall_src)


class ScaleToolsContractTest(unittest.TestCase):
    def test_tools_exist_and_have_no_hardcoded_machine_paths(self):
        for name in ("scale_runtime.py", "fetch_taiko_scale.py", "run_pipeline_scale.py", "run_recommender_smoke.py"):
            path = ROOT / "tools" / name
            self.assertTrue(path.is_file(), f"missing {path}")
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("C:/Users/", text)
            self.assertNotIn("D:/", text)
            compile(text, str(path), "exec")


if __name__ == "__main__":
    unittest.main(verbosity=2)
