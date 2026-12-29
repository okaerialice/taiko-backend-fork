# taiko 分支说明（实验性 fork）

本仓库是 [`AlphaOSU/AlphaOSU`](https://github.com/AlphaOSU/AlphaOSU) 的个人 fork，实验性加入 **osu!taiko** 支持。

> **状态：小样本已跑通，全量规模尚未验证。** 代码路径已补齐并通过静态/契约检查，且已用真实凭据 + `osu-tools` + 小样本（150 用户 / 1752 谱面 / 10249 成绩）跑通完整 `pipeline.py` 训练与推荐；但**模型在该样本量下尚未收敛**，推荐结果不具参考价值，全量规模也未跑过。请勿用于生产或对外服务。
>
> **许可提醒**：上游仓库未附带 License，本 fork 仅作个人研究备查，不授予任何再分发许可。

## 改动范围

新增：

- `config/taiko.json`：taiko 模式配置（`game_mode: "taiko"`、embedding 尺寸、ball-tree 路径等）
- `score/taiko_provider.py`：`TaikoScoreDataProvider`，在构建 ALS 临时表 `Score_b` / `Score_u` 时只保留 `game_mode='taiko'` 且排除 `EZ / FL / HT` 的成绩
- `recommend/taiko_pp_ruleset.py`：`TaikoPP(STDPP)`，使用与 std 相同的 Mod bitmask（`TAIKO_MODS`），复用归一化 PP 比值模型

修改：

- `data_fetcher.py`：`fetch_std` / `fetch_taiko` 合并为 `fetch_mode(game_mode, mode_int, ...)`（保留原函数为薄封装），支持 `countries` / `max_page` / `max_best_users` / `max_maps` / `skip_attributes` 小样本参数；`ensure_beatmap_attributes` 支持 `mode="taiko"` 并改为适配新版 osu-tools CLI（按 `TAIKO_MODS` / `STD_MODS` 逐组合调用 `simulate <mode> <file> [-m MOD ...] -j`，解析单个 JSON 对象；兼容 DB 中的 JSON 字符串入参；回填循环单图失败不再中断整批）；`parse_beatmap_data` / 后处理兼容 taiko；回填 Mod 属性时只查询 taiko 谱面；排行榜请求在 `variant` 为空时不再发送该参数（否则 API 返回 422）
- `data/data_process.py`：Mod embedding 初始化与 beatmap embedding 分支兼容 taiko
- `osu_utils.py`：新增 `TAIKO_MODS`；`get_user_bp` 兼容 taiko
- `pipeline.py` / `recommender.py` / `train_score_als_db.py` / `score/__init__.py` / `recommend/__init__.py`：接入 taiko 分支；`pipeline.py` 的 deploy 阶段在 `VACUUM` 后执行 `PRAGMA wal_checkpoint(TRUNCATE)`，移动/重命名数据库文件前调用 `repository.close_all_connections()`，以适配 Windows（打开的 SQLite 连接会令 `shutil.move(data.db → data_deploy.db)` 报 WinError 32；Python 3.13 的 sqlite3 语句缓存形成引用环，连接不能只靠作用域释放）
- `data/repository.py`：登记 `get_connection()` 打开的所有连接，新增 `close_all_connections()`
- 命名清理：`data_fetcher.post_process_db_std` 重命名为 `post_process_db_common`（osu 与 taiko 共用）；`recommend/std_pp_ruleset.py` 的 `[Rank-std]` / `[Recall-std]` 计时标签改为通用的 `[Rank]` / `[Recall]`（`TaikoPP` 复用同一实现）；`osu_utils.TAIKO_MODS = dict(STD_MODS)` 不再重复定义 Mod 表
- `score/std_provider.py`：`provide_user_data` 的在线分支（`online=True`，读整张 `Score` 表）补充 `game_mode` 过滤，避免混入同一用户其他模式的成绩；离线分支读按模式过滤好的 `Score_u` 临时表，不受影响

## 模型口径说明

- **PP 预测**：`STDPP` 并不套用 osu!std 的 PP 公式，而是用 ALS 嵌入预测「相对 Modded 最大 PP 的归一化比值」，`pred_pp = ratio × max_pp`；`max_pp` 来自 `osu-tools simulate <mode>` 对每个 Mod 组合的模拟结果（存储在 `Beatmap.MOD_MAX_PP`）。因此 `TaikoPP` 继承 `STDPP` 是当前架构下的预期做法。
- **Mod 组合**：`ensure_beatmap_attributes` 按 `TAIKO_MODS` 的 8 个 Mod 组合（NM / HD / HR / DT / HDHR / HDDT / HRDT / HDHRDT）逐个调用 `simulate <mode> <file> [-m MOD ...] -j`，每次调用只算一个组合并返回单个 camelCase JSON 对象。**已用真实 osu-tools 验证**（ppy/osu-tools master `d75057e`，osu.Game 2026.1203.0，.NET 10）：8 个键齐全，NM 星数与 osu! API 的 `star` 差 ≤ 5e-5。注意旧版 osu-tools 的 `-p` + 一次 `-m DT -m HD -m HR` 枚举全部组合的用法在当前 master 已不支持，本仓库的调用已改为循环方式。
- **通过率核**：`train_pass_kernel` 的邻居 SQL 已按 `config.game_mode` 过滤，taiko 可直接复用。`n_neighbors` 上限为 150，经 `train_utils.resolve_n_neighbors(n_samples, requested=150)` 自适应收缩到 `min(150, 用户数)`（`train_utils.py` 为纯标准库模块，已纳入契约测试；`estimate_pass_probability` 的三分位去距离索引也对少于 4 邻居的情况做了夹取保护）。
- **Mod 训练抽样与 recall 健壮性（1000 人实验后修订）**：上游 `provide_mod_data` 固定 `score_id % 30 == epoch` 抽 1/30 样本，对稀有 Mod 组合（如 taiko `HD+HR+DT` 池仅约 250 条，1/30 抽样只剩 ~5 条 < `embedding_size` 下限）会导致该 Mod 永远返回 `None` 不训练。现由 `train_utils.mod_sampling_clause` 自适应：当 Mod 成绩池 `< 30 × embedding_size`（默认 600）时取消取模抽样、直接使用该 Mod 全量成绩，常见大 Mod 池维持原 1/30 抽样不变。同时 `recommend/std_pp_ruleset.py` 的 recall 后处理增加 `mod_int` 键存在性检查，部分属性回填（如只补了 `--scope scored`）时缺失该 Mod 属性的候选图会被安全跳过而不是抛 `KeyError`。

## 运行前置

1. 安装 Python 依赖：

```bash
pip install -r requirements.txt
```

2. 安装与当前 [ppy/osu-tools](https://github.com/ppy/osu-tools/) master 匹配的 .NET SDK（当前 master 目标框架为 `net10.0`；旧版本曾用 .NET 6），clone 后 `dotnet build PerformanceCalculator/PerformanceCalculator.csproj -c Release`；在 `data/secret.json` 的 `osu_tools_command` 中直接指向编译产物以获得最快启动：`["dotnet", "<path>/PerformanceCalculator/bin/Release/net10.0/PerformanceCalculator.dll"]`（参照 `data/secret.json.example`）。

3. 准备 `data/secret.json`（从 `data/secret.json.example` 复制并填写 osu! OAuth 应用信息）；**该文件与 `result/` 下的数据库均已被 `.gitignore` 忽略，切勿提交**。上游说明提到拉取 DT/HT/国家榜可能需要 osu! supporter 账号。

4. 运行完整流程（注意需要传入配置路径）：

```bash
python pipeline.py config/taiko.json
```

## 最小检查（无需安装依赖）

```bash
python -m py_compile data_fetcher.py score/taiko_provider.py recommend/taiko_pp_ruleset.py
python tests/test_taiko_contract.py
```

`tests/test_taiko_contract.py` 用标准库与内存 SQLite 覆盖（15 项全部通过）：

- `fetch_taiko()` 初始化数据库连接时四个 `create` 调用都在 `with` 块内，且回填星数时按 `game_mode='taiko'` 过滤
- `TaikoScoreDataProvider` 可正常导入，并将 osu / EZ / FL / HT 成绩排除、仅保留 taiko 成绩
- `ensure_beatmap_attributes` 按新版 osu-tools CLI 对 8 个 Mod 组合逐个调用 `simulate ... -j`（单组合、无 `-p`、临时文件清理、完整缓存跳过、部分缓存只补缺失、单对象/旧列表 JSON 解析）
- `close_all_connections()` 会显式关闭所有连接，且 `pipeline.py` 在重命名数据库文件前先调用它
- `config/taiko.json` 的 `game_mode` 与关键字段

## 真实数据测试（需要训练产物与依赖）

```bash
pip install -r requirements.txt          # numpy / pandas / scipy / scikit-learn
python tests/test_taiko_real_data.py     # 需要 result/data_deploy.db（或 data.db）与 result/ball-tree-taiko.pkl
```

`tests/test_taiko_real_data.py`（7 项，在部署库的临时副本上运行、不修改产物；缺少依赖或产物时整类自动跳过）覆盖：

- PP 预测：`map_osu_pp` 往返误差 < 1.0；`predict_score` 召回查询返回有限分数；`predict_score_std` 返回有限估计（若 mod alpha 尚未训练则按约定返回 None）
- 通过率核：`estimate_pass_probability` 的输出长度、`[0,1]` 范围与有限性（NM / HR 两种过滤）
- 推荐排序：`user_bp` 非空；`recall`（NM 与 DT）候选非空且列齐全；`rank` 输出 `pp_gain_expect` 非负且降序、`break_prob`/`pass_prob` ∈ [0,1]
- `similarity_tree`：150 个邻居、最近邻为本人（距离 0）、距离升序
- 在线单人路径：`TaikoScoreDataProvider(online=True).provide_user_data` 取到有效样本，`train_personal_embedding_online` 成功更新嵌入与邻居

## 并发属性回填工具（`tools/`）

`fetch_mode` 内置的属性回填是单线程、每图 8 次 osu-tools 调用，全量样本会很慢；`tools/` 下提供两个纯标准库脚本做并发回填，并通过可续跑的 JSONL 记录进度：

```bash
# 1) 并发下载 .osu + 跑 simulate：--scope scored 只算 Score 里出现的 (谱面, Mod) 对；--scope all 算每张图全部 8 个组合
python tools/fill_mod_attributes.py --scope scored --jobs 16
python tools/fill_mod_attributes.py --scope all --jobs 20          # 全量约 1752 图 x 8 ≈ 14016 次模拟

# 2) 把结果写回 Beatmap.MOD_STAR / Beatmap.MOD_MAX_PP
python tools/apply_mod_attributes.py
```

- 默认 `--db result/data.db`、`--results result/mod_attributes.jsonl`、`--cache-dir result/cache/maps`；可用 `--limit N` 做小批量测试
- osu-tools 命令优先级：`--dotnet` / `--calculator` 显式传入 → `data/secret.json` 的 `osu_tools_command`（`[dotnet, PerformanceCalculator.dll]` 形式）
- 中断后重跑会自动跳过 JSONL 里已有的 `(bid, mod)`；`simulate` 失败会重试一次并计入失败数（退出码 1）；`apply_mod_attributes.py` 会统计 complete(8) / partial / missing 并在结束前打印样例校验值

### 扩样本实验脚本（`tools/`，仓库内自包含）

原先散落在工作区根目录的临时脚本已整理为仓库内 `tools/` 版本（全部按 `__file__` 定位仓库根，不含任何机器绝对路径，也不硬编码凭据路径；凭据优先读 `OSU_CLIENT_ID` / `OSU_CLIENT_SECRET` 环境变量，否则读 git-ignored 的 `data/secret.json`）：

- `tools/scale_runtime.py`：公共运行时。安装**非交互式 client-credentials token 管理器**（自动在过期前刷新并原子写 `auth.json`，避免 `data/api.py` 在无 `refresh_token` 时调用 `input()` 挂死后台任务），并将 `REQUEST_MIN_INTERVAL` 调为默认 `0.35s`（上游默认 1s）。
- `tools/fetch_taiko_scale.py`：有界样本抓取（默认 `skip_attributes=True`，不在抓取主循环里串行跑 osu-tools）。示例：
  ```bash
  python tools/fetch_taiko_scale.py --target-users 1000 --max-maps 10 --interval 0.35
  ```
  （排行榜每页 50 人，`max_page` 为上界页码、默认按 `ceil(target_users/50)+1` 自动计算；抓完用并发 `tools/fill_mod_attributes.py` + `tools/apply_mod_attributes.py` 回填属性。）
- `tools/run_pipeline_scale.py`：用 `runpy` 原样执行 `pipeline.py` 的训练 / kNN / FTS / VACUUM / deploy 步骤（默认 `--skip-fetch` 把 `fetch_taiko` 替换为 no-op，避免重复抓取和慢速串行属性回填；传 `--fetch` 则走有界抓取）。开跑前自动做 **`MOD_MAX_PP` 覆盖校验与修复**（补齐 `Score` 非 EZ/FL/HT 样本里每个 `(谱面, Mod)` 键，防 `provide_user_data` 抛 `KeyError`），结束后校验部署库嵌入行数与文件更新时间，若上游 `pipeline.py` 吞掉异常未产出新部署库则返回非零退出码。
- `tools/run_recommender_smoke.py`：在 `data_deploy.db` 的**临时副本**上做推理冒烟与收敛报告（不改动真实产物）：输出 `ModEmbedding` 各 Mod 的 `alpha` 与嵌入范数、不同段位用户的 `base_star_median` 与 NM/DT/HD/HR 推荐 Top20 的平均星数 / 破纪录率 / 通过率、以及 `predict_score_std` 是否仍返回 `None`。

## 命令行运行推荐报告（`recommender.py`）

```bash
python recommender.py taiko 165027     # 生成 report/taiko/<用户名>_bp.xlsx / _recommend.xlsx / similar users.xlsx
python recommender.py osu 12345        # 原 std 报告（report/std/）
python recommender.py mania 12345      # mania 报告；兼容旧写法 `python recommender.py 12345`
```

- `test_taiko()` 遍历 `TAIKO_MODS` 的 8 个 Mod 组合做 `recall → rank`，打印 NM 前 5 推荐，并保存 `similarity` 与 `similarity_tree` 对比表
- `save_excel()` 已改为 pandas 3 兼容写法（`with pd.ExcelWriter(...)`、不再调用已移除的 `writer.save()`，自动创建输出目录、空表安全处理）
- `test_std()` / `test_mania()` / `test_taiko()` 均支持传入 uid；`predict()` 在用户无成绩/无候选时给出提示而不是抛异常

## 在线训练路径（`online=True`）评估

- `update_single_user(connection, config, user_id/user_name)` 走的是：抓单个用户资料 → `fetch_best_performance_for_user_online`（`fetch_best_performance_for_user` + `parse_beatmap_data(mode=config.game_mode)`，新谱面会调用 `ensure_beatmap_attributes`）→ `post_process_db_common` → `train_personal_embedding_online`
- **taiko 兼容性已实测**：`TaikoScoreDataProvider(online=True)` 可正常构造（跳过临时表），`provide_user_data` 在线分支按 `Beatmap.MOD_MAX_PP` 懒加载 max PP 并返回有效训练样本；`train_personal_embedding_online` 能训练单人嵌入并用 `ball-tree-taiko.pkl` 更新邻居（见真实数据测试最后一项）
- **联网实测已通过（2026-12-28）**：在 `data_deploy.db` 临时副本上用 `auth.json`（client-credentials token 即可访问公开端点）调用 `update_single_user(conn, config, user_id=165027)`：2.0 秒返回 `(True, 165027)`，用户/100 条成绩入库，在线重新训练的单人嵌入与邻居写入 `UserEmbedding`（该用户 Top100 的 100 张谱面都已在库中，未触发新谱面属性回填）
- 注意点：
  - 在线分支读整张 `Score` 表，已补 `game_mode` 过滤（离线分支走模式过滤后的临时表）
  - 用户 Top100 里若有库里没有的新谱面，会逐张串行调用 8 次 osu-tools（每张约 8–15 秒），首次更新用户时会偏慢；`parse_beatmap_data` 已有单图异常兜底
  - `result/ball-tree-taiko.pkl` 不存在时回退到暴力近邻（会打印 WARNING）
  - 若后续要支持用户私有数据/写操作，才需要真正的用户 OAuth 授权流程；目前公开读取用 client-credentials token 即可

## 性能改动

- `data/repository.py::get_connection()`：启用 SQLite `WAL`、`synchronous=NORMAL`、`temp_store=MEMORY`、64 MiB 页缓存与 30s `busy_timeout`
- `data_fetcher.fetch_std` / `fetch_taiko`：回填 Mod 属性时每 50 条提交一次，末尾补提交
- `train_score_als_db.train_score_by_als()`：user / beatmap 训练样本启用跨 epoch 缓存（每轮训练开始 `cache.clear()`；`cachable=False` 的 mod 训练不读缓存，避免键冲突）

## 已知待办

- [x] 安装依赖与 `osu-tools`，用真实凭据 + 小样本跑通一次 `pipeline.py config/taiko.json`（2026-12-28：小样本 150 用户 / 1752 谱面 / 10249 成绩，8.1 秒走完 backup → fetch → ALS → 计数 → kNN → FTS4 → VACUUM → 部署，产物 `result/data_deploy.db` 与 `result/ball-tree-taiko.pkl` 校验完整；全量规模未跑）
- [x] 实测确认 `osu-tools simulate taiko` 的返回结构、8 个 Mod 组合键与 `max_pp` 数值（2026-12-28：真实 osu-tools 与 API star 差 ≤ 5e-5，2513 个组合全部计算成功）
- [x] 补真实数据单测（PP 预测、通过率核、推荐排序）（2026-12-28：`tests/test_taiko_real_data.py` 7 项全通过）
- [x] 清理 std 命名（`post_process_db_std` → `post_process_db_common`、日志 `[Rank-std]` → `[Rank]`、`TAIKO_MODS = dict(STD_MODS)`）
- [x] 评估 `STDScoreDataProvider` 在线训练路径（`online=True`）与 taiko 的兼容性（2026-12-28：在线 provider + `train_personal_embedding_online` 在样本库实测通过，详见上文；同时补了在线分支的 `game_mode` 过滤）
- [ ] 在更大样本上复跑 pipeline，验证训练收敛与推荐质量（当前 150 用户样本下 `r2_adj` 被统计下限过滤 → 第 2 轮即早停、mod 嵌入未训练、`predict_score_std` 因 mod alpha=0 返回 None）
