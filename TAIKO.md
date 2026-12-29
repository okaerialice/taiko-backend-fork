# taiko 分支说明（实验性 fork）

本仓库是 [`AlphaOSU/AlphaOSU`](https://github.com/AlphaOSU/AlphaOSU) 的个人 fork，实验性加入 **osu!taiko** 支持。

> **状态：1000 用户规模下 ALS 已验证收敛、8/8 Mod 嵌入全部训练完成，推荐具备基本个性化；全量（数万用户）规模未跑，候选池广度与排序口径仍需打磨。** 详见下文「1000 用户规模实验结论（2026-12-29）」。请勿用于生产或对外服务。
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

`tests/test_taiko_contract.py` 用标准库与内存 SQLite 覆盖（21 项全部通过）：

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
- `tools/fetch_taiko_stratified.py`：按**实际 PP 分桶**的多国排行榜分层抽样抓取（osu! 全球榜只开前 1 万名，故从全球榜 + 12 个国家榜收集候选，按 PP 档位 + 国家多样性抽样，支持 `--exclude-uids` 留出未见过的冷启动测试账号、`--resume` 断点续抓、`--dry-run` 只看抽样计划）。抓完调 `data_fetcher.post_process_db_common` 回填 `Score.game_mode` / `cs`。示例：
  ```bash
  python tools/fetch_taiko_stratified.py --dry-run
  python tools/fetch_taiko_stratified.py --interval 0.25
  ```
- `tools/check_taiko_coldstart.py`：在**临时副本**上做单人冷启动有效性验证（调用 `update_single_user` 后补齐该玩家新谱面的 Mod 属性，再输出 Top100 与有效谱面嵌入 α≠0 的重叠、BP 分布、NM/HD/HR/DT 推荐星数/预测 PP/通过率，可选 `--formula` 对照公式版站点）。不改动正式 `result/` 库。示例：
  ```bash
  python tools/check_taiko_coldstart.py --uid 18484921 --formula --json-out result/coldstart_18484921.json
  ```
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
- [x] 在更大样本（1000 用户）上复跑 pipeline，验证训练收敛与推荐质量（2026-12-29 完成，结论见下节；150 用户小样本下第 2 轮早停、Mod 未训练的问题在 1000 用户规模下消失）
- [ ] 改善候选池广度与排序质量（候选池目前来自前 1000 高玩 Top100，热门 farm 图集中度高；部分玩家 NM 预测低于其 BP 门槛导致 `pp_gain_expect=0`，未游玩图 `break_prob` 常为 1.0）

## 1000 用户规模实验结论（2026-12-29 实测）

环境：本机 Windows + Python 3.13 + `.NET 10` osu-tools；凭据来自本地 `data/secret.json`（client credentials）；使用仓库 `tools/` 脚本执行，未修改公开站点代码。

**样本与耗时**
- 抓取（`tools/fetch_taiko_scale.py --target-users 1000 --max-page 21 --max-maps 10 --interval 0.35`）：406 秒完成；库内 **1,000 个用户（953 人有成绩）、5,703 张谱面、95,110 条成绩**（其中非 EZ/FL/HT 可用于训练的谱面≥20 条门槛由 150 人时的 **121 张**增至 **999 张**）。
- 属性回填（`tools/fill_mod_attributes.py`）：共 45,624 个 `谱面×8 Mod` 组合，`result/mod_attributes.jsonl` 断点文件（累计 19,856 条旧结果）+ `.osu` 缓存复用，补算 **25,775 个组合仅 1,671 秒、fail=0**，写回 `Beatmap.MOD_STAR` / `MOD_MAX_PP` 后候选池 8 键齐全。
- 完整 `pipeline.py`（`tools/run_pipeline_scale.py`，`--skip-fetch` + 覆盖校验）：**173 秒**完成训练、kNN、FTS4、VACUUM 与部署；`result/data_deploy.db` 内 `UserEmbedding=1000`、`BeatmapEmbedding=5703`。原 150 人库备份在本地 `result/backup_150users/`（gitignored）。

**训练收敛指标**
- ALS 训练至第 **23 轮**后进入平台期并正常早停（对比 150 人时第 2 轮即早停）：user `r2_adj` 从 epoch 1 的 `0.2070` → epoch 2 `0.6642` → epoch 10 `0.8149` → epoch 20 `0.8385` → epoch 23 `0.8395`（MSE 约 `0.0342`）；beatmap `r2_adj` 稳定在 `~0.836`。
- **8/8 Mod 嵌入全部训练完成**（`ModEmbedding.mod_embedding_alpha` 均 > 0）：NM 7.33、HD 5.75、HR 7.56、DT 7.54、HDHR 5.00、HDDT 4.13、HRDT 11.85、HDHRDT 2.22，嵌入向量范数均非零。
- `predict_score_std` 不再返回 `None`：返回归一化预测比值与标准差（经 `map_osu_pp(..., real_to_train=False, max_pp)` 换算为 PP，例如某 796 PP 玩家某图预测比值 `0.751±0.185` 对应约 `626±1σ` 区间 PP）。
- 测试：21 项纯标准库契约测试 + 7 项真实数据测试 = **28 项全部通过**（`tools/run_recommender_smoke.py` 在部署库临时副本上 smoke `rc=0`）。

**为达到收敛所做的代码修正（均已入库）**
1. `train_pass_kernel.py` 固定 `n_neighbors=150` → `train_utils.resolve_n_neighbors` 自适应到用户数，且 `estimate_pass_probability` 的 3 分位索引对 `<4` 邻居做了保护。
2. `score/std_provider.py` `provide_mod_data` 固定 `score_id % 30`（1/30）抽样 → `train_utils.mod_sampling_clause`：当 Mod 成绩池 `< 600` 条时取消取模抽样直接用全量（否则 taiko `HD+HR+DT` 池 254 条抽样后只剩 5 条 < 20 门槛导致 `mod='88'` 永远不训练）；大 Mod 池抽样不变。
3. `recommend/std_pp_ruleset.py` recall 后处理对缺失目标 Mod 属性的候选图安全跳过（`KeyError` 防护）。另外注意：属性若只回填 `--scope scored`（仅玩家打过的组合）虽然训练够用，但**推理 recall 面向所有候选图查指定 Mod，正式出推荐前应跑 `--scope all` 补齐 8 键**（或依赖缺键跳过逻辑）。

**推荐质量：有真实个性化信号，但仍有明显局限（客观评估）**
- 个性化与通过率核有效：不同段位用户推荐分布明显不同。例如一名 BP 约 `1624 PP`、普通池星数中位 `10.38★` 的玩家，DT 推荐 Top5 在 `11.0–11.5★`、预测 PP `1537–1617`、`break_prob` `0.51–0.61`、`pass_prob` `0.72–0.77`（贴近期望的高收益刷分区间）；两名 BP `500–800 PP`、星数中位 `7.2–7.4★` 的玩家，推荐集中在约 `8.1–8.6★`、预测 PP `590–780`，`pass_prob` 在 `0.2–0.78` 间随难度拉开差距，不再是无意义的固定高星输出。
- 仍存在的局限：
  - **候选池来源偏差**：候选来自全球排行榜前 1000 玩家的 Top100（约 5,703 张谱面），热门 farm 图占比高，跨用户的 Top 推荐会反复出现同一批热门图（如 `4405958`、`4505714`）；对普通玩家推荐的 NM 星数（均值约 8.2–8.5★）仍略高于其普通池舒适星（7.2–7.4★）。
  - **部分列口径特性**：当模型预测分低于用户当前 BP100 门槛时，该谱面 `pp_gain_expect` 为 `0`（例如上述 1624 PP 强玩家的 NM 推荐预测仅 920–1068 PP，多数 `pp_gain_expect=0`）；未在该 Mod 下留下高成绩记录的谱面 `break_prob` 容易接近 `1.0`，实际筛选时更依赖 `pp_gain_expect` 与 `pass_prob` 共同判断。
  - 结论：**「模型在 ~1000 用户下能收敛并产出有意义推荐」已得到验证；「推荐质量达到可替代现有公式版/直接线上服务」尚未达到**，下一步若要继续这条线，优先扩充/分层抽样候选用户与谱面（不要只取排行榜顶端玩家）并审视排序与 break_prob 口径。

## 真实普通玩家冷启动测试（`villkiss520` / uid 18484921，2026-12-29）

在隔离临时副本库上（未改动正式 `result/` 产物）调用 `data_fetcher.update_single_user(conn, config, user_id=18484921)` 走在线单人更新路径（1.6–4.3 秒返回 `ok=True`）：

- **BP 分布与模型图池完全错位**：该玩家 Top1 PP `99.7`、Top100 中位 PP `54.7`、BP100 `39.0`、非变速 Top100 中位星数约 `2.34★`。
  - 与模型 `BeatmapEmbedding` 键的重叠仅 **1/100**，与 `alpha != 0` 的有效谱面嵌入重叠 **0/100**，与推理 recall 实际使用的「≥20 次游玩谱面」重叠 **0/100**。
  - 由于 `provide_user_data` 只用「在已训练 `BeatmapEmbedding` 中」的谱面成绩拟合个人嵌入，0 重叠导致**个人嵌入没有任何真实样本可拟合**，`UserEmbedding` 落回近似先验向量。
- **ML 推荐结果严重高估水平**：模型给出的 NM Top 推荐为 `7.3–8.1★`、预测 PP `309–417`（`pass_prob` 约 `0.26–0.31`），DT 推荐为 `8.4★`、预测 PP `436–488`——是其实际 BP1 的 3–5 倍；且不同 Mod 前列谱面高度雷同（只剩 Mod 偏置差异）。
- **对照主线公式版网站（`taiko-recommender`）同一玩家 API**：UI 默认口径（只看可达 + `gainExpect` 排序）Top 推荐为 `3.0–3.5★` 的复合 Mod 组合（如 HR+DT、HD+HR+DT），预测 PP `114–147`（紧贴其真实 BP1 `99.7` 上方），社区通过率 `33–43%`，单张预期 Top100 净收益 `+13 ~ +23.7` PP，明显更贴合玩家当前实力。

**结论补充与后续方向**：「1000 用户下 ALS 能收敛」成立的前提是抽样用户集中在全球排行榜顶端、共享同一批高分热门图。当前抽样方式（`fetch_user_ranking` 全球榜第 1–20 页 = 前 1000 名）会把图嵌入与候选池锁定在高星热门圈，导致圈外普通玩家冷启动重叠为 0、推荐失真。**若要继续 ML 线提升真实可用性，第一优先级是按排名/PP 分层抽样训练用户（覆盖多档段位而非只抓榜顶），让谱面嵌入与候选池覆盖 2★–8★ 区间**；其次才是调排序口径。

### 服务范围决定（2026-12-29 用户拍板）

**不再为中低段位玩家扩样本**（已取消按段位分层抽样扩样本实验；实测发现 osu! API v2 全球榜只开放前 10,000 名，即 PP ≥ 约 4,000 的玩家，想覆盖低段位需走国家榜或谱面榜抽样，成本与收益不划算）。

- **定位**：本 ML 模型**只面向高段位玩家**提供服务（与训练样本同圈层、Top100 与已训练图池有足够重叠的玩家）；对中低段位（如 `villkiss520` 这类普通池 2–3★ 玩家）预测会严重失真。
- **使用时必须提醒**：`recommender.py` CLI 在跑 taiko 报告时会主动打印高段位专属范围提示；任何后续接入此模型的界面或 API 也必须在界面/返回结果中附带「仅供高段位玩家参考」的提醒。公开站 `taiko-recommender` 也已加上对应的中英双语定位提醒。

## 分层抽样扩样本至 1000 PP 的实测结论（2026-12-29，否定结果）

按用户要求尝试把模型有效范围从高段位扩展到 **1000 PP**，用 `tools/fetch_taiko_stratified.py` 从全球榜 + 12 个国家榜按**实际 PP 分桶**新增 1,700 名用户（500–10000 PP 五档、国家多样性上限、排除 `villkiss520` 作独立冷启动验证），全部 Top100 抓取成功（0 失败）。库规模从 `1000 用户 / 5703 图 / 95110 成绩` 增至 **`2700 用户 / 28814 图 / 206886 成绩`**，≥20 条可训练成绩的谱面从 999 → 1,687 张，补算 29,585 对 Mod 属性（断点 75,216，覆盖检查 missing=0），ALS 第 15 轮收敛（user r2_adj ~0.745）、部署 `UserEmbedding=2700`、`BeatmapEmbedding=28814`、**8/8 Mod alpha > 0**、28 项测试全过。

**但 1000 PP 段位依然不可用，实测的一组硬指标：**

| 验证账号 | 与有效谱面嵌入（α≠0）重叠 | ML 推荐（Top5） | 对比 |
| --- | --- | --- | --- |
| `villkiss520`（1748 PP，未训练） | **0/100**（≥20 次游玩图 4/100） | HD 8.1★ / 582–612 PP、DT 8.5★ / 710 PP | 其真实 BP1 仅 **99.7 PP**；公式版推 3.1–3.5★ / 123–147 PP |
| `21572005`（1049 PP） | **0/70**（≥20 次游玩图 26/70） | NM 8.1★ / 407 PP、DT 8.5★ / 392 PP | 其真实 BP1 仅 **81.4 PP**（高估 5 倍） |
| `9335676`（1055 PP） | **0/90**（≥20 次游玩图 9/90） | NM 8.1★ / 409 PP、HD 8.1★ / 443 PP | 其真实 BP1 仅 **74.9 PP**（高估 5–6 倍） |
| `31148838`（原高段位回归） | **94/100** | DT 11.0–11.5★ / 1495–1653 PP，pass_prob 0.72–0.77 | 与扩样前一致，无退化 |

**决定性根因**：尽管加了 1,700 名中低段位用户和 23,111 张新图，`BeatmapEmbedding` 中 **`item_embedding_alpha != 0` 的谱面仍恰好是原来的 999 张，一张新增都没有**。中低段位玩家的 Top100 高度分散（23,111 张新图绝大多数只有零星几次游玩），单张图达不到 ALS 有效拟合门槛；1,687 张 ≥20 次游玩的谱面里只有 436 张低于 5★，且几乎没有新图学到非零 α。也就是说，**只增加中低段位用户数量不足以建立低星图嵌入**，必须与「大量玩家集中打同一批低星热门图」的图池密度配合。

**结论与后续建议**：
- 公开站继续以公式版为准——公式版直接从玩家自身 Top100 外推，对 1000 PP 及任意段位都立即可用（已在 `villkiss520` 上实测 3.1–3.5★ / 123–147 PP）。
- 本 ML fork 的适用范围维持「仅高段位玩家」，使用时必须提醒；不再为 1000 PP 继续扩用户样本。
- 若未来重新尝试低段位协作过滤，第一优先级不是加用户，而是**反向抽样**：先挑 500–1000 张 2–5★ 高热度 ranked 图，通过 beatmap leaderboard 抓取这些图上的大量玩家，让图池先集中、再让用户嵌入有共享图可学。
