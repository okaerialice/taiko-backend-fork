# AlphaOsu! — taiko 实验性 fork

> **个人实验性 fork**：本仓库在上游 AlphaOSU/AlphaOSU 基础上实验性加入 osu!taiko 支持
> （**150 用户小样本与 1000 用户规模均已跑通 pipeline；1000 用户下 ALS 已收敛、8/8 Mod 训练完成，推荐质量仍有候选池与排序口径局限，全量规模未跑**）。
> taiko 改动清单、运行方式与实验结论见 **[TAIKO.md](TAIKO.md)**。
> 上游仓库未附带 License，本 fork 仅作个人研究备查，**不授予任何再分发许可**。
>
> 上游项目作者：Keytoyze（原始实现）。上游最后提交于 2024-09-01，此后停更。

Using advanced machine learning technology to help you farm PP in [osu!](https://osu.ppy.sh/).

## Setup environment

- First, install the python requirements.

```bash
pip install -r requirements.txt
```

- Second, clone the project [osu-tools](https://github.com/ppy/osu-tools/) and setup the environment of osu-tools. You may need to install .NET 6.0 SDK.

- Finally, write a `data/secret.json` file. The content is like:

```json
{
  "oauth_url": "<oauth_url>",
  "client_id": "<client_id>",
  "client_secret": "<client_secret>",
  "redirect_uri": "<redirect_uri>",
  "scope": "public",
  "osu_website": "https://osu.ppy.sh/",
  "osu_tools_command": [
    "dotnet",
    "run",
    "--project",
    "<path to osu_tools>/PerformanceCalculator"
  ]
}
```

Please setup an osu oauth application to get `client_id`, `client_secret` and `redirect_uri`. You may need a osu! supporter account to fetch DT/HT/Country rankings.

## Run the whole pipeline

`pipeline.py` 最后一个参数为配置文件路径（需显式传入）：

```bash
python pipeline.py config/taiko.json
```

taiko 有界样本抓取 / 扩样本实验 / 推理冒烟脚本见 `tools/`（说明见 [TAIKO.md](TAIKO.md)「扩样本实验脚本」）。

## Struct

- fetch data: `data_fetcher.py`
- train the score model: `train_score_als_db.py`
- train the pass model: `train_pass_kernel.py`
- inference: `recommender.py`

## Tests

```bash
python tests/test_taiko_contract.py    # 21 项契约测试，纯标准库，无需安装依赖
```

CI（`.github/workflows/ci.yml`）在每次 push 与 PR 上自动执行这组测试。

真实数据测试（`tests/test_taiko_real_data.py`，7 项）需要完整依赖与训练产物，
在 CI 中会自动 skip：

```bash
pip install -r requirements.txt
python tests/test_taiko_real_data.py
```
