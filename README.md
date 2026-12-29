# AlphaOsu!

[![](https://img.shields.io/endpoint?color=blue&url=https%3A%2F%2Falphaosu.keytoix.vip%2Fapi%2Fstatistics%3Ftype%3Duser)](https://alphaosu.keytoix.vip/)
[![](https://img.shields.io/endpoint?color=orange&url=https%3A%2F%2Falphaosu.keytoix.vip%2Fapi%2Fstatistics%3Ftype%3Drecommend)](https://alphaosu.keytoix.vip/)
[![](https://img.shields.io/endpoint?color=green&url=https%3A%2F%2Falphaosu.keytoix.vip%2Fapi%2Fstatistics%3Ftype%3Dusage)](https://alphaosu.keytoix.vip/)
[![](https://img.shields.io/discord/1021343109398937610?label=discord&logo=discord&style=social)](https://discord.gg/H5VzJxeK4F)

Using advanced machine learning technology to help you farm PP in [osu!](https://osu.ppy.sh/) .


Link: https://alphaosu.keytoix.vip/

**PR is welcome!**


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

```bash
python pipeline.py
```

## Struct

- fetch data: `data_fetcher.py`
- train the score model: `train_score_als_db.py`
- train the pass model: `train_pass_kernel.py`
- inference: `recommender.py`


## About

Please visit https://alphaosu.keytoix.vip/about for more details about the algorithm.


## osu!taiko support (experimental)

osu!taiko runs through the same pipeline using a dedicated config. `pipeline.py` reads the config path from its last argument:

```bash
python pipeline.py config/taiko.json
```

What is included:

- **Data fetching**: `data_fetcher.fetch_taiko()` (via `fetch_mode`) fetches taiko rankings, Top100 scores and ranked taiko beatmaps; score attributes (`star_rating`, `max_combo`, `mono_stamina_factor`) and per-mod max PP are computed with `osu-tools` (`simulate taiko`). Standard maps are filtered out when backfilling taiko attributes.
- **Training**: `score/taiko_provider.py` reuses the standard ALS provider on taiko-only temporary tables (taiko shares the HD/HR/DT mod bitmask, so the 8 mod combinations line up with `osu!standard`); the kNN pass kernel is shared. `recommend/taiko_pp_ruleset.py` reuses the standard PP ruleset with taiko's mod mapping.
- **Inference**: `python recommender.py taiko <user_id>` prints the top picks per mod and writes reports to `report/taiko/`.

### Tests

```bash
python tests/test_core_contract.py     # generic pipeline contract tests (standard library only)
python tests/test_taiko_contract.py    # taiko contract tests (standard library only)
python tests/test_taiko_real_data.py   # optional; needs requirements.txt and a trained result/ artifact
```

`.github/workflows/ci.yml` runs both contract test files on push/PR; the real-data job is informational and skips cleanly on a fresh clone.

> Note: this is experimental. The model has only been validated on small samples (hundreds to a few thousand users); recommendation quality at full scale has not been benchmarked.
