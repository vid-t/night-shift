# The record of the retrain (v2)

Everything needed to recount the v2 study, campaign `hai-v2-02`, run on 19 December 2026 on one rented H200. The findings are in the [main README](../../README.md). How the campaign was run is in the [training and evaluation guide](../../training/cloud/V2.md).

## Recount

No graphics card, no data build, no download.

```bash
uv sync
uv run python runs/v2/recount.py     # about 10 seconds; rewrites results.json
python3 runs/v2/tables.py            # rewrites RESULTS.md
python3 runs/v2/figures.py           # rewrites figures/
git status --short                   # prints nothing
```

Each script takes `--check`: it then writes nothing and stops with an error if its output would change. `uv run pytest tests/test_v2_results.py` runs all three checks and compares the README's tables with `RESULTS.md`.

## The files

| Path | What | Written by |
|---|---|---|
| `campaign/folds.json` | the held-out recordings: average precision of every method on each recording, the 95% ranges, the two rules | the campaign |
| `campaign/thresholds.json` | the cutoff of every method, set on the validation recordings | the campaign |
| `campaign/test.json` | the historical test at those cutoffs, with every row's score | the campaign |
| `campaign/decision.json` | the hashes of 48 files, frozen before the historical test rows were released | the campaign |
| `campaign/freeze.json` | the commit, the code and the data the campaign ran on | the campaign |
| `campaign/schedule.json`, `campaign/cost.json` | the timing plan and the cost estimate | the campaign |
| `files.tar.gz` | `scores/`: the score every method gave every row. `truth/`: the label of every scored row. `fits/`: the record, the health log and the monitor scores of every training run | the campaign; packed by `recount.py --pack` |
| `recount.py` | scores the saved files again, checks them against `campaign/`, writes `results.json` | |
| `results.json` | every number the README, the figures and the demo page use | `recount.py` |
| `tables.py`, `RESULTS.md` | all tables | `tables.py` |
| `figures.py`, `figures/` | the eight figures, light and dark | `figures.py` |
| `checks/same_rows.py`, `checks/same_rows.json` | the classic methods trained again on the model's rows, and XGBoost | `same_rows.py` |

Left out on purpose: the model weights, the logs, and the budget record, which names the rented machine.

## What was fixed when

1. **Before any run:** the recipe, the training rows, the seven held-out recordings, the three runs to average, the comparison methods and the two rules. They are in the training and evaluation guide.
2. **After the held-out runs, before the historical test:** the campaign computed `folds.json` and `thresholds.json`, hashed them with every training record into `decision.json`, and only then released the historical test rows to the rented machine. They were scored once.
3. **After the results were read:** `recount.py` adds counts the campaign did not report: each run alone, the comparison attack by attack, the loops, and attacks found at every false-alarm allowance. `checks/same_rows.py` adds XGBoost and the repeated trainings. These came with hindsight. They describe the result. They do not test anything new.

## The same-rows check

It trains gradient boosting, XGBoost and MiniRocket on exactly the rows of each Night Shift run and scores them with the campaign's code. It takes about five minutes on a laptop. It needs the v2 table and the staged study data: build them first with the commands under "Prepare locally" in the training and evaluation guide.

```bash
uv run --group controls --with xgboost==3.4.1 python runs/v2/checks/same_rows.py \
    --source work/retrain/clean --data work/retrain/staged
uv run python runs/v2/recount.py     # takes the new same_rows.json into results.json
```

The script stops if its training rows are not the rows of the neural runs, if Night Shift's own numbers move, or if gradient boosting and MiniRocket trained again do not reproduce the campaign's reports.

## Names in the files

The files keep the campaign's names. The README uses plain words.

| In the files | In the README |
|---|---|
| `main` | Night Shift, three runs averaged |
| `main-0`, `main-1`, `main-2` | Night Shift, run 1, 2 and 3 |
| `curve-0` | run 1 trained without the computed features |
| `matched_hgb`, `matched_rocket` | gradient boosting and MiniRocket trained on the same rows |
| `full_hgb`, `full_rocket` | gradient boosting and MiniRocket trained on all training rows |
| `hints` | gradient boosting on the computed features only |
| `fold0` to `fold6` | the seven held-out recordings |
| `1pct`, `2pct`, `5pct` | cutoffs that let 1%, 2% or 5% of the normal validation rows alarm |
| `events`, `loops` | attacks, attacked loop windows |
| `swap` | curves swapped in from another window, text unchanged |
| `margin` | the score: how far the model leans to `attack` over `normal` |

## Licence

These files derive from the HAI security dataset and are shared under CC BY-SA 4.0. See [DATA_LICENSE.md](../../DATA_LICENSE.md).
