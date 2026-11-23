# playground-next: the launch-night bot for the next Playground Series episode

The next Playground episode opens on 2026-12-01 at 00:00 UTC (01:00 CET).
This folder joins it, builds and runs a day-1 notebook, submits, pushes the notebook publicly and sets up a daily cron, without anyone awake.

## What runs when

| When | What |
|---|---|
| Every 10 min, from load | launchd starts `watch_launch.py` (plist `com.alexchilton.playground-next-launch.plist`). |
| Before 2026-11-30 22:00 UTC (23:00 CET) | The watcher exits at once and writes nothing. |
| From 23:00 CET | Each tick lists playground episodes and looks for a `playground-series-sNeM` newer than s6e11 whose deadline is in the future. |
| When one appears | The steps below run once each; a finished step leaves `state/<slug>/<step>.done` and is skipped on later ticks. |
| After a successful submit | `state/launched.json` is written and every later tick exits at once: it has launched, for good. |
| After 2026-12-04 00:00 UTC | The watcher gives up for good and logs that it did. |

The steps, in order:

1. **discover**: `kaggle competitions list -s playground-series --sort-by recentlyCreated` (and `--category playground`; that flag exists in CLI 2.2.4, but its default sort hides the current episodes).
2. **pages**: `kaggle competitions pages list --content --csv <slug>` saved to `kaggley/<slug>/pages.csv`; it works before joining and holds the evaluation text.
3. **join**: `join.py join <slug>` unless the CLI already says `userHasEntered`. At most 3 attempts. A failure does not stop the tick.
4. **folder**: creates `kaggley/<slug>/` with `data/ kernel/ out/ tools/ docs/cron/` and a `.gitignore` (data, out, logs, scratch).
5. **download**: `kaggle competitions download`. This fails until the rules are accepted; it is retried every tick, so a manual Join click also works.
6. **generate**: `make_nb.py` writes `kaggley/<slug>/kernel/<title-slug>.ipynb` and `kernel-metadata.json`.
7. **execute**: `run_nb.py` runs the notebook locally (S6E11, 700k rows: 9.5 min on the 14-core Mac, measured 2026-11-23).
8. **submit**: checks submission.csv against sample_submission (columns, ids, order, no NaN), then `kaggle competitions submit -m "day-1 baseline: LightGBM/XGBoost/CatBoost blend, CV <x>"`.
9. **push**: public CPU kernel, only if the title is at most 50 characters and the metadata asks for no GPU/TPU. One attempt only (a retry could duplicate the kernel).
10. **cron**: writes `kaggley/<slug>/tools/cron/<sNeM>_daily.sh`, `daily_prompt.md` and `com.alexchilton.<sNeM>-daily.plist`. The plist is NOT loaded.
11. **commit**: `git add` of the named files in `kaggley/<slug>/` and a commit in kaggley. It does not push.

Logs:

- `logs/launch.log`: every step, appended, with UTC times. Errors are lines starting `ERROR`.
- `logs/launch_status.md`: rewritten each tick; **errors first, newest at the top**, then the state of each step.
- `logs/execute.log`: the notebook run; a failed cell's traceback is also inside the executed notebook.
- `logs/join/`: a screenshot of every `join.py` page view.

## One-time setup (Alex)

1. Log the bot browser in to Kaggle once:

   ```
   cd ~/PycharmProjects/kaggley/playground-next
   .venv/bin/python join.py login
   ```

   A Chromium window opens at kaggle.com/account/login.
   Log in, then close the window; the session stays in `~/.kaggle_bot_profile`.
2. Check it:

   ```
   .venv/bin/python join.py check playground-series-s6e11
   ```

   It must print `logged in: yes`. Before the login it prints `logged in: NO` and exits 2 (tested 2026-11-23).
3. Load the watcher (any time before 2026-11-30 23:00 CET; it does nothing before then):

   ```
   cp ~/PycharmProjects/kaggley/playground-next/com.alexchilton.playground-next-launch.plist ~/Library/LaunchAgents/
   launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.alexchilton.playground-next-launch.plist
   launchctl print gui/$(id -u)/com.alexchilton.playground-next-launch | grep -E 'state|run interval|runs'
   ```

   Unload:

   ```
   launchctl bootout gui/$(id -u)/com.alexchilton.playground-next-launch
   rm ~/Library/LaunchAgents/com.alexchilton.playground-next-launch.plist
   ```

4. The Mac must be awake at 01:00 CET. launchd does not run while the Mac sleeps; a missed tick runs on wake.
   One way: `caffeinate -dimsu -t 36000 &` started in the evening (10 hours).

After launch, the new daily cron is loaded the same way, from its own folder:

```
cp ~/PycharmProjects/kaggley/<slug>/tools/cron/com.alexchilton.<sNeM>-daily.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.alexchilton.<sNeM>-daily.plist
```

## Overlap with the existing monthly agent

`com.alexchilton.playground-monthly` (`~/DataspellProjects/kaggle_playground_agent/cron/monthly.sh`) is loaded and also acts on UTC days 1-3.
Its prompt also downloads, submits a baseline and pushes a notebook (private) for the new episode.
If both run, the episode gets two day-1 submissions and two notebooks.
Decide which one runs before 2026-12-01; this folder does not touch the other agent.

## Dry run

Every step except join, submit, push and commit, against S6E11, in `scratch/dryrun/` (the real `state/` and `kaggley/<slug>` are not touched):

```
cd ~/PycharmProjects/kaggley/playground-next
.venv/bin/python -u watch_launch.py --dry-run --now 2>&1 | tee logs/dryrun.log
```

Without `--local-data` it downloads S6E11 with the CLI (we have joined it).
To copy the local files instead: add `--local-data ~/PycharmProjects/playground-s6e11/data`.
In place of join it runs `join.py check`; submit and push print the command they would run.
It takes about 10 min (581 s measured on S6E11, 2026-11-23); run it in the background.

## The pieces

| File | What it does |
|---|---|
| `watch_launch.py` | The watcher: time gate, steps, state, logs. |
| `join.py` | Playwright with the persistent profile: `login`, `check <slug>`, `join <slug>`. |
| `detect.py` | Reads target, id, task (binary / multiclass / regression), submission format and metric from the files and pages; names the likely original dataset. |
| `make_nb.py` | The day-1 notebook generator (generic version of playground-s6e11 `tools/make_nb.py` at adfde38). |
| `run_nb.py` | Executes a notebook locally with `PG_DATA` / `PG_OUT`. |
| `inspect_nb.py` | Prints an executed notebook's text outputs, errors and figure count. |
| `templates/` | The daily cron (from playground-s6e11 `tools/cron/s6e11_daily.sh` and `daily_prompt.md`), with a generic goal block. |
| `tests/test_detect.py` | The metric parser against the evaluation pages of 27 past episodes (`tests/fixtures/pages/`). |

How the generator reads a competition:

- id column: the first column of sample_submission.csv.
- target: the submission's column if train.csv has it, else the one column train has and test lacks.
- task: two target values = binary; numeric with non-integers or more than 30 values = regression; else multiclass.
- submission format: more than one submission column = one probability per class; space-separated labels = top-K; float column = probability; else a label.
- metric: the first matching rule on the evaluation page (RMSLE before RMSE, MAP@K, AUC, log loss, balanced accuracy, QWK, MCC, F1, MAPE, RMSE, MAE, R2, accuracy).
  No match: AUC for binary probabilities, RMSE for regression, log loss / MAP@K / accuracy for multiclass by format; the notebook then prints "ASSUMED" in its metric section.

## Environment

Python 3.12 venv in `.venv` (uv), installed 2026-11-23:
playwright 1.65.2 (Chromium from `playwright install chromium`), lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2, seaborn 0.13.2, nbclient 0.11.0, pytest.
Kaggle CLI 2.2.4 at `~/Library/Python/3.12/bin/kaggle`.

Rebuild:

```
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python playwright lightgbm xgboost catboost scikit-learn pandas numpy scipy matplotlib seaborn nbformat nbclient ipykernel pyarrow pytest
.venv/bin/python -m playwright install chromium
```
