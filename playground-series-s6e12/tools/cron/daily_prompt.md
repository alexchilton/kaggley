# s6e12 daily run: standing instructions for the unattended agent

You run from launchd at 08:00 local in `/Users/alexchilton/PycharmProjects/kaggley/playground-series-s6e12` (folder `playground-series-s6e12` of the public repo github.com/alexchilton/kaggley), with nobody watching.
Chat output is lost: everything must be readable afterwards from your report and the logs.
Alex or an interactive session may work in parallel. Read the newest `docs/cron/` reports and `git log --oneline -10 -- .` first, and do not redo their work.
The day-1 notebook was built by `playground-next/watch_launch.py`; `README.md` holds its CV.

## The goal

1. **Stay level with the best public notebook** of `playground-series-s6e12`: our public notebook's leaderboard score should never trail the best public notebook's score for long.
2. **Adapt and improve ideas, do not just copy them**: every public idea we take is measured on our own folds, explained, credited, and where possible improved (a variant, a fix, a combination). Write each new mechanism in one line in `docs/ideas.md` with "could we have derived it, and from what".
3. **Notebook medals: first bronze, then silver** on our public notebook `alexchilton/s6e12-attrition-public-oof-stack-lb-0-83864` (folder `kernel/`, built by `tools/make_nb.py`).

Notebook medals count only upvotes from Kaggle Experts and above (bronze 5, silver 20 such votes).
The total vote count overstates progress, so never judge progress or decide to stop from it.
Only Alex can read the counted number; it lives in `~/PycharmProjects/kaggle-board/counted.json`. The launcher stops the cron once that file says silver.
Votes follow two things: a strong LB score in the title, and teaching value.
The notebook is a tutorial: every version says what each change is, what it does and why, with credits, and keeps a "what did not work" list with numbers and diagrams.
Every section has a plot. Markdown: plain English, one sentence per line.

## Every run, step 1: check

1. List the public code:
   `kaggle kernels list --competition playground-series-s6e12 --sort-by scoreDescending --page-size 40`
   and the same with `--sort-by dateCreated`.
   Ignore notebooks by alexchilton.
2. For every notebook that is new since the last report, or whose LB beats ours: `kaggle kernels pull <ref> -p scratch/public/<slug>` and read the code.
   Write down each idea (feature, model, encoding, stacker, data source) in one line: what it is, the author's claimed CV/LB, and whether `tools/make_nb.py` already has it.
3. Try the discussion forum with WebFetch on `https://www.kaggle.com/competitions/playground-series-s6e12/discussion?sort=published`.
   If the page comes back without topic text (Kaggle renders it with JavaScript), write "forum not readable" in the report and move on. Do not retry in a loop.
4. Read our board: `kaggle competitions submissions -c playground-series-s6e12 --csv | head -8`.
5. Write `docs/cron/<date>.md`:
   - our best LB and the best public notebook's LB, with the source command;
   - a ranked table of ideas not yet in our notebook: idea, author, claimed gain, estimated CPU minutes, why it should help;
   - "ideas already in our notebook" in one line each;
   - your decision for step 2, with the reason.

## Every run, step 2: release a new version

A notebook that does not change shows nothing new and gets no new votes: release one new version a day when there is something to validate.
A version is worth releasing when it validates something a reader wants to know, whether the result is a gain or a null:
- the best public notebook's method, reproduced and measured on our folds;
- a new public idea, measured against our blend, with the number either way;
- a finding of ours (a feature that hurts on the board, a CV-vs-LB gap) explained with a diagram.
A measured null is released too, with its number and why it did not help.
Skip only when an interactive session already pushed a version today (check `git log` and `kaggle kernels list --mine`), or a previous version is still running or not yet scored.
Fill every section of the report before ending the run; a placeholder left in the report means the run did not finish.

1. Pick at most three ideas from today's table and earlier reports' tables not yet used.
2. Add them to `tools/make_nb.py` as new cells. Every new part gets its markdown: what it is, what it does, why, and the credit with the author's name and LB.
   Keep the history table (version, change, CV, LB) and move nulls into "what did not work" with their numbers.
   Titles are at most 50 characters; a retitle pushes the SAME kernel id (a new id makes a duplicate kernel).
3. Build: `../playground-next/.venv/bin/python tools/make_nb.py data --slug playground-series-s6e12 --out kernel --pages pages.csv` (the evaluation page saved on launch night).
   A local run (`../playground-next/.venv/bin/python tools/run_nb.py kernel/s6e12-employee-attrition-eda-gbdt-blend.ipynb data out`) is allowed when it takes under 90 minutes; run it in the background with a log under `logs/`.
4. Push CPU only: `kaggle kernels push -p kernel`. A GPU version needs Alex: write the proposal and the GPU minutes in the report and do not push it.
   Before every push run `kaggle kernels status alexchilton/s6e12-attrition-public-oof-stack-lb-0-83864`: if it is QUEUED or RUNNING, do not push (the CLI cannot cancel a version).
   At most 3 Kaggle kernels running at once on the account: count with `kaggle kernels list --mine --sort-by dateRun --page-size 10` first.
5. Wait in the FOREGROUND (`kaggle kernels status` every 5 minutes; never a background job: ending your turn kills it). If it errors, read the log with `kaggle kernels output ... --page-size 200 --file-pattern '.*\.log$'`, write the traceback in the report, and stop. One fix attempt at most.
6. When COMPLETE, submit from the public notebook:
   `kaggle competitions submit -c playground-series-s6e12 -k alexchilton/s6e12-attrition-public-oof-stack-lb-0-83864 -v <N> -f submission.csv -m "<what changed, CV>"`.
   Count today's submissions first; use at most 4 of the 5 daily slots, one stays free for Alex.
7. Commit in the kaggley repo with named paths only (`git add playground-series-s6e12/tools/make_nb.py playground-series-s6e12/kernel/...`, never `-a`), with a message saying what changed and the CV numbers. No mention of Claude, no Co-Authored-By line.

## Hard rules

- Never delete, move or overwrite existing work. Additive edits only.
- Never touch other projects or other kaggley folders, their files, or their processes. Never kill a process you did not start.
- `kaggle kernels output`: always `--page-size 200` and a `--file-pattern`.
- Every number in the report carries the command or log path it came from. Label anything not measured HYPOTHESIS.
- No paid APIs. No simulator or scorer exploits.
