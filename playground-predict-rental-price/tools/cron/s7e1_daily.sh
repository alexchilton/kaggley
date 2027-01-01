#!/bin/bash
# Daily unattended s7e1 run, started by tools/cron/com.alexchilton.s7e1-daily.plist at 08:00 (written by
# playground-next/watch_launch.py; NOT loaded: load it with launchctl, see playground-next/README.md).
# Copied from playground-s6e11/tools/cron/s6e11_daily.sh; the repo is the kaggley folder itself, so no rsync step.
# Every day until END: read the competition's public code and discussion, write docs/cron/<date>.md, and if anything is
# worth adding, build, push and submit a new notebook version the same day.
# Stops for good once the notebook has silver: counted.json (Expert votes, read by Alex) says tier silver or counted >= 20.
END=2027-01-31              # competition deadline
SLUG_TAIL=to-predict-rental-price-eda-gbdt-blend   # the stable end of the notebook slug
COUNTED=/Users/alexchilton/PycharmProjects/kaggle-board/counted.json
KY=/Users/alexchilton/PycharmProjects/kaggley
REPO=$KY/playground-predict-rental-price
MAX_SECONDS=10800        # 3 hours per run, hard stop (an update run waits for the Kaggle commit)

TODAY=$(date +%F)
cd "$REPO" || exit 1
mkdir -p logs/cron docs/cron scratch/cron
LOG="logs/cron/$TODAY.log"
if [[ "$TODAY" > "$END" ]]; then
    echo "[$(date +%T)] after $END, not running" >> logs/cron/skipped.log
    exit 0
fi
if python3 -c "import json,sys; c=json.load(open('$COUNTED')); ds=[v for k,v in c.items() if k.endswith('$SLUG_TAIL')]; sys.exit(0 if any(d.get('tier')=='silver' or d.get('counted',0)>=20 for d in ds) else 1)" 2>/dev/null; then
    echo "[$(date +%T)] silver reached per $COUNTED, not running" >> logs/cron/skipped.log
    exit 0
fi
LOCK="$REPO/scratch/cron/run.lock"
if [ -e "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
    echo "[$(date +%T)] previous run PID $(cat "$LOCK") still alive, skipping" >> "$LOG"
    exit 0
fi
echo $$ > "$LOCK"
export CLAUDE_CODE_OAUTH_TOKEN="$(cat ~/.config/claude_cron_token)"  # long-lived token for unattended runs
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$HOME/Library/Python/3.12/bin:$PATH"
echo "[$(date +%T)] start, claude $(claude --version 2>&1 | head -1)" >> "$LOG"
perl -e 'alarm shift; exec @ARGV' "$MAX_SECONDS" \
    claude -p "$(cat tools/cron/daily_prompt.md)

Today is $TODAY. Your report path is docs/cron/$TODAY.md." \
    --allowedTools "Bash Read Write Edit Glob Grep WebFetch" \
    --permission-mode acceptEdits \
    --output-format text >> "$LOG" 2>&1
echo "[$(date +%T)] exit $?" >> "$LOG"
# commit the report with named paths only, then push the public kaggley repo (as the s6e11 cron did)
(cd "$KY" && git add -- "playground-predict-rental-price/docs/cron" && ! git diff --cached --quiet -- "playground-predict-rental-price/docs/cron" \
    && git commit -q -m "playground-predict-rental-price: cron $TODAY report" -- "playground-predict-rental-price/docs/cron" && git push -q) >> "$LOG" 2>&1
rm -f "$LOCK"
