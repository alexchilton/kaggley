"""The launch-night state machine, with every Kaggle/git command faked: nothing is joined, downloaded, submitted, pushed or committed.

The failures it names: a failed join must not stop the download from being retried (Alex's manual click must still work);
a refused download must end the tick and be retried; a submitted launch must stop the watcher for good;
the submit message must carry the CV; the commit must name its files (never -a) and must not push.
"""
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detect  # noqa: E402
import watch_launch as wl  # noqa: E402

DATA = Path.home() / "DataspellProjects/kaggle_playground_agent/data/rehearsal-strbinary"
PAGES = (ROOT / "tests/fixtures/pages/playground-series-s6e11.csv").read_text()
LIST_CSV = ("ref,deadline,category,reward,teamCount,userHasEntered,userRank\n"
            "https://www.kaggle.com/competitions/playground-series-s6e12,2026-12-31 23:59:00,Playground,Swag,10,False,0\n"
            "https://www.kaggle.com/competitions/playground-series-s6e11,2026-11-30 23:59:00,Playground,Swag,2814,True,236\n")


class Fake:
    def __init__(self):
        self.calls, self.join_rc, self.download_ok = [], 2, False

    def __call__(self, args, timeout=600, cwd=None):
        a = " ".join(map(str, args))
        self.calls.append(a)
        if "competitions list" in a:
            return 0, LIST_CSV
        if "pages list" in a:
            return 0, PAGES
        if "join.py" in a:
            return self.join_rc, "logged in: NO"
        if "competitions download" in a:
            if not self.download_ok:
                return 1, "403 - Forbidden - You must accept this competition's rules before you'll be able to download files."
            dst = Path(args[args.index("-p") + 1])
            for f in ("train.csv", "test.csv", "sample_submission.csv"):
                shutil.copy2(DATA / f, dst / f)
            return 0, "downloaded"
        if "competitions submit" in a:
            return 0, "Successfully submitted to Playground Series"
        if "kernels list" in a:
            return 0, ""
        if "kernels push" in a:
            return 0, "Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/alexchilton/x"
        if args[0] == "git":
            return 0, ""
        raise AssertionError(f"unexpected command {a}")


@pytest.fixture
def env(tmp_path, monkeypatch):
    if not DATA.exists():
        pytest.skip(f"{DATA} not on this machine")
    fake = Fake()
    monkeypatch.setattr(wl, "sh", fake)
    monkeypatch.setattr(wl, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(wl, "LOG", tmp_path / "logs/launch.log")
    monkeypatch.setattr(wl, "STATUS", tmp_path / "logs/launch_status.md")
    monkeypatch.setattr(wl, "KAGGLEY", tmp_path / "kaggley")
    monkeypatch.setattr(detect, "KAGGLE", "/usr/bin/false")       # the dataset search returns nothing
    (tmp_path / "kaggley").mkdir()

    def fake_execute(work):                                         # the real run is tested separately (README)
        (work / "out").mkdir(exist_ok=True)
        shutil.copy2(work / "data/sample_submission.csv", work / "out/submission.csv")
        (work / "out/cv.json").write_text(json.dumps(dict(metric="auc", blend=0.91234, models={}, weights={}, minutes=1.0)))
        return True, "faked"
    monkeypatch.setattr(wl, "do_execute", fake_execute)
    ctx = wl.Ctx(False, None)
    ctx.state = tmp_path / "state"
    return fake, ctx, tmp_path


def at(monkeypatch, iso):
    monkeypatch.setattr(wl, "now", lambda: datetime.fromisoformat(iso).replace(tzinfo=timezone.utc))


def test_before_start_does_nothing(env, monkeypatch):
    fake, ctx, tmp = env
    at(monkeypatch, "2026-11-30 21:59:00")
    assert wl.tick(ctx) == 0
    assert fake.calls == [] and not (tmp / "logs/launch.log").exists()


def test_join_fails_download_retried_then_launch_once(env, monkeypatch):
    fake, ctx, tmp = env
    work = tmp / "kaggley/playground-series-s6e12"
    # tick 1, 23:10 CET: join fails (not logged in), download refused -> tick ends, nothing submitted
    at(monkeypatch, "2026-11-30 22:10:00")
    assert wl.tick(ctx) == 1
    assert any("join.py join playground-series-s6e12" in c for c in fake.calls)
    assert not any("submit" in c for c in fake.calls)
    status = (tmp / "logs/launch_status.md").read_text()
    assert status.index("## Errors") < status.index("download") and "join" in status
    assert not (ctx.state / "playground-series-s6e12/join.attempts").exists()   # before OPEN: not counted
    # tick 2, after Alex clicked Join by hand: the download works, everything runs
    fake.download_ok = True
    at(monkeypatch, "2026-12-01 00:20:00")
    ctx2 = wl.Ctx(False, None); ctx2.state = ctx.state
    assert wl.tick(ctx2) == 0
    sub = [c for c in fake.calls if "competitions submit" in c]
    assert len(sub) == 1 and "day-1 baseline: LightGBM/XGBoost/CatBoost blend, CV 0.91234" in sub[0]
    assert any("kernels push -p" in c for c in fake.calls)
    adds = [c for c in fake.calls if c.startswith("git add")]
    assert adds and " -A" not in adds[0] and " . " not in adds[0] and "playground-series-s6e12/README.md" in adds[0]
    assert not any(c.startswith("git push") for c in fake.calls)
    assert (work / "tools/cron/s6e12_daily.sh").exists() and (work / "tools/cron/com.alexchilton.s6e12-daily.plist").exists()
    assert "__" not in (work / "tools/cron/daily_prompt.md").read_text().replace("__init__", "")
    assert (ctx.state / "launched.json").exists()
    # tick 3: launched once -> exits at once, no command
    n = len(fake.calls)
    ctx3 = wl.Ctx(False, None); ctx3.state = ctx.state
    assert wl.tick(ctx3) == 0 and len(fake.calls) == n


def test_join_attempts_before_open_do_not_count(env, monkeypatch):
    fake, ctx, tmp = env
    at(monkeypatch, "2026-11-30 22:30:00")
    for _ in range(6):
        c = wl.Ctx(False, None); c.state = ctx.state
        wl.tick(c)
    tries = ctx.state / "playground-series-s6e12/join.attempts"
    assert not tries.exists()
    assert sum("join.py join" in c for c in fake.calls) == 6
