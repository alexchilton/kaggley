"""Launch-night watcher for the next Playground Series episode. launchd runs it every 10 minutes (com.alexchilton.playground-next-launch.plist).

    .venv/bin/python -u watch_launch.py                          # what launchd runs
    .venv/bin/python -u watch_launch.py --dry-run --now          # every step against S6E11 except join / submit / push / commit
    .venv/bin/python -u watch_launch.py --dry-run --now --local-data ~/PycharmProjects/playground-s6e11/data   # ... and copy, not download

Each tick: exit before START (2026-11-30 23:00 CET) or after END, or once state/launched.json exists. Otherwise run the steps
below in order. A finished step leaves state/<slug>/<step>.done and is skipped next tick. A failed step is logged as ERROR
(newest errors at the top of logs/launch_status.md) and the tick carries on with what does not depend on it:
a failed join does not stop the download (Alex's manual click also works), a failed download ends the tick and is retried.

    discover -> pages -> join -> folder -> download -> generate -> execute -> submit -> push -> cron -> commit -> launched
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
KAGGLE = str(Path.home() / "Library/Python/3.12/bin/kaggle")
PY = str(HERE / ".venv/bin/python")
KAGGLEY = HERE.parent
LOGS = HERE / "logs"
LOG = LOGS / "launch.log"
STATUS = LOGS / "launch_status.md"

# ---- tuning block -------------------------------------------------------------------------------------------------
START = datetime(2026, 11, 30, 22, 0, tzinfo=timezone.utc)     # 23:00 CET; the episode opens 2026-12-01 00:00 UTC
END = datetime(2026, 12, 4, 0, 0, tzinfo=timezone.utc)         # give up for good after this
LAST_SEEN = (6, 11)                                            # playground-series-s6e11 is the newest we know
OPEN = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)          # join attempts before this do not count against the cap
JOIN_ATTEMPTS = 4
PUSH_ATTEMPTS = 1                                              # a second push of a half-created kernel can duplicate it
DRY_SLUG = "playground-series-s6e11"
DRY_LOCAL_DATA = Path.home() / "PycharmProjects/playground-s6e11/data"


class Ctx:
    def __init__(self, dry, local_data):
        self.dry = dry
        self.local_data = local_data
        self.state = (HERE / "scratch/dryrun/state") if dry else (HERE / "state")
        self.errors = []
        self.steps = {}


def now():
    return datetime.now(timezone.utc)


def log(msg):
    LOGS.mkdir(exist_ok=True)
    line = f"[{now().strftime('%F %T')} UTC] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def sh(args, timeout=600, cwd=None):
    """run a command; return (returncode, combined output without the CLI's upgrade warning)"""
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if not l.startswith("Warning: Looks like you're using an outdated"))
        return r.returncode, out.strip()
    except subprocess.TimeoutExpired:
        return 124, f"timeout after {timeout} s: {' '.join(map(str, args))}"


def write_status(ctx, slug):
    lines = [f"# Launch status ({'DRY RUN' if ctx.dry else 'live'}), updated {now().strftime('%F %T')} UTC", ""]
    old = []
    if STATUS.exists() and not ctx.dry:
        m = re.search(r"## Errors, newest first\n(.*?)\n## ", STATUS.read_text(), re.S)
        old = [l for l in (m.group(1).splitlines() if m else []) if l.startswith("- ")]
    errs = [f"- {e}" for e in reversed(ctx.errors)] + old
    lines += ["## Errors, newest first", *(errs[:50] or ["- none"]), "", f"## Steps for {slug or '(no slug yet)'}"]
    lines += [f"- {k}: {v}" for k, v in ctx.steps.items()]
    target = STATUS if not ctx.dry else LOGS / "launch_status_dryrun.md"
    target.write_text("\n".join(lines) + "\n")


def step(ctx, slug, name, fn, done_ok=True):
    """run one step; a .done marker skips it on later ticks; an exception is an ERROR line, never a crash of the tick"""
    marker = ctx.state / slug / f"{name}.done"
    if marker.exists():
        ctx.steps[name] = f"done earlier ({marker.read_text().strip()[:150]})"
        return True
    t0 = time.time()
    log(f"--- step {name}")
    try:
        ok, info = fn()
    except Exception as e:
        ok, info = False, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"
    took = time.time() - t0
    if ok:
        log(f"step {name} OK in {took:.0f} s: {info[:500]}")
        ctx.steps[name] = f"OK ({info[:150]})"
        if done_ok:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(f"{now().isoformat()} {info[:300]}\n")
    else:
        log(f"ERROR step {name} failed after {took:.0f} s: {info}")
        ctx.errors.append(f"{now().strftime('%F %T')} UTC {name}: {info.splitlines()[0][:300] if info else 'failed'}")
        ctx.steps[name] = f"FAILED ({info.splitlines()[0][:150] if info else ''})"
    return ok


# ---- steps --------------------------------------------------------------------------------------------------------


def list_playgrounds():
    rows = []
    for args in (["-s", "playground-series", "--sort-by", "recentlyCreated"], ["--category", "playground", "--sort-by", "recentlyCreated"]):
        rc, out = sh([KAGGLE, "competitions", "list", *args, "--csv"], timeout=120)
        if rc != 0:
            raise RuntimeError(f"kaggle competitions list {' '.join(args)}: exit {rc}: {out[-300:]}")
        import csv, io
        body = out[out.find("ref,"):] if "ref," in out else ""
        rows += list(csv.DictReader(io.StringIO(body)))
    return rows


def discover(ctx):
    rows = list_playgrounds()
    found = []
    for r in rows:
        slug = r["ref"].rstrip("/").rsplit("/", 1)[-1]
        m = re.fullmatch(r"playground-series-s(\d+)e(\d+)", slug)
        if not m:
            continue
        se = (int(m.group(1)), int(m.group(2)))
        try:
            deadline = datetime.strptime(r["deadline"][:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            deadline = None
        found.append(dict(slug=slug, se=se, deadline=r["deadline"], entered=r.get("userHasEntered") == "True",
                          active=deadline is None or deadline > now()))
    newest = sorted({f["slug"]: f for f in found}.values(), key=lambda f: f["se"], reverse=True)
    log(f"playground-series episodes listed: {[(f['slug'], f['deadline'], 'active' if f['active'] else 'closed') for f in newest[:4]]}")
    new = [f for f in newest if f["se"] > LAST_SEEN and f["active"]]
    return (new[0] if new else None), newest


def do_pages(slug, work):
    rc, out = sh([KAGGLE, "competitions", "pages", "list", "--content", "--csv", slug], timeout=120)
    if rc != 0 or "name,content" not in out:
        return False, f"pages: exit {rc}: {out[-300:]}"
    import detect
    pages = detect.parse_pages_csv(out)
    if not detect.page(pages, "evaluation").strip():
        return False, f"no evaluation page yet ({list(pages)})"
    (work / "pages.csv").write_text(out[out.find("name,content"):])
    metric, _ = detect.parse_metric(detect.page(pages, "evaluation"))
    return True, f"{len(pages)} pages saved, evaluation metric rule -> {metric}"


def do_join(ctx, slug, entered):
    if entered:
        return True, "the CLI lists userHasEntered=True: already joined"
    tries = ctx.state / slug / "join.attempts"
    n = int(tries.read_text()) if tries.exists() else 0
    if n >= JOIN_ATTEMPTS:
        return False, f"gave up after {n} join attempts; join by hand at https://www.kaggle.com/competitions/{slug}/rules"
    tries.parent.mkdir(parents=True, exist_ok=True)
    if now() >= OPEN:
        tries.write_text(str(n + 1))
    rc, out = sh([PY, "-u", str(HERE / "join.py"), "join", slug], timeout=300)
    log(f"join.py output:\n{out[-2500:]}")
    if rc == 2:
        return False, "join.py: the bot profile is NOT LOGGED IN (run `.venv/bin/python join.py login`)"
    return rc == 0, f"join.py exit {rc} (attempt {n + 1}/{JOIN_ATTEMPTS})"


def do_folder(work):
    for d in ("data", "kernel", "out", "tools/cron", "docs/cron", "logs", "scratch"):
        (work / d).mkdir(parents=True, exist_ok=True)
    gi = work / ".gitignore"
    if not gi.exists():
        gi.write_text("data/\nout/\nlogs/\nscratch/\ncatboost_info/\n*.npy\n*.zip\n")
    for f in ("make_nb.py", "detect.py", "run_nb.py"):
        dst = work / "tools" / f
        if not dst.exists():
            shutil.copy2(HERE / f, dst)
    return True, f"{work}"


def do_download(ctx, slug, data):
    if list(data.rglob("train.csv")):
        return True, "train.csv already present"
    if ctx.dry and ctx.local_data:
        for f in ("train.csv", "test.csv", "sample_submission.csv"):
            shutil.copy2(Path(ctx.local_data) / f, data / f)
        return True, f"dry run: copied train/test/sample_submission from {ctx.local_data}"
    rc, out = sh([KAGGLE, "competitions", "download", "-c", slug, "-p", str(data)], timeout=1800)
    if rc != 0:
        hint = " (rules not accepted yet: join.py join, or click Join at https://www.kaggle.com/competitions/%s/rules)" % slug if re.search(r"403|rules|Forbidden", out) else ""
        return False, f"download exit {rc}{hint}: {out[-400:]}"
    for z in data.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(data)
    if not list(data.rglob("train.csv")):
        return False, f"downloaded but no train.csv: {[p.name for p in data.iterdir()]}"
    return True, f"{sorted(p.name for p in data.iterdir())}"


def do_generate(slug, work):
    import detect
    import make_nb
    pages = detect.parse_pages_csv((work / "pages.csv").read_text()) if (work / "pages.csv").exists() else None
    nb, cfg, meta = make_nb.build(work / "data", slug, work / "kernel", pages)
    return True, f"{nb.name}: target {cfg['target']}, task {cfg['task']}, format {cfg['sub_format']}, metric {cfg['metric']} ({cfg['metric_source'][:80]}), title {meta['title']!r}"


def kernel_meta(work):
    return json.loads((work / "kernel/kernel-metadata.json").read_text())


def do_execute(work):
    meta = kernel_meta(work)
    nb = work / "kernel" / meta["code_file"]
    with (LOGS / "execute.log").open("a") as f:
        f.write(f"\n=== {now().isoformat()} {nb}\n")
    rc, out = sh([PY, "-u", str(HERE / "run_nb.py"), str(nb), str(work / "data"), str(work / "out")], timeout=6 * 3600, cwd=str(work / "kernel"))
    with (LOGS / "execute.log").open("a") as f:
        f.write(out + "\n")
    cvp = work / "out/cv.json"
    if rc != 0 or not cvp.exists():
        return False, f"run_nb exit {rc}; traceback in {nb} and logs/execute.log: {out[-600:]}"
    cv = json.loads(cvp.read_text())
    return True, f"blend OOF {cv['metric']} {cv['blend']}, models {cv['models']}, weights {cv['weights']}, {cv['minutes']} min"


def check_submission(work):
    import pandas as pd
    import detect
    sub = pd.read_csv(work / "out/submission.csv")
    _, _, sp = detect.find_files(work / "data")
    sample = pd.read_csv(sp)
    assert list(sub.columns) == list(sample.columns), f"columns {list(sub.columns)} vs {list(sample.columns)}"
    assert len(sub) == len(sample) and (sub.iloc[:, 0].values == sample.iloc[:, 0].values).all(), "ids differ from sample_submission"
    assert not sub.isna().any().any(), "missing values"
    return f"{sub.shape}, columns and ids match {sp.name}"


def do_submit(ctx, slug, work):
    checked = check_submission(work)
    cv = json.loads((work / "out/cv.json").read_text())
    msg = f"day-1 baseline: LightGBM/XGBoost/CatBoost blend, CV {cv['blend']:.5f}"
    cmd = [KAGGLE, "competitions", "submit", "-c", slug, "-f", str(work / "out/submission.csv"), "-m", msg]
    if ctx.dry:
        return True, f"dry run, NOT submitted: {checked}; would run: {' '.join(cmd)}"
    rc, out = sh(cmd, timeout=900)
    ok = rc == 0 and "success" in out.lower()
    return ok, f"{checked}; submit exit {rc}: {out[-300:]}"


def do_push(ctx, work):
    meta = kernel_meta(work)
    problems = []
    if len(meta["title"]) > 50:
        problems.append(f"title is {len(meta['title'])} chars (> 50)")
    if meta.get("enable_gpu") or meta.get("enable_tpu"):
        problems.append("the kernel asks for a GPU/TPU")
    if problems:
        return False, "not pushed: " + "; ".join(problems)
    slug_part = meta["id"].split("/", 1)[1]
    rc, out = sh([KAGGLE, "kernels", "list", "-m", "-s", slug_part, "--csv"], timeout=120)
    exists = slug_part in out
    cmd = [KAGGLE, "kernels", "push", "-p", str(work / "kernel")]
    if ctx.dry:
        return True, f"dry run, NOT pushed: title {meta['title']!r} ({len(meta['title'])} chars), CPU, kernel {'exists (would update)' if exists else 'new'}; would run: {' '.join(cmd)}"
    tries = ctx.state / work.name / "push.attempts"
    tries.parent.mkdir(parents=True, exist_ok=True)
    n = int(tries.read_text()) if tries.exists() else 0
    if n >= PUSH_ATTEMPTS:
        return False, f"push already attempted {n}x; check https://www.kaggle.com/code/{meta['id']} by hand"
    tries.write_text(str(n + 1))
    rc, out = sh(cmd, timeout=600)
    ok = rc == 0 and "error" not in out.lower()
    m = re.search(r"https://www\.kaggle\.com/code/\S+", out)
    if m and m.group(0).rstrip("/").split("/")[-1] != slug_part:
        log(f"WARNING Kaggle assigned {m.group(0)}, not {meta['id']}")
    return ok, f"push exit {rc}: {out[-300:]}"


def do_cron(slug, work, deadline):
    meta = kernel_meta(work)
    end = (deadline or "")[:10] or "2026-12-31"
    m = re.search(r"s\d+e\d+", slug)   # 2027 slugs (playground-predict-rental-price) carry no sXeY: derive it from the deadline
    ep = m.group(0) if m else f"s{int(end[:4]) - 2020}e{int(end[5:7])}"
    subs = {"__SLUG__": slug, "__EP__": ep, "__END__": end, "__WORK__": str(work), "__KERNEL_ID__": meta["id"],
            "__KERNEL_SLUG__": meta["id"].split("/", 1)[1], "__CODE_FILE__": meta["code_file"], "__FOLDER__": work.name}
    label = f"com.alexchilton.{ep}-daily"
    for src, dst in (("daily.sh", f"{ep}_daily.sh"), ("daily_prompt.md", "daily_prompt.md"), ("daily.plist", f"{label}.plist")):
        t = (HERE / "templates" / src).read_text()
        for k, v in subs.items():
            t = t.replace(k, v)
        (work / "tools/cron" / dst).write_text(t)
    os.chmod(work / "tools/cron" / f"{ep}_daily.sh", 0o755)
    return True, f"wrote tools/cron/{ep}_daily.sh, daily_prompt.md, {label}.plist (NOT loaded)"


def readme_for(slug, work, cv):
    meta = kernel_meta(work)
    return (f"# {slug}\n\nKaggle Playground {slug}: https://www.kaggle.com/competitions/{slug}\n"
            f"Started by playground-next/watch_launch.py on {now().strftime('%F %H:%M')} UTC.\n\n"
            f"- Notebook: `kernel/{meta['code_file']}` (built by `tools/make_nb.py`), Kaggle id `{meta['id']}`.\n"
            f"- Day-1 CV (OOF {cv.get('metric')}): blend {cv.get('blend')}, models {cv.get('models')}.\n"
            f"- Daily cron: `tools/cron/` (plist not loaded).\n")


def do_commit(ctx, slug, work):
    cv = json.loads((work / "out/cv.json").read_text()) if (work / "out/cv.json").exists() else {}
    (work / "README.md").write_text(readme_for(slug, work, cv))
    files = [p for p in [work / ".gitignore", work / "README.md", *sorted((work / "tools").rglob("*")), *sorted((work / "kernel").glob("*"))]
             if p.is_file() and "__pycache__" not in p.parts]
    rel = [str(p.relative_to(KAGGLEY)) for p in files]
    if ctx.dry:
        return True, f"dry run, NOT committed; would `git add` {len(rel)} files: {rel}"
    rc, out = sh(["git", "add", "--", *rel], cwd=str(KAGGLEY))
    if rc != 0:
        return False, f"git add exit {rc}: {out}"
    msg = f"{slug}: day-1 notebook, CV {cv.get('blend')} ({cv.get('metric')}), daily cron files (not loaded)"
    rc, out = sh(["git", "commit", "-q", "-m", msg, "--", *rel], cwd=str(KAGGLEY))
    return rc == 0, f"commit exit {rc}: {out[-300:]} (not pushed)"


# ---- the tick -----------------------------------------------------------------------------------------------------


def tick(ctx):
    launched = ctx.state / "launched.json"
    if not ctx.dry:
        if launched.exists():
            return 0      # silent: launched once, done for good
        if now() < START:
            return 0      # silent before the window
        if now() > END:
            if not (ctx.state / "expired").exists():
                ctx.state.mkdir(parents=True, exist_ok=True)
                (ctx.state / "expired").write_text(now().isoformat())
                log(f"ERROR past END {END}: no launch completed; giving up for good")
            return 0
    ctx.state.mkdir(parents=True, exist_ok=True)
    lock = ctx.state / "tick.lock"
    if lock.exists():
        try:
            os.kill(int(lock.read_text()), 0)
            log(f"previous tick PID {lock.read_text()} still running, skipping")
            return 0
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    try:
        return _tick(ctx)
    finally:
        lock.unlink(missing_ok=True)


def _tick(ctx):
    log(f"=== tick ({'DRY RUN' if ctx.dry else 'live'}) pid {os.getpid()}")
    slug, entered, deadline, listed = None, False, None, []
    if ctx.dry:
        shutil.rmtree(ctx.state, ignore_errors=True)     # a dry run always runs every step
        ctx.state.mkdir(parents=True)
    try:
        new, listed = discover(ctx)
        ctx.steps["discover"] = f"newest listed: {[f['slug'] for f in listed[:3]]}; new and active: {new['slug'] if new else 'none'}"
        if new:
            slug, entered, deadline = new["slug"], new["entered"], new["deadline"]
    except Exception as e:
        log(f"ERROR step discover: {e}")
        ctx.errors.append(f"{now().strftime('%F %T')} UTC discover: {e}")
        ctx.steps["discover"] = f"FAILED ({e})"
    if ctx.dry:
        log(f"dry run: using {DRY_SLUG} instead of the discovered {slug}")
        slug, entered = DRY_SLUG, True
        deadline = next((f["deadline"] for f in listed if f["slug"] == DRY_SLUG), None)
    if not slug:
        log("no new active playground-series episode yet")
        write_status(ctx, None)
        return 0
    work = (HERE / "scratch/dryrun" / slug) if ctx.dry else (KAGGLEY / slug)
    work.mkdir(parents=True, exist_ok=True)
    log(f"episode {slug}, work folder {work}, entered={entered}, deadline {deadline}")

    step(ctx, slug, "pages", lambda: do_pages(slug, work))
    if ctx.dry:
        rc, out = sh([PY, "-u", str(HERE / "join.py"), "check", slug], timeout=180)
        last = [l for l in out.splitlines() if "logged in:" in l]
        ctx.steps["join"] = f"dry run, join.py check only: exit {rc} ({last[-1][:150] if last else out[-150:]})"
        log(f"dry run: join skipped; join.py check exit {rc}:\n{out[-1200:]}")
    else:
        step(ctx, slug, "join", lambda: do_join(ctx, slug, entered))
    step(ctx, slug, "folder", lambda: do_folder(work))
    if not step(ctx, slug, "download", lambda: do_download(ctx, slug, work / "data")):
        log("no data yet: the rest waits for the next tick")
        write_status(ctx, slug)
        return 1
    if not step(ctx, slug, "generate", lambda: do_generate(slug, work)):
        write_status(ctx, slug)
        return 1
    write_status(ctx, slug)
    if not step(ctx, slug, "execute", lambda: do_execute(work)):
        write_status(ctx, slug)
        return 1
    sub_ok = step(ctx, slug, "submit", lambda: do_submit(ctx, slug, work))
    push_ok = step(ctx, slug, "push", lambda: do_push(ctx, work))
    step(ctx, slug, "cron", lambda: do_cron(slug, work, deadline))
    step(ctx, slug, "commit", lambda: do_commit(ctx, slug, work))
    write_status(ctx, slug)
    if ctx.dry:
        log("dry run finished; nothing joined, submitted, pushed or committed")
        return 0 if not ctx.errors else 1
    if sub_ok:
        # launched once: the watcher stops for good. A failed push is in the status file for a person to redo.
        (ctx.state / "launched.json").write_text(json.dumps(dict(slug=slug, at=now().isoformat(), push_ok=push_ok, errors=ctx.errors), indent=2))
        log(f"LAUNCHED {slug}; the watcher will exit at once from now on (state/launched.json)")
    else:
        log("submit not done: retrying next tick")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="S6E11, no join/submit/push/commit, work folder scratch/dryrun/")
    ap.add_argument("--now", action="store_true", help="ignore the START time gate (only together with --dry-run)")
    ap.add_argument("--local-data", help="dry run: copy train/test/sample_submission from here instead of downloading")
    a = ap.parse_args()
    if a.now and not a.dry_run:
        ap.error("--now is only for --dry-run")
    ctx = Ctx(a.dry_run, a.local_data)
    sys.exit(tick(ctx))
