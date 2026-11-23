"""Join a Kaggle competition from a dedicated, persistent browser profile (~/.kaggle_bot_profile).

The kaggle CLI cannot accept competition rules, and `kaggle competitions download` fails until they are accepted.
This script clicks the two buttons a person would click.

    .venv/bin/python join.py login            # visible browser at the login page; log in once, then close the window
    .venv/bin/python join.py check <slug>     # headless: logged in yes/no, which join/accept/submit buttons the page shows; clicks nothing
    .venv/bin/python join.py join <slug>      # headless: click Join Competition, then the rules-accept button, then verify with the CLI

Every run saves a screenshot and the page's button texts under logs/join/ so a night-time failure can be read in the morning.
Exit codes: 0 success, 1 failure, 2 not logged in.
"""
import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from playwright.sync_api import TimeoutError as PwTimeout
from playwright.sync_api import sync_playwright

PROFILE = Path.home() / ".kaggle_bot_profile"
HERE = Path(__file__).resolve().parent
SHOTS = HERE / "logs/join"
KAGGLE = str(Path.home() / "Library/Python/3.12/bin/kaggle")
UA = None  # the default Chromium user agent; Kaggle serves the normal page to it

JOIN_RE = re.compile(r"^\s*join (the )?competition\s*$", re.I)
ACCEPT_RE = re.compile(r"i understand and accept|^\s*accept( rules)?\s*$|agree and join", re.I)
ENTERED_RE = re.compile(r"submit predictions?|late submission|^\s*submit\s*$|leave competition", re.I)
SIGNIN_RE = re.compile(r"^\s*(sign in|sign up|log ?in|register)\s*$", re.I)


def log(msg):
    print(f"[{datetime.now().strftime('%F %T')}] {msg}", flush=True)


def open_ctx(p, headless):
    PROFILE.mkdir(exist_ok=True)
    return p.chromium.launch_persistent_context(str(PROFILE), headless=headless, viewport={"width": 1400, "height": 1000})


def button_texts(page):
    """visible buttons and button-like links, as text"""
    out = []
    for loc in page.locator("button, a[role=button], [role=button], a").all():
        try:
            if loc.is_visible():
                t = re.sub(r"\s+", " ", loc.inner_text(timeout=500)).strip()
                if t and len(t) < 60:
                    out.append(t)
        except Exception:
            pass
    return out


def logged_in(ctx, page):
    cookies = {c["name"] for c in ctx.cookies("https://www.kaggle.com")}
    texts = button_texts(page)
    signin_visible = any(SIGNIN_RE.search(t) for t in texts)
    auth_cookie = ".ASPXAUTH" in cookies
    # the page header shows "Login" / "Sign Up" only to anonymous visitors (seen 2026-11-23)
    return (not signin_visible), dict(auth_cookie=auth_cookie, sign_in_button=signin_visible)


def snap(page, tag):
    SHOTS.mkdir(parents=True, exist_ok=True)
    f = SHOTS / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{tag}.png"
    try:
        page.screenshot(path=str(f), full_page=False)
    except Exception as e:
        log(f"screenshot failed: {e}")
    return f


def load(page, url):
    page.goto(url, wait_until="domcontentloaded", timeout=60_000)
    try:
        page.wait_for_load_state("networkidle", timeout=20_000)
    except PwTimeout:
        pass
    page.wait_for_timeout(2500)   # the competition header renders after the data calls


def state(ctx, page, slug):
    load(page, f"https://www.kaggle.com/competitions/{slug}")
    texts = button_texts(page)
    li, why = logged_in(ctx, page)
    return dict(slug=slug, logged_in=li, login_signals=why, url=page.url,
                join_button=[t for t in texts if JOIN_RE.search(t)], accept_button=[t for t in texts if ACCEPT_RE.search(t)],
                entered_buttons=[t for t in texts if ENTERED_RE.search(t)],
                page_says_404=bool(re.search(r"404|can.t find that page", page.title() + " " + page.inner_text("body")[:2000], re.I)))


def cmd_login():
    with sync_playwright() as p:
        ctx = open_ctx(p, headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto("https://www.kaggle.com/account/login", wait_until="domcontentloaded")
        log("log in to Kaggle in the window, then close the window (the whole browser).")
        try:
            ctx.wait_for_event("close", timeout=0)
        except Exception:
            pass
    log(f"browser closed; profile saved in {PROFILE}. Check it with: .venv/bin/python join.py check playground-series-s6e11")
    return 0


def cmd_check(slug):
    with sync_playwright() as p:
        ctx = open_ctx(p, headless=True)
        page = ctx.new_page()
        s = state(ctx, page, slug)
        s["screenshot"] = str(snap(page, f"check-{slug}"))
        ctx.close()
    print(json.dumps(s, indent=2))
    log(f"logged in: {'yes' if s['logged_in'] else 'NO'}; join button: {'yes' if s['join_button'] else 'no'}; "
        f"accept button: {'yes' if s['accept_button'] else 'no'}; already entered: {'yes' if s['entered_buttons'] else 'no'}")
    return 0 if s["logged_in"] else 2


def cli_files_ok(slug):
    r = subprocess.run([KAGGLE, "competitions", "files", slug], capture_output=True, text=True, timeout=120)
    out = (r.stdout + r.stderr).strip()
    ok = r.returncode == 0 and "403" not in out and "rules" not in out.lower() and ".csv" in out
    return ok, out[-800:]


def cmd_join(slug):
    with sync_playwright() as p:
        ctx = open_ctx(p, headless=True)
        page = ctx.new_page()
        s = state(ctx, page, slug)
        log(f"before: {json.dumps(s)}")
        if not s["logged_in"]:
            snap(page, f"join-notloggedin-{slug}")
            log("NOT LOGGED IN: run `.venv/bin/python join.py login` once. Nothing clicked.")
            ctx.close()
            return 2
        if s["entered_buttons"] and not s["join_button"]:
            log("the page already shows submit buttons: already joined, nothing to click")
        else:
            if s["join_button"]:
                page.get_by_role("button", name=JOIN_RE).or_(page.get_by_role("link", name=JOIN_RE)).first.click(timeout=15_000)
                log("clicked Join Competition")
                page.wait_for_timeout(3000)
            # the rules dialog (or rules page) has the accept button
            acc = page.get_by_role("button", name=ACCEPT_RE)
            try:
                acc.first.wait_for(state="visible", timeout=20_000)
                acc.first.click(timeout=15_000)
                log("clicked the rules-accept button")
                page.wait_for_timeout(4000)
            except PwTimeout:
                snap(page, f"join-noaccept-{slug}")
                body = page.inner_text("body")
                if re.search(r"verif(y|ication).{0,40}phone|phone.{0,40}verif", body, re.I):
                    log("the page asks for phone verification: a person must do that")
                log(f"no accept button appeared; buttons now: {button_texts(page)[:40]}")
        s2 = state(ctx, page, slug)
        snap(page, f"join-after-{slug}")
        log(f"after: {json.dumps(s2)}")
        ctx.close()
    ok, out = cli_files_ok(slug)
    log(f"verify `kaggle competitions files {slug}`: {'OK' if ok else 'FAILED'}\n{out}")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("login", "check", "join") or (sys.argv[1] != "login" and len(sys.argv) < 3):
        print(__doc__)
        sys.exit(1)
    t0 = time.time()
    rc = {"login": lambda: cmd_login(), "check": lambda: cmd_check(sys.argv[2]), "join": lambda: cmd_join(sys.argv[2])}[sys.argv[1]]()
    log(f"{sys.argv[1]} done in {time.time() - t0:.0f} s, exit {rc}")
    sys.exit(rc)
