#!/usr/bin/env python3
"""b70 — headless CLI for the B70 model launcher.

Stdlib-only client for launcher.py's localhost JSON API (docs/api.md).
Works with no display, no desktop, and no GUI stack — the same recipes the
windowed app launches, scriptable end to end.

Every command accepts --json for machine-readable output and honors NO_COLOR.
Exit codes: 0 ok · 1 operation error · 2 usage error · 3 daemon unreachable ·
130 interrupted.
"""

import argparse
import difflib
import http.client
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from b70launcher import hardware, launch_errors
from b70launcher.builders.common import ctx_fit, default_gpus, max_ctx
from b70launcher.paths import VERSION as CLI_VERSION
API_TIMEOUT = 15
# /api/stop waits for the container to exit: two docker commands of up to 60 s
# each (runtime.DOCKER_STOP_S) plus the state checks after a timeout.
STOP_TIMEOUT = 180

# ── styling ──────────────────────────────────────────────────────────────

_TTY = sys.stdout.isatty()
_NO_COLOR = bool(os.environ.get("NO_COLOR")) or not _TTY
_JSON = False  # set in main() once args are parsed


def _init_color(no_color):
    global _NO_COLOR, OK, WARN, ERR, DOT
    _NO_COLOR = _NO_COLOR or no_color
    if _NO_COLOR:
        OK, WARN, ERR, DOT = "✓", "!", "✗", "·"


def _c(code, s):
    if _NO_COLOR or not s:
        return s
    return f"\033[{code}m{s}\033[0m"


def bold(s):    return _c("1", s)
def dim(s):     return _c("2", s)
def cyan(s):    return _c("36", s)
def blue(s):    return _c("34", s)
def green(s):   return _c("32", s)
def yellow(s):  return _c("33", s)
def red(s):     return _c("31", s)
def magenta(s): return _c("35", s)


OK = green("✓")
WARN = yellow("!")
ERR = red("✗")
DOT = cyan("·")

BANNER = r"""
  ██████╗ ███████╗ ██████╗
  ██╔══██╗╚════██║██╔═████╗
  ██████╔╝    ██╔╝██║██╔██║
  ██╔══██╗   ██╔╝ ████╔╝██║
  ██████╔╝   ██║  ╚██████╔╝
  ╚═════╝    ╚═╝   ╚═════╝"""


def banner(sub=""):
    print(cyan(bold(BANNER)))
    tag = "headless model launcher for Intel Arc Pro B70"
    print(f"  {dim(tag)}{('  ' + dim('— ') + magenta(sub)) if sub else ''}")
    print()


# ── errors / exits ─────────────────────────────────────────────────────────


class CliError(Exception):
    code = 1


class DaemonDown(CliError):
    code = 3


class AuthError(CliError):
    """Daemon answered but rejected the token — never auto-restart over it."""
    code = 1


class LaunchFailed(CliError):
    """A launch the daemon refused, or that stopped before it was ready.
    `failure` is the daemon's own description (code, title, message, next
    steps, log tail) — this CLI renders it and adds nothing."""

    def __init__(self, failure):
        self.failure = failure or {}
        super().__init__(self.failure.get("error") or "launch failed")


def _failures_of(body):
    """Every failure in a daemon error body: the `failures` list, or the body
    itself when it is one failure."""
    body = body if isinstance(body, dict) else {}
    return body.get("failures") or ([body] if body.get("error_code") else [])


def _print_failure(body, log_tail=True):
    """The daemon's wording, unchanged: each failure's title, its message,
    then each next step; then the last log lines when it carries them."""
    for failure in _failures_of(body):
        print(f"{ERR} {bold(red(failure.get('error_title') or 'Launch failed'))}", file=sys.stderr)
        if failure.get("error"):
            print(wrap(failure["error"], "    "), file=sys.stderr)
        for step in failure.get("error_next") or []:
            print(wrap("→ " + step, "    "), file=sys.stderr)
    tail = (body.get("log_tail") or []) if log_tail else []
    if tail:
        print(dim("  ── last log lines ──"), file=sys.stderr)
        for line in tail:
            print("  " + dim(line.rstrip()), file=sys.stderr)


_FAILURE_KEYS = ("error_code", "error_title", "error_next", "failures", "id", "port",
                 "suggested_port", "exitcode", "log_tail", "elapsed_s", "load_expected_s",
                 "gpu", "free_gpus", "owner", "image", "memory", "cause")


def _failure_json(body, fallback="launch failed"):
    """`--json` object for a failed launch: the daemon's failure fields beside
    `ok` and `error`. The string cause is `error_code`; `code` stays the
    numeric exit code of every other command."""
    body = body if isinstance(body, dict) else {}
    out = {"ok": False, "error": body.get("error") or fallback}
    for key in _FAILURE_KEYS:
        if body.get(key) not in (None, []):
            out[key] = body[key]
    return out


def die(msg, code=1, hint=None):
    if _JSON:
        jprint({"ok": False, "error": msg, "code": code})
    else:
        print(f"{ERR} {red(msg)}", file=sys.stderr)
        if hint:
            print(f"  {dim(hint)}", file=sys.stderr)
    raise SystemExit(code)


def _model_miss(query, cands):
    """Best error wording for an unresolved model query."""
    q = (query or "").lower()
    ambiguous = bool(cands) and any(
        m["id"].lower().startswith(q) or q in m["id"].lower()
        or q in m.get("name", "").lower() for m in cands)
    if ambiguous:
        return (f"ambiguous model {query!r} — be more specific",
                "candidates: " + ", ".join(m["id"] for m in cands[:8]))
    return (f"unknown model {query!r}",
            "try: " + ", ".join(m["id"] for m in cands[:8]))


def jprint(obj):
    print(json.dumps(obj, indent=2, sort_keys=False), flush=True)


# ── daemon client ─────────────────────────────────────────────────────────


def state_dir():
    xdg = os.environ.get("XDG_STATE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "state") / "b70-launcher"


def token_file(port=None):
    override = os.environ.get("B70_TOKEN_FILE")
    if port is None:
        port = urllib.parse.urlparse(os.environ.get("B70_API", "http://127.0.0.1:7570")).port or 7570
    return Path(override) if override else state_dir() / f"token-{int(port)}"


def read_token(port=None):
    tok = os.environ.get("B70_TOKEN")
    if tok:
        return tok.strip()
    try:
        return token_file(port).read_text().strip()
    except OSError:
        return ""


class Client:
    """Token-authenticated JSON client for the launcher daemon."""

    def __init__(self, api=None, token=None, timeout=API_TIMEOUT):
        self.api = (api or os.environ.get("B70_API")
                    or "http://127.0.0.1:7570").rstrip("/")
        u = urllib.parse.urlparse(self.api)
        if u.scheme not in ("http", "https") or not u.hostname:
            die(f"invalid daemon address {self.api!r} — expected http://host:port", code=2)
        self.token = read_token(self.port) if token is None else token
        self.timeout = timeout

    @property
    def port(self):
        return int(urllib.parse.urlparse(self.api).port or 7570)

    def _req(self, method, path, obj=None, timeout=None):
        url = self.api + path
        data = None
        headers = {"X-Launcher-Token": self.token}
        if method == "POST":
            data = json.dumps(obj if obj is not None else {}).encode()
            headers["Content-Type"] = "application/json"
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read() or b"{}")
            except Exception:
                body = {}
            body = body if isinstance(body, dict) else {}
            msg = body.get("error") or f"HTTP {e.code} from launcher"
            if e.code in (401, 403):
                if not self.token:
                    msg += " — no API token found; is the daemon running? (b70 serve)"
                else:
                    msg += " — daemon rejected the API token (check --token / B70_TOKEN)"
                raise AuthError(msg)
            err = CliError(msg)
            err.body = body  # callers may use extra fields the daemon sent
            raise err
        except ValueError as e:
            raise CliError(f"invalid daemon address {self.api!r} ({e})")
        except urllib.error.URLError as e:
            raise DaemonDown(f"launcher daemon unreachable at {self.api} ({e.reason})")
        except (http.client.HTTPException, ConnectionResetError, ConnectionAbortedError):
            # daemon closed the socket mid-request/shutdown — same as unreachable
            raise DaemonDown(f"launcher daemon at {self.api} went away")
        except (TimeoutError, socket.timeout):
            raise DaemonDown(f"launcher daemon at {self.api} timed out")
        try:
            return json.loads(raw or b"{}")
        except ValueError:
            raise CliError(f"{self.api} answered, but not like the launcher "
                           "(reply is not JSON) — check --api / B70_API")

    def get(self, path, timeout=None):
        return self._req("GET", path, timeout=timeout)

    def post(self, path, obj=None, timeout=None):
        return self._req("POST", path, obj, timeout=timeout)

    def alive(self):
        """True only if the API answers. Auth failures propagate — a live
        daemon with a wrong token must NOT trigger autostart (that would
        kill and replace a healthy daemon)."""
        try:
            self.get("/api/state", timeout=3)
            return True
        except DaemonDown:
            return False


def find_launcher():
    """Locate launcher.py (or its wrapper) for auto-starting the daemon."""
    cand = os.environ.get("B70_LAUNCHER")
    if cand:
        return cand
    here = Path(__file__).resolve().parent / "launcher.py"
    if here.is_file():
        return str(here)
    installed = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) \
        / "b70-launcher" / "launcher.py"
    if installed.is_file():
        return str(installed)
    exe = shutil.which("b70-launcher")
    return exe


def start_daemon(port, quiet=False):
    """Spawn launcher.py --no-open detached; wait for its API to come up."""
    launcher = find_launcher()
    if not launcher:
        die("launcher daemon not running and launcher.py not found",
            code=3,
            hint="install via packaging/install.sh, or set B70_LAUNCHER=/path/to/launcher.py")
    logdir = state_dir() / "logs"
    try:
        logdir.mkdir(parents=True, exist_ok=True)
        logf = open(logdir / "daemon.log", "ab")
    except OSError:
        logf = open(os.devnull, "ab")
    argv = [launcher, "--no-open", "--port", str(port)]
    if launcher.endswith(".py"):
        argv = [sys.executable, "-u"] + argv  # -u: daemon.log gets live output
    try:
        subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=logf,
                         stderr=subprocess.STDOUT, start_new_session=True)
    except OSError as exc:
        die(f"could not start launcher daemon: {exc}", code=3)
    if not quiet:
        print(f"{DOT} started launcher daemon (pid detached, log: {logdir}/daemon.log)")
    w = Wait("waiting for daemon api", quiet=quiet).start()
    deadline = time.time() + 30
    try:
        while time.time() < deadline:
            # readiness = the API actually answering — a stale token file or a
            # foreign squatter on the port must not count as "up"
            tok = read_token(port)
            if tok:
                try:
                    Client(api=f"http://127.0.0.1:{port}", token=tok) \
                        .get("/api/state", timeout=2)
                    w.done()
                    return True
                except CliError:
                    w.tick("launching")
            else:
                w.tick("waiting for token")
            time.sleep(0.3)
    finally:
        w.done()
    die("daemon started but did not become ready in 30s",
        code=3, hint=f"check {logdir}/daemon.log")


def daemon_client(gargs, quiet=False):
    """Client bound to a running daemon — auto-starts it unless disabled."""
    c = Client(api=gargs.api, token=gargs.token)
    if c.alive():
        return c
    if gargs.no_autostart:
        raise DaemonDown(f"launcher daemon not running at {c.api}")
    start_daemon(c.port, quiet=quiet or gargs.quiet)
    c = Client(api=gargs.api, token=gargs.token)  # fresh token
    if not c.alive():
        raise DaemonDown(f"launcher daemon not answering at {c.api}")
    return c


# ── catalog helpers ────────────────────────────────────────────────────────


def engines_by_id(recipes):
    return {e["id"]: e for e in recipes.get("engines", [])}


def pick_model(recipes, query):
    """Fuzzy-resolve a model id or name. Returns (model, candidates)."""
    models = recipes.get("models", [])
    if not query:
        return None, models
    q = query.lower().strip()
    for m in models:
        if m["id"].lower() == q:
            return m, models
    pref = [m for m in models if m["id"].lower().startswith(q)]
    if len(pref) == 1:
        return pref[0], models
    sub = [m for m in models
           if q in m["id"].lower() or q in m.get("name", "").lower()]
    if len(sub) == 1:
        return sub[0], models
    if pref or sub:
        return None, pref or sub
    # nothing matched — offer close names
    names = {m["id"]: m for m in models}
    close = difflib.get_close_matches(q, names.keys(), n=3, cutoff=0.5)
    return None, [names[n] for n in close] or models


def pick_engine(model, engine):
    """Resolve the recipe engine for a model: explicit, recommended, or first."""
    recs = model.get("recipes", {})
    if engine:
        if engine in recs:
            return engine
        die(f"model '{model['id']}' has no '{engine}' recipe",
            hint="available: " + ", ".join(recs.keys()))
    rec = model.get("recommended_engine")
    return rec if rec in recs else next(iter(recs), None)


def parse_gpus(val):
    """'0' | '1' | '0,1' | 'both' -> [0], [1], [0,1]."""
    if val is None:
        return None
    v = val.strip().lower()
    if v in ("both", "all", "dual"):
        return [0, 1]
    try:
        gpus = [int(x) for x in v.split(",") if x.strip() != ""]
    except ValueError:
        die(f"invalid --gpus value: {val!r} (use card numbers like 0, 1 or 0,1)", code=2)
    if not gpus or any(not 0 <= g < 8 for g in gpus) or len(set(gpus)) != len(gpus):
        die(f"invalid --gpus value: {val!r} (distinct card numbers 0-7)", code=2)
    return gpus


def parse_ctx(val):
    """Parse a context size in tokens (`65536` or `64K`/`128k` or small K shorthand `64`)."""
    if val is None or val == "":
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip().replace("_", "").replace(",", "")
    m = re.fullmatch(r"(\d+)\s*([kK])?", s)
    if not m:
        raise argparse.ArgumentTypeError(f"invalid context value {val!r} (use e.g. 65536 or 64K)")
    n = int(m.group(1))
    if m.group(2):
        return n * 1024
    if 1 <= n <= 512:
        return n * 1024
    return n


def _preflight_cards(pf):
    """Normalize preflight GPU list (`devices` from daemon, or `cards` from unit tests)."""
    if not isinstance(pf, dict):
        return []
    raw = pf.get("devices")
    if not isinstance(raw, list) or not raw:
        raw = pf.get("cards") or []
    out = []
    for i, c in enumerate(raw):
        if not isinstance(c, dict):
            continue
        idx = c.get("index") if isinstance(c.get("index"), int) else i
        label = c.get("label") or c.get("name") or f"GPU {idx}"
        pci = (c.get("pci") or "").replace("0000:", "")
        if pci and pci in label:
            pci = ""
        busy = bool(c.get("busy"))
        busy_by = (c.get("busy_by") or "").strip()
        if not busy_by and busy:
            procs = c.get("busy_procs") or []
            holders = []
            for p in procs:
                h = p.get("cname") or p.get("exe") or (f"PID {p['pid']}" if p.get("pid") else "")
                if h and h not in holders:
                    holders.append(h)
            busy_by = ", ".join(holders)
        out.append({
            "index": idx,
            "label": label,
            "pci": pci,
            "busy": busy,
            "busy_by": busy_by,
            "accessible": c.get("accessible", c.get("render_access", True)),
            "b70": c.get("b70", True),
            "vram_used_mib": c.get("vram_used_mib"),
            "vram_total_mib": c.get("vram_total_mib"),
            "is_display": bool(c.get("is_display")),
            "drives_display": bool(c.get("drives_display", c.get("is_display"))),
            "desktop_vram_mib": c.get("desktop_vram_mib"),
        })
    return out


def _card_note(card):
    """` · display card (5,213 MiB desktop)` for a card that drives the desktop."""
    if not card.get("drives_display", card.get("is_display")):
        return ""
    desk = card.get("desktop_vram_mib") or 0
    return dim(f" · display card ({desk:,.0f} MiB desktop)" if desk else " · display card")


# Warnings that change what a launch does, said before it starts: which card
# runs the engine (and whether its context fits) and whether the native binary
# the settings name is really the one that runs. Anything else in the plan is
# advice, and the dry run is where advice belongs.


def _launch_warnings(c, model_id, engine, ctx, gpus):
    """The plan's warnings that matter for *this* launch, from the daemon's own
    dry build — so the numbers are the budget the engine will really get."""
    if c is None:
        return []
    cfg = {"model_id": model_id, "engine": engine, "gpus": list(gpus or []), "dry_run": True}
    if ctx:
        cfg["ctx"] = ctx
    try:
        built = c.post("/api/build", cfg, timeout=30)
    except CliError:
        return []
    out = []
    for warning in built.get("warnings") or []:
        if not isinstance(warning, str):
            continue
        display = "drives the desktop" in warning
        if display and "may not fit" not in warning:
            continue
        if display or "llama_bin" in warning:
            out.append(warning)
    return out


def _display_launch_warning(c, model_id, engine, ctx, gpus):
    """The display-card sentence alone (the interactive picker has the cards on
    screen and only needs that one)."""
    return next((w for w in _launch_warnings(c, model_id, engine, ctx, gpus)
                 if "drives the desktop" in w), None)


def _entry_on_port(entries, port):
    """The entry that owns ``port`` now: a live one wins over a stopped,
    exited or failed one left on a port that has been reused."""
    rank = {"running": 0, "starting": 1, "stopping": 2, "stop_failed": 3}
    owners = [e for e in entries if e.get("port") == port and e.get("status") in rank]
    return min(owners, key=lambda e: rank[e["status"]], default=None)


def resolve_rid(client, query, allow_port=True):
    """Map a rid / model name / bare port to a tracked server entry."""
    state = client.get("/api/state")
    running = [e for e in state.get("running", [])
               if e.get("status") != "stopped"]
    if not running:
        return None, state
    if not query:
        if len(running) == 1:
            return running[0], state
        return running, state  # ambiguous — caller reports list
    q = str(query).strip()
    for e in running:
        if e.get("id") == q:
            return e, state
    if allow_port and q.isdigit():
        owner = _entry_on_port(running, int(q))
        if owner:
            return owner, state
    matches = [e for e in running if q.lower() in (e.get("id") or "").lower()
               or q.lower() in (e.get("model") or "").lower()
               or q.lower() in (e.get("model_id") or "").lower()]
    if len(matches) == 1:
        return matches[0], state
    return matches or None, state


def rid_or_die(client, query):
    ent, state = resolve_rid(client, query)
    if isinstance(ent, list):
        die("several servers match — pick one",
            hint="running: " + ", ".join(e["id"] for e in ent))
    if ent is None:
        running = [e["id"] for e in state.get("running", [])
                   if e.get("status") != "stopped"]
        if not running:
            die("no engines running", hint="launch one first: b70 launch <model>")
        die(f"no server matches {query!r}", hint="running: " + ", ".join(running))
    return ent


def engine_models(port, timeout=2):
    """Model ids served by a live engine endpoint (no token needed)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models",
                                    timeout=timeout) as r:
            data = json.loads(r.read() or b"{}")
        return [m.get("id") for m in data.get("data", []) if m.get("id")]
    except Exception:
        return []


# ── output helpers ─────────────────────────────────────────────────────────


def human_gb(mib):
    try:
        return f"{float(mib) / 1024:.1f} GiB"
    except (TypeError, ValueError):
        return "-"


def human_ctx(n):
    """131072 -> '128K', 1048576 -> '1M'; values that are not whole K keep their digits."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return "-"
    if n >= 1048576 and n % 1048576 == 0:
        return f"{n // 1048576}M"
    return f"{n // 1024}K" if n % 1024 == 0 else f"{n:,}"


def validated_ctx(rec):
    """Context the UI preselects: the recipe's validated `ctx_safe`, else `ctx`."""
    return rec.get("ctx_safe") or rec.get("ctx")


def fit_ctx(rec, gpus, pf):
    """The context a recipe's `ctx_fit` table gives for exactly these cards
    (a tier recipe lists one per card set), else None. `pf` is the preflight."""
    devices = (pf or {}).get("devices") or []
    chosen = [devices[g] for g in (gpus or []) if isinstance(g, int) and g < len(devices)]
    fit = ctx_fit(rec, chosen)
    return fit[0] if fit else None


def _pretty_topology(key):
    """`2xb70` -> `2× B70`."""
    count, _, card = key.partition("x")
    return f"{count}× {card.upper()}"


def fmt_dur(s):
    s = int(s or 0)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def term_width():
    """Columns to fit into, or None when output is not a terminal."""
    cols = os.environ.get("COLUMNS", "")
    if cols.isdigit() and int(cols) > 0:
        return int(cols)
    if not _TTY:
        return None
    return shutil.get_terminal_size().columns


def table(rows, headers, aligns=None, drop=()):
    """Borderless padded table; rows are lists of (possibly styled) strings.

    `drop` lists column indexes to leave out, in order, while the table is
    wider than the terminal."""
    aligns = list(aligns or ["<"] * len(headers))
    keep = list(range(len(headers)))

    def widths_for(cols):
        w = {i: len(_strip(headers[i])) for i in cols}
        for row in rows:
            for i in cols:
                if i < len(row):
                    w[i] = max(w[i], len(_strip(str(row[i]))))
        return w

    widths = widths_for(keep)
    limit = term_width()
    for col in drop:
        if limit is None or 2 + sum(widths.values()) + 2 * (len(keep) - 1) <= limit:
            break
        keep.remove(col)
        widths = widths_for(keep)
    out = ["  " + dim("  ".join(headers[i].ljust(widths[i]) for i in keep).rstrip())]
    for row in rows:
        cells = []
        for i in keep:
            cell = str(row[i]) if i < len(row) else ""
            pad = widths[i] - len(_strip(cell))
            cells.append((" " * pad + cell) if aligns[i] == ">" else (cell + " " * pad))
        out.append(("  " + "  ".join(cells)).rstrip())
    return "\n".join(out)


_ansi_re = re.compile(r"\033\[[0-9;]*m")


def _strip(s):
    return _ansi_re.sub("", s)


def wrap(text, indent):
    """Indent text; on a terminal also wrap it to the terminal width."""
    width = term_width()
    if not width:
        return indent + text
    return textwrap.fill(text, width=max(40, width - 1), initial_indent=indent,
                         subsequent_indent=indent, break_on_hyphens=False)


SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


class Wait:
    """Animated braille spinner on a TTY (~90ms frames, drawn by a render
    thread so the animation stays smooth no matter how slow the poll is);
    a status line every 15s when piped to a file."""

    def __init__(self, label, quiet=False):
        self.label = label
        self.quiet = quiet
        self.note = ""
        self.t0 = time.time()
        self._stop = threading.Event()
        self._thr = None
        self._last_line = 0.0

    def start(self):
        if _TTY and not self.quiet:
            self._thr = threading.Thread(target=self._spin, daemon=True)
            self._thr.start()
        return self

    def _spin(self):
        i = 0
        while not self._stop.wait(0.09):
            line = (f"\r  {cyan(SPINNER[i % len(SPINNER)])} {self.label} "
                    f"{dim(fmt_dur(time.time() - self.t0))}  {dim(self.note)}   ")
            sys.stdout.write(line)
            sys.stdout.flush()
            i += 1

    def tick(self, note=""):
        """Update the detail text. Off-TTY, prints a progress line every 15s."""
        self.note = note
        if not _TTY and not self.quiet and time.time() - self._last_line > 15:
            self._last_line = time.time()
            print(f"  {DOT} {self.label} — {fmt_dur(time.time() - self.t0)} {note}")

    def done(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=0.6)
            self._thr = None
        if _TTY:
            sys.stdout.write("\r" + " " * 88 + "\r")
            sys.stdout.flush()


def spin_while(label, fn):
    """Run fn() (a blocking call) under a spinner; returns fn()'s result
    and re-raises its exceptions. Off-TTY it's just the call."""
    if not _TTY:
        return fn()
    w = Wait(label).start()
    box = {}

    def run():
        try:
            box["v"] = fn()
        except Exception as exc:  # noqa: BLE001 — propagated below
            box["e"] = exc

    t = threading.Thread(target=run, daemon=True)
    t.start()
    while t.is_alive():
        t.join(0.05)
    w.done()
    if "e" in box:
        raise box["e"]
    return box.get("v")


def vram_bar(used_gib, total_gib, width=10):
    """Compact VRAM gauge: [██████░░░░] colored by pressure."""
    frac = (used_gib / total_gib) if total_gib else 0.0
    frac = max(0.0, min(1.0, frac))
    fill = round(frac * width)
    bar = "█" * fill + "░" * (width - fill)
    paint = green if frac < 0.70 else yellow if frac < 0.90 else red
    return paint(bar)


def progress_bar(pct, width=28):
    pct = max(0.0, min(100.0, float(pct or 0)))
    fill = int(width * pct / 100)
    return f"[{'█' * fill}{'░' * (width - fill)}] {pct:5.1f}%"


# ── commands ───────────────────────────────────────────────────────────────


def _wait_daemon_gone(g, seconds=10):
    deadline = time.time() + seconds
    while time.time() < deadline and Client(api=g.api, token=g.token).alive():
        time.sleep(0.3)


def cmd_serve(g, a):
    c = Client(api=g.api, token=g.token)
    if c.alive():
        if a.kill:
            # replace it: the old daemon exits, engines keep running and the
            # new daemon adopts them
            c.post("/api/shutdown", {"stop_engines": False})
            _wait_daemon_gone(g)
            if Client(api=g.api, token=g.token).alive():
                die(f"the daemon at {c.api} did not exit in 10s", hint="try again: b70 serve --kill")
        else:
            st = c.get("/api/state")
            if g.json:
                jprint({"ok": True, "already_running": True, "api": c.api,
                        "version": st.get("version"), "token_file": str(token_file(c.port))})
            else:
                print(f"{OK} daemon already running at {cyan(c.api)} "
                      f"(b70-launcher {st.get('version', '?')})")
                print(f"  {dim('open it: b70 open    stop it: b70 down    restart it: b70 serve --kill')}")
            return 0
    port = c.port
    if a.foreground:
        launcher = find_launcher()
        if not launcher:
            die("launcher.py not found", code=3,
                hint="install via packaging/install.sh or set B70_LAUNCHER")
        argv = [launcher, "--no-open", "--fg", "--port", str(port)]
        if launcher.endswith(".py"):
            argv = [sys.executable, "-u"] + argv
        print(f"{DOT} daemon in foreground on {c.api} — Ctrl+C to stop", flush=True)
        os.execvp(argv[0], argv)
    start_daemon(port, quiet=g.quiet)
    c2 = Client(api=g.api, token=g.token)
    st = {}
    try:
        st = c2.get("/api/state")
    except CliError:
        pass
    if g.json:
        jprint({"ok": True, "api": c2.api, "version": st.get("version"),
                "token_file": str(token_file(c2.port)), "daemon_log": str(state_dir() / "logs" / "daemon.log")})
    else:
        print(f"{OK} daemon up at {cyan(c2.api)}  (b70-launcher {st.get('version', '?')})")
        if not g.quiet:
            print(f"  {dim('ui:')} b70 open    {dim('launch:')} b70 launch <model>    {dim('down:')} b70 down")
    return 0


def cmd_down(g, a):
    try:
        c = Client(api=g.api, token=g.token)
        res = c.post("/api/shutdown", {"stop_engines": a.stop_engines})
    except DaemonDown:
        if g.json:
            jprint({"ok": True, "note": "daemon was not running"})
        else:
            print(f"{DOT} daemon not running at {Client(api=g.api).api} — nothing to stop")
        return 0
    if g.json:
        jprint({"ok": res.get("ok", True), "stop_engines": a.stop_engines})
    else:
        extra = " and engines" if a.stop_engines else ""
        print(f"{OK} shutdown requested{extra} — daemon exiting")
    _wait_daemon_gone(g)
    return 0


def _detect_map(client):
    try:
        return client.get("/api/scan").get("matches", {})
    except CliError:
        return {}


# ── model views: one row per model, shared by `list` and the picker ──────

ENGINE_SHORT = {"openvino": "OpenVINO", "vllm": "vLLM", "llamacpp": "llama.cpp",
                "exl3": "EXL3", "strata": "Strata", "xeserve": "xe-serve"}  # same words as the desktop app
STATE_PAINT = {"run": lambda s: bold(green(s)), "ready": green, "download": cyan,
               "need": yellow, "setup": yellow, "none": dim, "hold": dim}
STATE_WIDTH = 13  # "setup needed" / "needs 2 GPUs" fit


def engine_name(recipes, eng):
    if eng in ENGINE_SHORT:
        return ENGINE_SHORT[eng]
    meta = engines_by_id(recipes).get(eng, {})
    return meta.get("tag") or meta.get("label") or eng


def _held(rec):
    return bool((rec.get("operator_hold") or "").strip())


def _running_ids(st):
    return {e["id"] for e in st.get("running", [])
            if e.get("id") and e.get("status") in ("running", "starting")}


def _engine_state(st, matches, model, eng):
    """(key, label): what stands between the user and launching this recipe."""
    rec = model["recipes"][eng]
    det = matches.get(model["id"], {}).get(eng, {})
    if _held(rec):
        return "hold", "on hold"
    if det.get("needs") and not det.get("detected"):
        return "setup", "setup needed"
    need = len(default_gpus(rec))
    usable = [c for c in _preflight_cards(st.get("preflight")) if c["b70"] and c["accessible"]]
    if need > 1 and len(usable) < need:
        return "need", f"needs {need} GPUs"
    if det.get("detected"):
        return "ready", "ready"
    if (rec.get("download") or {}).get("repo"):
        return "download", "download"
    return "none", "not on disk"


def _short_name(model):
    """Name without its family prefix: "Qwen3.8-27B SC5" under "Qwen3.8-27B" -> "SC5"."""
    name, fam = model.get("name") or model["id"], model.get("family") or ""
    return (name[len(fam):].lstrip("- ") or name) if fam and name.startswith(fam) else name


def _model_rows(st, matches, only_engine=None, show_held=False):
    """One row per model, family by family. `engine` is the recipe the row speaks
    for: the recommended one (what `b70 launch <model>` picks) unless `only_engine`."""
    running = _running_ids(st)
    rows = []
    for m in st.get("recipes", {}).get("models", []):
        recs = m.get("recipes") or {}
        engs = [e for e in recs if not only_engine or e == only_engine]
        pool = [e for e in engs if not _held(recs[e])] or (engs if show_held else [])
        if not pool:
            continue
        rec = m.get("recommended_engine")
        eng = rec if rec in pool else pool[0]
        live = any(r.startswith(f"{m['id']}-{e}-") for r in running for e in pool)
        key, label = ("run", "running") if live else _engine_state(st, matches, m, eng)
        held = [e for e in engs if e not in pool] if show_held else []
        rows.append({"model": m, "family": m.get("family") or m.get("name") or m["id"],
                     "engines": [eng] + [e for e in pool if e != eng], "engine": eng, "held": held,
                     "key": key, "label": label, "why": recs[eng].get("why") or ""})
    return rows


def _family_groups(rows):
    """[(family, rows)], families in catalog order, held models last in their family."""
    groups = {}
    for r in rows:
        groups.setdefault(r["family"], []).append(r)
    return [(f, sorted(rs, key=lambda r: r["key"] == "hold")) for f, rs in groups.items()]


def _state_cell(row):
    return STATE_PAINT[row["key"]](row["label"].ljust(STATE_WIDTH))


def _engine_cells(found, row, used):
    """`exl3 ✓ · llamacpp · vllm (held)`: on-disk and held are words, not only colour,
    and the list stops with … before it would overflow the terminal."""
    cells = [(f"{e} ✓", green(f"{e} ✓")) if found.get(e, {}).get("detected") else (e, e)
             for e in row["engines"]]
    cells += [(f"{e} (held)", dim(f"{e} (held)")) for e in row.get("held", [])]
    width = term_width()
    out, size = [], used
    for i, (plain, painted) in enumerate(cells):
        sep = 3 if out else 0
        rest = 4 if i < len(cells) - 1 else 0  # room for " · …"
        if width and size + sep + len(plain) + rest > width - 1 and out:
            out.append("…")
            break
        out.append(painted)
        size += sep + len(plain)
    return " · ".join(out)


def cmd_list(g, a):
    c = daemon_client(g)
    st = c.get("/api/state")
    recipes = st.get("recipes", {})
    matches = _detect_map(c)
    only_eng = a.engine
    if g.json:
        models = recipes.get("models", [])
        if only_eng:
            models = [dict(m, recipes={only_eng: m["recipes"][only_eng]})
                      for m in models if only_eng in m.get("recipes", {})]
            if not models:
                die(f"no recipes match engine '{only_eng}'")
        status = {m["id"]: {e: dict(zip(("state", "label"), _engine_state(st, matches, m, e)))
                            for e in m["recipes"]} for m in models}
        jprint({"catalog_ver": recipes.get("catalog_ver"),
                "models": models,
                "detected": matches, "running": sorted(_running_ids(st)),
                "status": status})
        return 0
    rows = _model_rows(st, matches, only_engine=only_eng, show_held=True)
    if not rows:
        die("no recipes match" + (f" engine '{only_eng}'" if only_eng else ""))
    print(bold(f"  B70 recipes  {dim('catalog ' + str(recipes.get('catalog_ver', '?')))}"))
    idw = max(len(r["model"]["id"]) for r in rows)
    for family, group in _family_groups(rows):
        print(f"\n  {bold(family)}")
        for r in group:
            m = r["model"]
            ctx = human_ctx(validated_ctx(m["recipes"][r["engine"]]))
            lead = f"    {m['id']:<{idw}}  {_state_cell(r)}  {ctx:>7}  "
            print(lead + _engine_cells(matches.get(m["id"], {}), r, len(_strip(lead))))
            if r["why"]:
                print(dim(wrap(r["why"], "      ")))
    print(f"\n  {dim('ctx = validated context   engines: recommended first, ✓ = on disk')}")
    print(f"  {dim('launch one:')} b70 launch <model> [-e engine]   {dim('detail:')} b70 show <model>")
    return 0


def _option_lines(rec):
    """What a recipe's optional switches cost, as the recipe states them —
    the same numbers the plan, the app and `--help` show."""
    out = []
    if rec.get("tier"):
        alias = " (also serves {})".format(", ".join(rec["tier_aliases"])) if rec.get("tier_aliases") else ""
        out.append(f"tier {rec['tier']}{alias}")
    table = {k: v for k, v in (rec.get("ctx_fit") or {}).items() if isinstance(v, int)}
    if table:
        safe = rec.get("ctx_fit_safe") or {}
        cells = []
        for key, value in table.items():
            low = safe.get(key)
            cells.append(f"{_pretty_topology(key)} {human_ctx(value)}" + (f" ({human_ctx(low)} with room to spare)" if low else ""))
        out.append("context by card set, a VRAM fit: " + " · ".join(cells))
    cost = rec.get("vision_cost") or {}
    if rec.get("vision_supported"):
        on = "on" if rec.get("vision") else "off"
        out.append(f"vision encoder: optional ({on} by default; --vision [PATH], --no-vision)"
                   + (f" — {cost['note']}" if cost.get("note") else ""))
    loop = rec.get("loop") or {}
    if loop:
        depths = " or ".join(str(d) for d in loop.get("depths") or [])
        note = f"; recommended on this tier" if loop.get("recommended") else ""
        out.append(f"looped adapter: optional (--loop [DIR], --loop-depth {depths}), about {loop.get('vram_mib')} MiB "
                   f"of VRAM{note}")
    if rec.get("reasoning_effort_options"):
        out.append(f"thinking effort: {' | '.join(rec['reasoning_effort_options'])} "
                   f"(default {rec.get('reasoning_effort')}; --reasoning-effort)")
    return out


def cmd_show(g, a):
    c = daemon_client(g)
    st = c.get("/api/state")
    recipes = st.get("recipes", {})
    eng_meta = engines_by_id(recipes)
    model, cands = pick_model(recipes, a.model)
    if model is None:
        msg, hint = _model_miss(a.model, cands)
        die(msg, hint=hint)
    if a.engine and a.engine not in model.get("recipes", {}):
        die(f"model '{model['id']}' has no '{a.engine}' recipe",
            hint="available: " + ", ".join(model.get("recipes", {})))
    matches = _detect_map(c)
    if g.json:
        jprint({"model": model, "detected": matches.get(model["id"], {})})
        return 0
    print(bold(f"  {model.get('name', model['id'])}  {dim(model['id'])}"))
    if model.get("badge"):
        print(f"  {yellow(model['badge'])}")
    for line in (model.get("blurb"), model.get("recommendation")):
        if line:
            print(dim(wrap(line, "  ")))
    for link in model.get("links") or []:
        url = str(link.get("url") or "")
        if url.startswith("https://"):
            print(f"  {dim(str(link.get('label') or url) + ':')} {cyan(url)}")
    print()
    for eng, rec in model.get("recipes", {}).items():
        if a.engine and eng != a.engine:
            continue
        em = eng_meta.get(eng, {})
        det = matches.get(model["id"], {}).get(eng, {})
        hold = (rec.get("operator_hold") or "").strip()
        star = yellow("★ recommended") if (eng == model.get("recommended_engine") and not hold) else ""
        dmark = green("detected: " + det["path"]) if det.get("detected") else dim("not detected")
        print(f"  {cyan(bold(eng))}  {dim(em.get('tagline', ''))} {star}".rstrip())
        ctx_parts = [f"ctx {human_ctx(validated_ctx(rec))}"
                     + (" validated" if rec.get("ctx_safe") else "")]
        if rec.get("ctx_safe") and rec.get("ctx") and rec["ctx"] != rec["ctx_safe"]:
            ctx_parts.append(f"recipe default {human_ctx(rec['ctx'])}")
        if rec.get("ctx_max"):
            ctx_parts.append(f"max {human_ctx(rec['ctx_max'])}")
        if rec.get("why"):
            print(f"    {rec['why']}")
        print(f"    kind {rec.get('kind', eng)} · " + " · ".join(ctx_parts)
              + (f" · ~{rec['power']}W" if rec.get("power") else ""))
        for note in (rec.get("ctx_note"), rec.get("perf")):
            if note:
                print(dim(wrap(note, "    ")))
        for line in _option_lines(rec):
            print(dim(wrap(line, "    ")))
        print(f"    artifact: {dmark}")
        needs = det.get("needs") or []
        if needs and not det.get("detected"):
            print(f"    {yellow('setup needed:')}")
            for n in needs:
                print(f"      {yellow(n['setting'])} — {dim(n['hint'])}")
        if hold:
            print(f"    {yellow('hold:')} {yellow(hold)}")
        else:
            dl = rec.get("download") or {}
            if dl.get("repo") and not det.get("detected"):
                print(f"    {dim('fetch:')} b70 download {model['id']} -e {eng}")
            print(f"    {dim('launch:')} b70 launch {model['id']} -e {eng}")
        print()
    return 0


def _launchable_engines(model):
    return [eng for eng, rec in (model.get("recipes") or {}).items() if not _held(rec)]


def _ask(prompt):
    """input() for the pickers: Ctrl+C or end of input exits 130; q, quit or exit exits 0."""
    try:
        raw = input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        raise SystemExit(130)
    if raw.lower() in ("q", "quit", "exit"):
        raise SystemExit(0)
    return raw


def _interactive_pick(state, matches, c=None, g=None):
    """TTY-only picker, step 1 and 2: the model, then the engine when there is a choice.
    Returns (model_id, engine)."""
    while True:
        if c is not None:
            try:
                _print_status({"state": state,
                               "metrics": c.get("/api/metrics", timeout=10),
                               "downloads": c.get("/api/downloads")})
                print()
            except Exception:
                pass
        running = [e for e in state.get("running", []) if e.get("status") != "stopped"]
        foreign = (state.get("preflight") or {}).get("foreign") or []
        has_active = bool(running or foreign)
        rows = _model_rows(state, matches)
        if not rows:
            die("no launchable models in catalog")
        groups = _family_groups(rows)
        ordered = [r for _, rs in groups for r in rs]
        names = {id(r): (r["model"].get("name", r["model"]["id"]) if len(rs) == 1 else _short_name(r["model"]))
                 for _, rs in groups for r in rs}
        namew = min(max(len(n) for n in names.values()), 26)
        extra_hint = ", s stops what is running" if has_active else ""
        print(bold("  Pick a model") + dim(f"  (number or name, q to quit{extra_hint})"))
        n, after_family = 0, False
        print()
        for family, rs in groups:
            nested = len(rs) > 1
            if (nested or after_family) and n:
                print()
            if nested:
                print(f"  {bold(family)}")
            after_family = nested
            for r in rs:
                n += 1
                print(f"  {cyan(f'{n:>2}')}  {'  ' * nested}{names[id(r)]:<{namew}}  {_state_cell(r)}".rstrip())
                if r["why"]:
                    print(dim(wrap(r["why"], "      " + "  " * nested)))
        print()
        raw = _ask(f"{bold('model')} [{dim('1')}]{bold(':')} ")
        if raw.lower() in ("s", "stop") and has_active and g is not None:
            cmd_stop(g, argparse.Namespace(rids=[], all=True))
            if c is not None:
                try:
                    state = c.get("/api/state")
                    print()
                    continue
                except Exception:
                    pass
            raise SystemExit(0)
        idx = 0
        if raw:
            if raw.isdigit() and 1 <= int(raw) <= len(ordered):
                idx = int(raw) - 1
            else:
                m, _ = pick_model({"models": [r["model"] for r in ordered]}, raw)
                if not m:
                    die(f"no launchable model matches {raw!r}")
                idx = next(i for i, r in enumerate(ordered) if r["model"] is m)
        break
    row = ordered[idx]
    model, rec_eng = row["model"], row["engine"]
    if len(row["engines"]) == 1:
        return model["id"], rec_eng
    recipes = state.get("recipes", {})
    print(f"\n{bold('  Pick an engine for')} {cyan(model.get('name', model['id']))}{bold(':')}")
    for i, e in enumerate(row["engines"]):
        key, label = _engine_state(state, matches, model, e)
        star = dim("  recommended") if e == model.get("recommended_engine") else ""
        print(f"  {cyan(f'{i + 1:>2}')}  {engine_name(recipes, e):<10}  "
              f"{STATE_PAINT[key](label.ljust(STATE_WIDTH))}{star}".rstrip())
        why = model["recipes"][e].get("why")
        if why:
            print(dim(wrap(why, "      ")))
    raw = _ask(f"{bold('engine')} [{dim('1')}]{bold(':')} ")
    if not raw:
        return model["id"], rec_eng
    if raw.isdigit() and 1 <= int(raw) <= len(row["engines"]):
        return model["id"], row["engines"][int(raw) - 1]
    by_name = {k.lower(): e for e in row["engines"] for k in (e, engine_name(recipes, e))}
    if raw.lower() in by_name:
        return model["id"], by_name[raw.lower()]
    die(f"no engine {raw!r} for {model['id']} (have: "
        f"{', '.join(engine_name(recipes, e) for e in row['engines'])})")


def _wait_detected(c, mid, engine, seconds=60):
    """After a download, the daemon rescans the model folders; a big folder can take
    longer than one /api/scan call waits. Poll until the recipe is found, but only
    when the download actually finished (a declined one returns at once)."""
    if (c.get("/api/downloads") or {}).get(f"{mid}-{engine}", {}).get("state") != "done":
        return False
    deadline = time.time() + seconds
    while True:
        if _detect_map(c).get(mid, {}).get(engine, {}).get("detected"):
            return True
        if time.time() > deadline:
            return False
        time.sleep(1)


def _free_engine_port(st, start=8000):
    """Pick the first free local port starting at `start`, skipping running engines."""
    used = {int(e.get("port")) for e in st.get("running", [])
            if e.get("status") != "stopped" and str(e.get("port", "")).isdigit()}
    for p in range(start, start + 50):
        if p in used:
            continue
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.1)
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


def _blockers_for_gpus(st, gpus):
    """Return [(id, label)] for running servers or foreign workloads using any of `gpus`."""
    gpu_set = set(gpus or [])
    out = []
    seen = set()
    for e in st.get("running", []):
        if e.get("status") == "stopped":
            continue
        egpus = e.get("gpus") if isinstance(e.get("gpus"), list) else []
        if gpu_set.intersection(egpus) and e.get("id") and e["id"] not in seen:
            seen.add(e["id"])
            out.append((e["id"], e["id"]))
    pf = st.get("preflight") or {}
    for f in pf.get("foreign") or []:
        fgpus = f.get("gpus") if isinstance(f.get("gpus"), list) else []
        fid = f.get("id")
        if gpu_set.intersection(fgpus) and fid and fid not in seen:
            seen.add(fid)
            out.append((fid, fid))
    return out


def _interactive_launch_opts(st, model, engine, recipe, a, c=None):
    """The `o` answer: ask for GPU(s), context size and port (whatever the flags left unset)."""
    pf = st.get("preflight") or {}
    cards = _preflight_cards(pf)

    # 1. GPU selection
    if a.gpus is None:
        def_gpus = default_gpus(recipe, pf)
        def_gpu_str = ",".join(map(str, def_gpus))
        if cards:
            print(f"\n{bold('  pick GPU(s) for')} {cyan(model.get('name', model['id']))}"
                  f" {dim('(0, 1, or 0,1 for dual-card):')}")
            for card in cards:
                idx = card["index"]
                label = card["label"]
                pci = card["pci"]
                if card["busy"]:
                    detail = card["busy_by"] or "in use"
                    status = yellow(f"busy ({detail})")
                else:
                    status = green("free")
                rec_mark = (" " + yellow("★ default")) if [idx] == def_gpus else ""
                print(f"  {cyan('[' + str(idx) + ']')} GPU {idx} · {label}"
                      + (f" ({pci})" if pci else "") + f" · {status}{_card_note(card)}{rec_mark}")
            if len(cards) >= 2:
                both_busy = any(card["busy"] for card in cards[:2])
                both_status = yellow("busy") if both_busy else green("free")
                rec_mark = (" " + yellow("★ default")) if def_gpus == [0, 1] else ""
                print(f"  {cyan('[0,1]')} Both GPUs (0,1) · {both_status}{rec_mark}")
        raw_gpu = _ask(f"{bold('gpu')} [{dim(def_gpu_str)}]{bold(':')} ")
        chosen_gpus = parse_gpus(raw_gpu) if raw_gpu else def_gpus
        display_warn = _display_launch_warning(c, model["id"], engine, a.ctx, chosen_gpus)
        if display_warn:
            print(f"  {WARN} {yellow(display_warn)}")

        # Offer to stop blocking workloads if a chosen GPU is busy
        card_by_idx = {card["index"]: card for card in cards}
        busy_chosen = [g_idx for g_idx in chosen_gpus if card_by_idx.get(g_idx, {}).get("busy")]
        if busy_chosen and c is not None:
            blockers = _blockers_for_gpus(st, busy_chosen)
            if blockers:
                names = ", ".join(lbl for _, lbl in blockers)
                g_label = ",".join(map(str, busy_chosen))
                ans = _ask(f"  {WARN} {yellow(f'GPU {g_label} is in use by {names}. Stop it first?')} "
                           f"[{dim('y/N')}]{bold(':')} ").lower()
                if ans in ("y", "yes"):
                    for bid, blabel in blockers:
                        res = c.post("/api/stop", {"id": bid})
                        if res.get("ok"):
                            print(f"  {OK} stopped {bold(blabel)}")
                    time.sleep(0.5)
                    try:
                        st = c.get("/api/state")
                    except Exception:
                        pass
        a.gpus = ",".join(map(str, chosen_gpus))

    # 2. Context size selection
    if a.ctx is None:
        chosen = parse_gpus(a.gpus) or default_gpus(recipe, pf)
        def_ctx = int(fit_ctx(recipe, chosen, pf) or validated_ctx(recipe) or 32768)
        ctx_limit = max_ctx(recipe)
        presets = sorted({p for p in (8192, 16384, 32768, 65536, 98304, 131072, 196608, 262144, def_ctx, ctx_limit)
                          if 512 <= p <= ctx_limit})
        preset_str = " / ".join(human_ctx(p) for p in presets)
        def_ctx_str = human_ctx(def_ctx)
        raw_ctx = _ask(f"{bold('context')} {dim('(' + preset_str + ')')} [{dim(def_ctx_str)}]{bold(':')} ")
        if raw_ctx:
            try:
                a.ctx = parse_ctx(raw_ctx)
            except argparse.ArgumentTypeError as exc:
                die(str(exc), code=2)
        else:
            a.ctx = def_ctx

    # 3. Port selection
    if a.port is None:
        def_port = _free_engine_port(st, 8000)
        raw_port = _ask(f"{bold('port')} [{dim(str(def_port))}]{bold(':')} ")
        if raw_port:
            if not raw_port.isdigit():
                die(f"invalid port: {raw_port!r}", code=2)
            a.port = int(raw_port)
        else:
            a.port = def_port

    return st


def _interactive_confirm(g, c, st, matches, model, engine, recipe, a):
    """Step 3. Stop early when the recipe cannot launch (setup, cards), offer the
    download when the files are missing, then ask once with safe defaults.
    Enter launches, `o` opens the GPU/context/port questions. Returns the state."""
    recipes, pf = st.get("recipes", {}), st.get("preflight") or {}
    name, mid = model.get("name", model["id"]), model["id"]
    key, label = _engine_state(st, matches, model, engine)
    det = matches.get(mid, {}).get(engine, {})
    if key == "setup":
        print(f"\n  {WARN} {bold(name)} needs setup before it can launch:")
        for n in det.get("needs") or []:
            print(f"    {yellow(n['setting'])} — {dim(n['hint'])}")
        print(f"    {dim('details:')} b70 show {mid}")
        raise SystemExit(1)
    if key == "need":
        have = len([x for x in _preflight_cards(pf) if x["b70"] and x["accessible"]])
        print(f"\n  {WARN} {bold(name)} {label}; this machine has {have} usable. {dim('check:')} b70 doctor")
        raise SystemExit(1)
    if key == "download" and not a.dry_run:
        print(f"\n  {bold(name)} {dim('·')} {engine_name(recipes, engine)} is not on disk yet.")
        rc = cmd_download(g, argparse.Namespace(model=mid, engine=engine, cancel=False, dry_run=False,
                                                yes=False, no_wait=False))
        if rc or not _wait_detected(c, mid, engine):
            if not rc:
                print(f"  {dim('Not launched. When the files are in place:')} b70 launch {mid} -e {engine}")
            raise SystemExit(rc)
        st = c.get("/api/state")

    gpus = parse_gpus(a.gpus) or default_gpus(recipe, pf)
    ctx = a.ctx or fit_ctx(recipe, gpus, pf) or validated_ctx(recipe)
    port = a.port or _free_engine_port(st, 8000)
    print(f"\n  {bold('Launch ' + name)} · {engine_name(recipes, engine)}"
          f" · {'GPUs' if len(gpus) > 1 else 'GPU'} {','.join(map(str, gpus))}"
          f" · {human_ctx(ctx) + ' context' if ctx else 'default context'} · port {port}?")
    cards = {x["index"]: x for x in _preflight_cards(pf)}
    busy = [cards[i] for i in gpus if cards.get(i, {}).get("busy")]
    if busy:
        held_by = ", ".join(dict.fromkeys(x["busy_by"] or "another program" for x in busy))
        fix = ("Pick another card with -g, or stop it: b70 stop" if a.gpus
               else "Press o to pick another GPU, or stop it: b70 stop")
        print(f"  {WARN} {yellow('In use by ' + held_by + '.')} {dim(fix)}")
    display_warn = _display_launch_warning(c, model["id"], engine, ctx, gpus)
    if display_warn:
        print(f"  {WARN} {yellow(display_warn)}")
    while True:
        raw = _ask(f"  {dim('[Enter = launch, o = options, q = quit]')} ").lower()
        if raw in ("o", "options"):
            return _interactive_launch_opts(st, model, engine, recipe, a, c=c)
        if not raw:
            a.gpus = a.gpus or ",".join(map(str, gpus))
            a.port = a.port or port
            return st
        print(f"  {dim('Press Enter to launch, o for options, q to quit.')}")


def _print_isolation(iso, prefix):
    """One line on where the engine runs; yellow when nothing separates it from the host."""
    if not iso:
        return
    paint = yellow if iso.get("where") == "host" else green
    print(f"{prefix}{paint(iso.get('summary', ''))}")
    print(dim(wrap(iso.get("detail", ""), " " * len(prefix))))


def _print_plan(out, a):
    """Render a dry-run launch plan."""
    print(bold("  launch plan (dry run — nothing started)"))
    print(f"    id        {out.get('id')}")
    if out.get("detected") is not None:
        det = out.get("detected")
        print(f"    artifact  {green('detected: ' + str(out.get('detected_path'))) if det else yellow('not detected — recipe defaults in use')}")
    endpoint = out.get("endpoint") or f"http://127.0.0.1:{a.port or 8000}/v1"
    print(f"    endpoint  {cyan(endpoint)}")
    if out.get("ctx"):
        print(f"    ctx       {out['ctx']:,}  {dim('· ' + str(out.get('ctx_source') or ''))}")
    _print_isolation(out.get("isolation"), "    runs      ")
    for w in out.get("warnings") or []:
        print(f"    {WARN} {yellow(w)}")
    if out.get("env"):
        print(f"    env       {dim(' '.join(f'{k}={v}' for k, v in list(out['env'].items())[:6]))}")
    print(f"\n  {dim('$')} {out.get('cmd')}")
    if out.get("harness_line"):
        print(f"  {dim('client:')} {out['harness_line']}")


def _load_note(entry):
    """One line on what a starting engine is doing: its phase, or the image
    download that comes before it."""
    if entry.get("status") != "starting":
        return entry.get("phase") or ""
    pull = entry.get("pull")
    if pull and not pull.get("finished"):
        verb = "copying image" if pull.get("mode") == "copy" else "pulling image"
        base = f"{verb} {pull.get('label') or pull.get('image') or ''}"
        if pull.get("pct") is not None:
            base += f" {pull['pct']}%"
        return f"{base} · {pull['detail']}" if pull.get("detail") else base
    note = entry.get("phase") or "loading"
    return note + " · slower than usual" if entry.get("slow_load") else note


def _exit_failure(entry, rid, status):
    """The daemon's description of an engine that stopped; the CLI only fills
    in the cases the daemon cannot have seen (stopped, lost after a restart)."""
    if entry.get("error_code"):
        return entry
    if status == "stopped":
        return {"error_code": "stopped", "error_title": "The launch was stopped",
                "error": f"{rid} was stopped before it was ready."}
    if status == "gone":
        return {"error_code": "daemon_restarted", "error_title": "The launcher daemon restarted",
                "error": f"{rid} is no longer tracked. The launcher daemon probably restarted; "
                         "an engine it started in a container may still be running.",
                "error_next": ["See what is running: `b70 status`.", f"Read its log: `b70 logs {rid}`."]}
    return {"error_code": "engine_exited", "error_title": launch_errors.TITLES["engine_exited"],
            "error": f"{rid} stopped before it was ready (status: {status}).",
            "error_next": [f"Read the log: `b70 logs {rid}`."]}


def _wait_ready(c, rid, timeout, quiet=False):
    """Poll /api/state until the engine's OpenAI endpoint answers.

    The daemon marks an entry 'running' only after GET /v1/models returns 200,
    so reaching that state == serving. Raises LaunchFailed carrying the
    daemon's failure when the engine stops, or the timeout explanation (how
    long, how long it usually takes, how to keep waiting or stop). Off a
    terminal the wait prints a progress line every 15s unless ``quiet``:
    `--json` keeps stdout to the one object."""
    w = Wait(f"loading {rid}", quiet=quiet).start()
    deadline = time.time() + timeout
    entry, note, seen = {}, "", False
    try:
        while True:
            st = c.get("/api/state")
            found = next((e for e in st.get("running", []) if e.get("id") == rid), None)
            seen = seen or found is not None
            entry = found or entry
            status = entry.get("status", "gone") if seen else "starting"
            if status == "running":
                w.done()
                return entry
            if status == "stopped" or status.startswith("exited") or status == "gone":
                w.done()
                raise LaunchFailed(_exit_failure(entry, rid, status))
            if time.time() >= deadline:
                w.done()
                raise LaunchFailed(launch_errors.load_timeout(entry, timeout).as_dict())
            note = _load_note(entry) or note or "starting"
            w.tick(note)
            time.sleep(1.2)
    except KeyboardInterrupt:
        w.done()
        print(f"\n{WARN} interrupted — {bold(rid)} is still loading in the background")
        print(f"  {dim('watch:')} b70 logs {rid} -f   {dim('status:')} b70 status   {dim('stop:')} b70 stop {rid}"
              f"   {dim('wait again:')} b70 launch <model> --attach")
        raise SystemExit(130)


def _pull_cost_line(body):
    """The sizes a yes commits to, for the question: the download, the estimate
    unpacked and what is free where it lands."""
    def size(key):
        value = body.get(key)
        return launch_errors.human_bytes(value) if isinstance(value, (int, float)) else ""

    if body.get("copy_from") is not None:
        text = size("unpacked_bytes") or "the image"
        # what the copy writes is a measurement; an estimate says so out loud
        return text + (" (estimate)" if body.get("estimate") else "")
    text = size("compressed_bytes") or "the image"
    if size("unpacked_bytes"):
        text += f", about {size('unpacked_bytes')} on disk"
    if size("free_bytes"):
        text += f", {size('free_bytes')} free there"
    return text


def _ask_to_pull(body, g):
    """A missing engine image is never pulled behind the user's back: on a
    terminal, show what is missing — the download, the space it takes and the
    free space where it lands — and ask; scripts need --pull.

    Not asked when ``disk_ok`` is false: the yes relaunches with ``--pull``,
    which the daemon answers with ``disk_low`` — the question would offer a
    command the launcher refuses. The failure already carries the ways to make
    room, and ``--pull-anyway`` is the explicit override."""
    if (body.get("error_code") != "image_not_pulled" or body.get("disk_ok") is False
            or g.json or not (sys.stdin.isatty() and _TTY)):
        return False
    _print_failure(body)
    verb = "Copy" if body.get("copy_from") is not None else "Download"
    try:
        answer = input(f"  {bold(verb + ' ' + _pull_cost_line(body) + ' now, then launch?')} [y/N] ")
    except EOFError:
        answer = ""
    return answer.strip().lower() in ("y", "yes", "s", "si", "sí")


def cmd_launch(g, a):
    c = daemon_client(g)
    st = c.get("/api/state")
    recipes = st.get("recipes", {})
    matches = _detect_map(c)

    cfg = {}
    target = a.model
    custom_path = a.path
    interactive = False
    if target and not custom_path and ("/" in target or target.startswith("~")):
        if Path(target).expanduser().exists():
            custom_path, target = target, None  # `b70 launch ./model.gguf`
        else:
            die(f"artifact not found on disk: {target!r}",
                hint="check the path (or use --path); to pick a recipe: b70 list")

    if custom_path:
        cfg["model_id"] = "__custom__"
        cfg["custom_path"] = custom_path
        engine = a.engine
        if not engine:
            p = Path(custom_path).expanduser()
            if p.is_file() and p.suffix.lower() == ".gguf":
                engine = "llamacpp"
            elif p.is_dir():
                try:
                    if any(f.name.startswith("openvino_language_model.") for f in p.iterdir()):
                        engine = "openvino"
                except OSError:
                    pass
                engine = engine or "vllm"
            else:
                engine = engine or "llamacpp"
        cfg["engine"] = engine
        model_disp = Path(custom_path).name
        recipe = {}
    else:
        if not target:
            if not sys.stdin.isatty():
                die("b70 launch needs a model id (or --path for a custom artifact)",
                    hint="see: b70 list")
            interactive = True
            target, eng = _interactive_pick(st, matches, c=c, g=g)
            if not a.engine:
                a.engine = eng
        model, cands = pick_model(recipes, target)
        if model is None:
            msg, hint = _model_miss(target, cands)
            die(msg, hint=hint)
        engine = pick_engine(model, a.engine)
        recipe = model["recipes"].get(engine, {})
        if interactive:
            st = _interactive_confirm(g, c, st, matches, model, engine, recipe, a)
        cfg["model_id"] = model["id"]
        cfg["engine"] = engine
        model_disp = model.get("name", model["id"])

    effort = getattr(a, "reasoning_effort", None)
    if effort == "off" and recipe.get("kind") != "xeserve":
        effort = "none"  # the word the other engines' settings use
    for k, v in (("ctx", a.ctx), ("port", a.port), ("slots", a.slots),
                 ("kv", a.kv), ("power", a.power), ("prefill", getattr(a, "prefill", None)),
                 ("cache", getattr(a, "cache", None)),
                 ("reasoning_effort", effort),
                 ("vision", getattr(a, "vision", None)),
                 ("loop", getattr(a, "loop", None)), ("loop_depth", getattr(a, "loop_depth", None))):
        if v is not None:
            cfg[k] = v
    if a.ctx is None and recipe.get("ctx_safe"):
        cfg["ctx"] = recipe["ctx_safe"]  # same validated context the UI preselects
    ctx_limit = max_ctx(recipe)
    for name, val, lo, hi in (("port", a.port, 1, 65535),
                              ("slots", a.slots, 1, 128),
                              ("ctx", a.ctx, 512, ctx_limit)):
        if val is not None and not lo <= val <= hi:
            die(f"--{name} {val} out of range ({lo}–{hi})", code=2)
    gpus = parse_gpus(a.gpus)
    if gpus is None:
        gpus = default_gpus(recipe, st.get("preflight"))
    cfg["gpus"] = gpus
    if a.mtp is not None:
        cfg["mtp"] = a.mtp
    if a.use_docker is not None:
        cfg["use_docker"] = a.use_docker
    if a.extra:
        cfg["extra"] = a.extra
    if a.env:
        for item in a.env:
            if "=" not in item:
                die(f"-E expects NAME=value (got {item!r})", code=2)
        cfg["extra_env"] = "\n".join(a.env)
    port = int(cfg.get("port") or 8000)
    rid_guess = f"{cfg['model_id']}-{cfg['engine']}-{port}"

    # already serving? short-circuit before POST (which would spawn a terminal).
    # `--attach` on an engine that is still loading waits for it instead.
    attached = None
    if not a.dry_run:
        prev = next((e for e in st.get("running", [])
                     if e.get("id") == rid_guess
                     and e.get("status") in ("running", "starting")), None)
        if prev and getattr(a, "attach", False) and prev.get("status") == "starting" and not a.no_wait:
            attached = prev
        elif prev:
            if g.json:
                jprint({"id": rid_guess, "already_running": True,
                        "endpoint": prev.get("endpoint"), "status": prev.get("status")})
            else:
                print(f"{DOT} {bold(rid_guess)} is already {prev.get('status')}")
                print(f"  {dim('endpoint:')} {prev.get('endpoint')}   {dim('open:')} b70 open {port}")
            return 0
        # said before anything starts: a display card leaves less VRAM than the
        # recipe was tuned for, and the free card is named
        if attached is None:
            for warning in _launch_warnings(c, cfg["model_id"], cfg["engine"],
                                            cfg.get("ctx"), gpus):
                print(f"  {WARN} {yellow(warning)}",
                      file=sys.stderr if g.json else sys.stdout)


    if a.dry_run:
        cfg["dry_run"] = True
    cfg["no_test"] = bool(getattr(a, "no_test", False))
    if getattr(a, "pull", False):
        cfg["pull"] = True
    if getattr(a, "pull_anyway", False):
        cfg["pull"] = True
        cfg["pull_anyway"] = True

    if attached is not None:
        rid = attached["id"]
        out = {"id": rid, "status": "starting"}
        if not g.json:
            print(f"{DOT} {bold(rid)} is already loading — waiting for it")
    else:
        try:
            try:
                out = spin_while("preparing launch", lambda: c.post("/api/launch", cfg, timeout=60))
            except CliError as first:
                if not _ask_to_pull(getattr(first, "body", None) or {}, g):
                    raise
                cfg["pull"] = True
                out = spin_while("preparing launch", lambda: c.post("/api/launch", cfg, timeout=60))
        except CliError as exc:
            body = getattr(exc, "body", None) or {}
            if (not body.get("error_code") and not g.json and "not detected" in str(exc).lower()
                    and recipe.get("download")):
                # a daemon without the failure fields: keep the old hint
                print(f"{ERR} {red(str(exc))}", file=sys.stderr)
                print(f"  {dim('get the artifact first:')} b70 download {cfg['model_id']} -e {cfg['engine']}",
                      file=sys.stderr)
                return 1
            if g.json:
                jprint(_failure_json(body, str(exc)))
                return 1
            if body.get("error_code"):
                _print_failure(body)
                return 1
            die(str(exc))
        if out.get("error"):
            if g.json:
                jprint({"ok": False, **out})
                return 1
            if out.get("error_code"):
                _print_failure(out)
                return 1
            die(out["error"])
        rid = out.get("id") or rid_guess
    if a.dry_run:
        if g.json:
            jprint(out)
        else:
            _print_plan(out, a)
        return 0

    if g.json or attached is not None:
        # keep JSON mode quiet — the object below is the contract; an attached
        # wait already said what it is waiting for
        pass
    else:
        print(f"{OK} launch accepted: {bold(rid)}")
        ctx_disp = human_ctx(cfg["ctx"]) if cfg.get("ctx") else "recipe default"
        print(f"  {dim('model')} {model_disp} · {cfg['engine']} · ctx {ctx_disp}"
              f" · gpu{','.join(map(str, gpus))}")
        _print_isolation(out.get("isolation"), "  runs  ")
        if out.get("harness_line"):
            print(f"  {dim('client:')} {out['harness_line']}")

    if a.no_wait:
        if g.json:
            jprint({"id": rid, "status": "starting", "endpoint": f"http://127.0.0.1:{port}/v1"})
        else:
            print(f"  {dim('not waiting —')} b70 status {dim('to check,')} b70 logs {rid} -f {dim('to tail')}")
        return 0

    try:
        ent = _wait_ready(c, rid, a.timeout, quiet=g.json or g.quiet)
    except LaunchFailed as exc:
        body = exc.failure or {}
        # An entry that stopped for a missing engine image (the isolated EXL3
        # daemon is only up during a launch, so the pre-check could not ask)
        # gets the same question here: a download is never taken quietly.
        if (attached is None and not cfg.get("pull")
                and body.get("error_code") == "image_not_pulled" and _ask_to_pull(body, g)):
            cfg["pull"] = True
            try:
                out = spin_while("preparing launch", lambda: c.post("/api/launch", cfg, timeout=60))
            except CliError as again:
                if g.json:
                    jprint(_failure_json(getattr(again, "body", None) or {}, str(again)))
                    return 1
                _print_failure(getattr(again, "body", None) or {})
                return 1
            if out.get("error_code"):
                if g.json:
                    jprint(_failure_json(out, out.get("error") or "launch failed"))
                else:
                    _print_failure(out)
                return 1
            rid = out.get("id") or rid
            try:
                ent = _wait_ready(c, rid, a.timeout, quiet=g.json or g.quiet)
            except LaunchFailed as stopped:
                if g.json:
                    jprint(dict(_failure_json(stopped.failure, str(stopped)), id=rid))
                    return 1
                _print_failure(stopped.failure)
                return 1
        else:
            if g.json:
                jprint(dict(_failure_json(exc.failure, str(exc)), id=rid))
                return 1
            _print_failure(exc.failure)
            return 1
    except CliError as exc:
        # the daemon itself stopped answering; the engine is not this CLI's to judge
        if g.json:
            jprint({"id": rid, "ok": False, "error": str(exc)})
            return 1
        print(f"{ERR} {red(str(exc))}", file=sys.stderr)
        print(f"  {dim('the engine keeps loading on its own — check:')} b70 status", file=sys.stderr)
        return 1

    endpoint = ent.get("endpoint") or f"http://127.0.0.1:{port}/v1"
    load_s = ent.get("load_s")
    served = ent.get("served_name") or ent.get("model") or model_disp
    test = ent.get("test") or {}
    if not getattr(a, "no_test", False):
        deadline = time.monotonic() + 130
        while test.get("state") in ("pending", "running") and time.monotonic() < deadline:
            time.sleep(.5)
            fresh = c.get("/api/servers")
            current = next((e for e in fresh.get("running", []) if e.get("id") == rid), None)
            if current is None or current.get("status") != "running":
                die("Server stopped before its answer check completed.")
            test = current.get("test") or {}
        if test.get("state") != "passed":
            die(test.get("error") or "Answer check did not finish. Inspect the server logs.")
    if g.json:
        jprint({"id": rid, "ok": True, "endpoint": endpoint, "load_s": load_s,
                "port": port, "model": served, "test": test})
    else:
        print(f"{OK} {green(bold('serving'))} {bold(rid)}"
              + (f"  {dim('ready in ' + fmt_dur(load_s))}" if load_s else ""))
        print(f"  {dim('endpoint')}  {cyan(endpoint)}")
        print(f"  {dim('export')}    OPENAI_BASE_URL={endpoint}")
        print(f"  {dim('         ')}  OPENAI_API_KEY=local-b70")
        if test.get("state") == "passed":
            print(f"  {OK} answered in {test.get('elapsed_s')}s")
            if test.get("warning"):
                print(f"  {WARN} {yellow(test['warning'])}")
        print(f"  {dim('next')}      b70 test {rid} · b70 open {port} · b70 stop {rid}")
    if a.open:
        _open_url(f"http://127.0.0.1:{port}", g, label="engine")
    return 0


def _stop_pool(st, everything):
    """Ids `b70 stop` acts on when no name is given. An engine that is up (or
    loading) and foreign GPU workloads are the targets; an entry that is
    stopping or could not stop is one only when nothing else is, or with
    --all, so a stuck leftover never hides the engine you mean."""
    running = st.get("running", [])
    live = [e["id"] for e in running if e.get("status") in ("running", "starting")]
    stuck = [e["id"] for e in running if e.get("status") in ("stopping", "stop_failed")]
    foreign = [f["id"] for f in ((st.get("preflight") or {}).get("foreign") or [])
               if f.get("id") and f["id"] not in live + stuck]
    if everything:
        return live + stuck + foreign
    return (live + foreign) or stuck


def _resolve_stop_target(st, query):
    running = [e for e in st.get("running", []) if e.get("status") != "stopped"]
    foreign = (st.get("preflight") or {}).get("foreign") or []
    active = [e["id"] for e in running] + [f["id"] for f in foreign if f.get("id") and f["id"] not in {e["id"] for e in running}]
    if not active:
        die("no engines running", hint="launch one first: b70 launch <model>")
    q = str(query or "").strip()
    if not q:
        pool = _stop_pool(st, False)
        if len(pool) == 1:
            return pool[0]
        die("several servers match — pick one",
            hint="active: " + ", ".join(pool) + "  (or pass --all)")
    for e in running:
        if e.get("id") == q:
            return e["id"]
    owner = _entry_on_port(running, int(q)) if q.isdigit() else None
    if owner:
        return owner["id"]
    q_pid = q[4:] if q.startswith("pid:") else q
    for f in foreign:
        if f.get("id") == q or f.get("cname") == q or (q_pid.isdigit() and f.get("pid") == int(q_pid)):
            return f["id"]
    ql = q.lower()
    matches = [e["id"] for e in running if ql in (e.get("id") or "").lower()
               or ql in (e.get("model") or "").lower()
               or ql in (e.get("model_id") or "").lower()]
    for f in foreign:
        fid = f.get("id") or ""
        if fid not in matches and (ql in fid.lower() or ql in (f.get("image") or "").lower() or ql in (f.get("exe") or "").lower()):
            matches.append(fid)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        die("several servers match — pick one", hint="candidates: " + ", ".join(matches))
    die(f"no server matches {query!r}", hint="active: " + ", ".join(active))


def _still_up(c, rid):
    """True unless the daemon answers and shows ``rid`` gone or stopped."""
    try:
        st = c.get("/api/state")
    except CliError:
        return True
    ids = {e["id"] for e in st.get("running", []) if e.get("status") != "stopped"}
    ids |= {f["id"] for f in ((st.get("preflight") or {}).get("foreign") or []) if f.get("id")}
    return rid in ids


def cmd_stop(g, a):
    c = daemon_client(g)
    st = c.get("/api/state")
    ids = []
    if a.all or not a.rids:
        active = _stop_pool(st, a.all)
        if not active:
            if g.json:
                jprint({"stopped": [], "failed": []})
            else:
                print(f"{DOT} nothing running")
            return 0
        ids = active if a.all or len(active) == 1 else [_resolve_stop_target(st, None)]
    else:
        for q in a.rids:
            ids.append(_resolve_stop_target(st, q))
    stopped, failed = [], []
    for rid in ids:
        try:
            res = c.post("/api/stop", {"id": rid}, timeout=STOP_TIMEOUT)
            (stopped if res.get("ok") else failed).append(rid)
        except DaemonDown:
            # the daemon may still be stopping it after this client gave up:
            # report what is true now, not that the wait ended
            (failed if _still_up(c, rid) else stopped).append(rid)
        except CliError:
            failed.append(rid)
    if g.json:
        jprint({"stopped": stopped, "failed": failed})
    else:
        for rid in stopped:
            print(f"{OK} stopped {bold(rid)}")
        for rid in failed:
            print(f"{ERR} could not stop {rid}", file=sys.stderr)
    return 0 if not failed else 1


def _gpu_rows(metrics):
    rows = []
    for p in metrics.get("power", []) or []:
        # the # column already carries the index — drop the "GPU 0 " prefix
        name = re.sub(r"^GPU\s*\d+\s*", "", p.get("name") or "") or "GPU"
        rows.append([
            str(p.get("index")),
            name,
            f"{p['watts']:.0f}W" if p.get("watts") is not None else "-",
            f"{p['cap_w']}W" if p.get("cap_w") else "-",
            f"{p['temp_c']}°C" if p.get("temp_c") is not None else "-",
            f"{p['util_pct']}%" if p.get("util_pct") is not None else "-",
            (f"{vram_bar(p['vram_used_gb'], p['vram_total_gb'])} "
             f"{p['vram_used_gb']:.1f}/{p['vram_total_gb']:.0f} GiB"
             if p.get("vram_used_gb") is not None and p.get("vram_total_gb")
             else "-"),
        ])
    return rows


def _dl_note(d):
    """'12.3 MiB/s · 4m10s left' from a downloads entry (speed B/s, eta s)."""
    parts = []
    if d.get("speed"):
        parts.append(f"{float(d['speed']) / 1048576:.1f} MiB/s")
    if d.get("eta") is not None:
        parts.append(f"{fmt_dur(d['eta'])} left")
    return " · ".join(parts)


def _status_payload(c):
    return {"state": c.get("/api/state"),
            "metrics": c.get("/api/metrics", timeout=10),
            "downloads": c.get("/api/downloads")}


def _status_word(entry):
    """The STATUS cell: what a starting engine is doing (phase or image
    download), or why an exited one stopped."""
    status = entry.get("status", "?")
    if status == "starting":
        pull = entry.get("pull")
        if pull and not pull.get("finished"):
            pct = f" {pull['pct']}%" if pull.get("pct") is not None else ""
            verb = "copying image" if pull.get("mode") == "copy" else "pulling image"
            return "starting · " + verb + pct
        return "starting · " + (entry.get("phase") or "loading")
    if status == "exited" and entry.get("error_title"):
        return "exited · " + entry["error_title"]
    phase = entry.get("phase")
    return status + (f" · {phase}" if phase and phase != status else "")


def _print_status(payload):
    st, metrics, dls = payload["state"], payload["metrics"], payload["downloads"]
    ver = st.get("version", "?")
    cat = st.get("recipes", {}).get("catalog_ver", "?")
    running = [e for e in st.get("running", [])
               if e.get("status") != "stopped"]
    foreign = (st.get("preflight") or {}).get("foreign") or []
    print(bold(f"  b70-launcher {ver}  {dim('catalog ' + str(cat))}"))

    gpu_rows = _gpu_rows(metrics)
    if gpu_rows:
        print(table(gpu_rows, ["#", "GPU", "DRAW", "CAP", "TEMP", "BUSY", "VRAM"],
                    aligns=["<", "<", ">", ">", ">", ">", ">"], drop=(1, 3)))
    else:
        print(f"  {dim('no GPU telemetry')}")

    if running:
        rows = []
        for e in running:
            m = metrics.get(e["id"], {}) or {}
            status = e.get("status", "?")
            word = _status_word(e)
            s_disp = green(word) if status == "running" else \
                red(word) if status.startswith("exited") or status == "stop_failed" else yellow(word)
            load = fmt_dur(e["load_s"]) if e.get("load_s") else "-"
            toks = m.get("tok_s")
            rows.append([
                e["id"], str(e.get("port") or "-"), s_disp, load,
                f"{toks:.1f} t/s" if toks else "-",
                f"{int(m.get('requests', e.get('requests', 0)) or 0):,}",
                f"{int(m.get('tokens_in', e.get('tokens_in', 0)) or 0):,}/{int(m.get('tokens_out', e.get('tokens_out', 0)) or 0):,}",
            ])
        print()
        print(table(rows, ["SERVER", "PORT", "STATUS", "LOAD", "RATE", "REQS", "TOK IN/OUT"],
                    drop=(3, 4)))
        # an entry that is stopping or could not stop still holds its port and
        # cards: name what it blocks and the command that clears it
        for e in running:
            if e.get("status") in ("stopping", "stop_failed"):
                holds = f"port {e.get('port')}" + "".join(f", GPU {g}" for g in e.get("gpus") or [])
                why = ("could not be stopped and still runs" if e["status"] == "stop_failed"
                       else "is being stopped and has not exited yet")
                print(f"  {yellow('blocks ' + holds)}: {e['id']} {why} — "
                      f"{bold(e.get('clear_cmd') or 'b70 stop ' + e['id'])}")

    if foreign:
        f_rows = []
        for f in foreign:
            gpus_s = ",".join(str(g) for g in f.get("gpus", []))
            if f.get("kind") == "container":
                pids_s = ",".join(str(p) for p in (f.get("pids") or [])[:2])
                detail = (f.get("image") or "docker") + (f" (PID {pids_s})" if pids_s else "")
            else:
                detail = f"{f.get('exe', 'process')} (PID {f.get('pid')})"
            f_rows.append([f["id"], yellow(f"external {f.get('kind', 'workload')}"),
                           f"gpu {gpus_s}", detail])
        print()
        print(table(f_rows, ["EXTERNAL WORKLOAD", "STATUS", "GPUS", "DETAIL"], drop=(3,)))
        stop_cmd = f"b70 stop {foreign[0]['id']}" if len(foreign) == 1 and not running else "b70 stop --all"
        print(f"  {dim('stop external GPU workload:')} {stop_cmd}")

    if not running and not foreign:
        print(f"  {dim('no engines running —')} b70 launch <model>")

    active = {k: v for k, v in (dls or {}).items()
              if v.get("state") in ("queued", "resolving", "downloading")}
    for did, d in active.items():
        print(f"  {cyan('↓')} {did}  {progress_bar(d.get('pct', 0))}  {dim(_dl_note(d))}")


def _status_json(payload):
    """One stable machine envelope for both `status` and `monitor`."""
    st = payload["state"]
    running = [e for e in st.get("running", [])
               if e.get("status") != "stopped"]
    foreign = (st.get("preflight") or {}).get("foreign") or []
    return {"version": st.get("version"),
            "catalog_ver": st.get("recipes", {}).get("catalog_ver"),
            "running": running,
            "foreign": foreign,
            "metrics": payload["metrics"],
            "downloads": payload["downloads"]}


def cmd_status(g, a):
    c = daemon_client(g)
    payload = _status_payload(c)
    if g.json:
        jprint(_status_json(payload))
    else:
        _print_status(payload)
    return 0


def cmd_monitor(g, a):
    c = daemon_client(g)
    if a.once or (not _TTY and not a.follow):
        payload = _status_payload(c)
        (lambda p: jprint(_status_json(p)) if g.json else _print_status(p))(payload)
        return 0
    try:
        while True:
            payload = _status_payload(c)
            if not g.json:
                if _TTY:
                    print("\033[H\033[2J", end="")
                else:
                    print("── " + time.strftime("%H:%M:%S") + " " + "─" * 40)
                _print_status(payload)
                print(f"\n  {dim('refresh 1.5s — Ctrl+C to exit')}", flush=True)
            else:
                jprint(_status_json(payload))
            time.sleep(1.5)
    except KeyboardInterrupt:
        return 0


def cmd_logs(g, a):
    c = daemon_client(g)
    rid = rid_or_die(c, a.rid)["id"]
    result = c.get(f"/api/logs?id={urllib.parse.quote(rid)}")
    if g.json:
        jprint(result)
        return 0
    for line in result.get("lines", [])[-a.lines:]:
        print(line)
    offset = result["offset"]
    if a.follow:
        try:
            while True:
                time.sleep(1.5)
                result = c.get(f"/api/logs?id={urllib.parse.quote(rid)}&offset={offset}")
                for line in result.get("lines", []):
                    print(line, flush=True)
                offset = result["offset"]
        except KeyboardInterrupt:
            pass
    return 0


def cmd_test(g, a):
    c = daemon_client(g)
    q = a.rid
    prompt_parts = []
    if q and str(q).isdigit():
        port = int(q)
        rid = None
    else:
        ent, state = resolve_rid(c, q)
        if isinstance(ent, list):
            die("several servers match — pick one",
                hint="running: " + ", ".join(e["id"] for e in ent))
        if ent is None:
            # unresolved selector: with exactly one engine up, the first
            # positional is more likely the prompt than a server id
            running = [e for e in state.get("running", [])
                       if e.get("status") in ("running", "starting")]
            if q and len(running) == 1:
                ent = running[0]
                prompt_parts.append(q)
            elif not running:
                die("no engines running", hint="launch one first: b70 launch <model>")
            else:
                die(f"no server matches {q!r}" if q else "several servers are running — pick one",
                    hint="running: " + ", ".join(e["id"] for e in running))
        port = ent.get("port")
        rid = ent["id"]
    if a.prompt:
        prompt_parts.append(a.prompt)
    prompt = " ".join(prompt_parts) or "Reply with exactly B70-OK."
    try:
        out = spin_while(
            f"{rid or 'port ' + str(port)} thinking",
            lambda: c.post("/api/test_prompt",
                           {"port": port, "prompt": prompt, **({"id": rid} if rid else {})},
                           timeout=130))
    except CliError as exc:
        die(str(exc), hint=None if rid else
            f"check that a model is running on port {port}: b70 status")
    if g.json:
        jprint(out)
        return 0 if out.get("ok") else 1
    if not out.get("ok"):
        print(f"{ERR} {red(out.get('error', 'request failed'))}", file=sys.stderr)
        if rid:
            print(f"  {dim('engine log:')} b70 logs {rid}", file=sys.stderr)
        else:
            print(f"  {dim(f'check that a model is running on port {port}: b70 status')}",
                  file=sys.stderr)
        return 1
    toks = out.get("tokens") or 0
    lat = out.get("elapsed_s") or 0
    rate = f"{toks / lat:.1f} tok/s end to end, includes the wait for the first token" if lat else "-"
    print(f"{OK} {bold(rid or 'port ' + str(port))} answered in {lat}s ({toks} tok, {rate})")
    print(f"  {dim('model:')} {out.get('model')}")
    if out.get("warning"):
        print(f"  {WARN} {yellow(out['warning'])}")
    print()
    print(out.get("answer", ""))
    if getattr(a, "show_thinking", False) and out.get("reasoning"):
        print("\nReasoning:\n" + out["reasoning"])
    return 0


DL_TITLES = {
    "space": "Not enough disk space", "gated": "This model asks you to accept its terms first",
    "auth": "Hugging Face sign-in needed", "offline": "No internet connection",
    "timeout": "Hugging Face stopped answering", "network": "Connection to Hugging Face failed",
    "tls": "Secure connection failed", "not_found": "Not found on Hugging Face",
    "rate_limited": "Hugging Face is rate-limiting this connection", "server": "Hugging Face server error",
    "hold": "Downloads are switched off for this recipe", "unapproved": "Source is not on the reviewed list",
    "listing": "Hugging Face listing problem", "recipe": "Recipe problem",
    "changed": "The source changed while you were looking",
    "disk_full": "The disk filled up", "no_permission": "Cannot write to the download folder",
    "integrity": "A file failed its integrity check",
}
DL_RESUMABLE = {"offline", "timeout", "network", "tls", "rate_limited", "server", "disk_full", "space", "integrity"}


def _source_card(model, engine, plan):
    """Where the bytes come from and where they go — shown before any question."""
    print(f"\n  {bold('Download ' + model['name'])} {dim('· ' + engine)}\n")

    def row(label, value):
        print(f"    {dim(f'{label:<10}')} {value}")
    groups = plan.get("groups") or []
    for g in groups:
        if len(groups) > 1:
            print(f"   {cyan('Draft model' if g['label'] == 'draft' else 'Model files')}")
        row("From", cyan(g["source_url"]))
        row("Publisher", f"{g['author']} {dim('·')} {green('on the launcher’s reviewed list')}")
        short = g["commit"][:8]
        if g["pinned"]:
            row("Revision", f"{short} {dim('· pinned by the recipe: the exact files it was tested with')}")
        else:
            row("Revision", f"main → {short} {yellow('· not pinned by the recipe')}")
            row("", dim("this is the latest upload today; the launcher fetches exactly this commit"))
        row("License", g.get("license") or yellow("not stated — read the model page before use"))
        if g["gated"]:
            row("Access", f"{yellow('gated')} {dim('· your Hugging Face token goes to huggingface.co only')}")
        else:
            row("Access", f"public {dim('· no sign-in needed')}")
        files = f"{len(g['files'])} file{'s' if len(g['files']) != 1 else ''} · {_gib(g['size_bytes'])}"
        if g["partial_bytes"]:
            files += f" · {_gib(g['partial_bytes'])} already on disk"
        row("Files", files)
        checked = g.get("verifiable_files", 0)
        row("Check", "each file must match its Hugging Face hash before it is kept"
            if checked == len(g["files"]) else f"{checked} of {len(g['files'])} files have a hash to check")
        row("Save to", g["dest_dir"])
        if len(groups) > 1:
            print()
    if plan.get("free_bytes") is not None and plan.get("remaining_bytes") is not None:
        after = plan["free_bytes"] - plan["remaining_bytes"]
        after_txt = _gib(after) if after >= 0 else red("not enough")
        row("Disk", f"{_gib(plan['free_bytes'])} free now {dim('→')} {after_txt} free after")
    print()


def _dl_failure(code, message, model_id, engine):
    """One clear block: what happened, then what to do."""
    print(f"  {ERR} {bold(red(DL_TITLES.get(code, 'Download failed')))}", file=sys.stderr)
    print(wrap(message or "", "    "), file=sys.stderr)
    if code in DL_RESUMABLE:
        print(f"    {dim('try again:')} b70 download {model_id} -e {engine}", file=sys.stderr)


def _space_message(plan):
    need, free = plan.get("need_bytes") or 0, plan.get("free_bytes") or 0
    return (f"Needs {_gib(need)} on {plan.get('dest_dir')} ({_gib(plan.get('remaining_bytes'))} plus a 5% margin); "
            f"{_gib(free)} is free. Free {_gib(max(need - free, 0))} (`b70 storage` lists what uses space), "
            "or point the download folder at a bigger disk (app: Model folders, or models_dir in settings).")


def _watch_download(c, g, did, model, engine):
    w = Wait(f"downloading {model['name']}").start()
    d = None
    try:
        while True:
            d = (c.get("/api/downloads") or {}).get(did)
            if not d:
                w.done()
                _dl_failure("network", "The launcher daemon restarted, so this download stopped. "
                            "Files already saved are kept.", model["id"], engine)
                return 1
            if d.get("state") in ("done", "error", "cancelled"):
                w.done()
                break
            if d.get("state") != "downloading":
                note = d.get("note") or "checking the file list on Hugging Face"
            else:
                files = f"file {min(d.get('files_done', 0) + 1, d.get('files_total') or 1)}/{d.get('files_total') or '?'}"
                note = d.get("note") or " · ".join(x for x in (_dl_note(d), files) if x)
                note = f"{progress_bar(d.get('pct', 0))} {note}"
            w.tick(note)
            time.sleep(1.0)
    except KeyboardInterrupt:
        w.done()
        print(f"\n  {WARN} Stopped watching. The download keeps running in the background.")
        print(f"    {dim('watch again:')} b70 download {model['id']} -e {engine}")
        print(f"    {dim('cancel:     ')} b70 download {model['id']} -e {engine} --cancel")
        return 130
    if g.json:
        jprint(d)
        return 0 if d.get("state") == "done" else 1
    if d.get("state") == "done":
        n, v = d.get("files_total") or 0, d.get("verified_files") or 0
        check = f"{v}/{n} files match their Hugging Face hashes" if v else "size checked"
        print(f"  {OK} {bold('Downloaded')} {model['name']} {dim('·')} {check}")
        print(f"    {dim('saved in:')} {d.get('dest', 'your model folder')}")
        print(f"    {dim('next:    ')} b70 launch {model['id']} -e {engine}")
        return 0
    if d.get("state") == "cancelled":
        print(f"  {WARN} Download cancelled. Files already saved are kept; run the same command to resume.")
        return 1
    _dl_failure(d.get("error_code"), d.get("error"), model["id"], engine)
    return 1


def cmd_download(g, a):
    c = daemon_client(g)
    st = c.get("/api/state")
    recipes = st.get("recipes", {})
    model, cands = pick_model(recipes, a.model)
    if model is None:
        msg, hint = _model_miss(a.model, cands)
        die(msg, hint=hint)
    engine = pick_engine(model, a.engine)
    rec = model["recipes"][engine]
    dl = rec.get("download") or {}
    if not dl.get("repo"):
        die(f"recipe {model['id']}:{engine} has no downloadable artifact",
            hint="point a scan root at a local copy instead: b70 scan --roots")
    did = f"{model['id']}-{engine}"
    try:
        live = (c.get("/api/downloads") or {}).get(did) or {}
        if a.cancel:
            if live.get("state") not in ("queued", "resolving", "downloading"):
                die(f"no download of {model['id']} is running", hint="see: b70 status")
            c.post("/api/download/cancel", {"id": did})
            print(f"  {OK} Cancelling. Files already saved are kept; run `b70 download {model['id']} -e {engine}` to resume.")
            return 0
        if live.get("state") in ("queued", "resolving", "downloading") and not a.dry_run:
            if not g.json:
                print(f"  {DOT} {model['name']} is already downloading — following it.")
                print(f"    {dim('from:')} {live.get('source_url') or dl.get('repo')}")
            return 0 if a.no_wait else _watch_download(c, g, did, model, engine)
        plan = spin_while("checking the source on Hugging Face",
                          lambda: c.post("/api/download", {"model_id": model["id"], "engine": engine, "confirm": False}, timeout=60))
        if g.json and (a.dry_run or not plan.get("enough")):
            jprint(plan)
            return 0 if plan.get("enough") else 1
        if plan.get("groups") and not g.json:
            _source_card(model, engine, plan)
        if not plan.get("enough"):
            code = plan.get("error_code") or ("space" if plan.get("groups") else "listing")
            _dl_failure(code, _space_message(plan) if code == "space" else plan.get("error"), model["id"], engine)
            if code == "gated":
                print(f"    {dim('open:  ')} {plan.get('repo_url')}", file=sys.stderr)
            return 1
        if a.dry_run:
            print(f"  {dim('Dry run: nothing downloaded. To download:')} b70 download {model['id']} -e {engine}")
            return 0
        if getattr(a, "yes", False):
            if not g.json:
                print(f"  {DOT} --yes given: downloading from the link above without asking.")
        else:
            if not sys.stdin.isatty():
                die("Not a terminal, so I can't ask. Read the source above, then add --yes to confirm.")
            try:
                answer = input(f"  {bold('Download from this link?')} [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes", "s", "si", "sí"):
                print(f"  {dim('Nothing downloaded.')}")
                return 0
        out = c.post("/api/download", {"model_id": model["id"], "engine": engine, "confirm": True,
                                       "commits": [grp["commit"] for grp in plan["groups"]]}, timeout=60)
    except CliError as exc:
        die(str(exc))
    if out.get("error"):
        _dl_failure(out.get("error_code") or "listing", out["error"], model["id"], engine)
        return 1
    did = out.get("id")
    if g.json:
        jprint({"id": did, "state": "started"})
    if a.no_wait:
        if not g.json:
            print(f"  {OK} Download started in the background. Follow it: b70 download {model['id']} -e {engine}")
        return 0
    return _watch_download(c, g, did, model, engine)


def _has_display():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open_url(url, g, label="ui"):
    if a_print := getattr(g, "print_url", False):
        print(url)
        return True
    if _has_display():
        opener = shutil.which("xdg-open")
        try:
            if opener:
                subprocess.Popen([opener, url], stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
            else:
                import webbrowser
                webbrowser.open(url)
            print(f"{OK} opened {label} → {cyan(url)}")
            return True
        except OSError:
            pass
    print(f"{DOT} headless — no display detected; URL:")
    print(f"    {cyan(url)}")
    port = urllib.parse.urlparse(url).port
    print(f"  {dim('from another machine:')} ssh -L {port}:127.0.0.1:{port} <this-host>")
    return False


def cmd_open(g, a):
    c = daemon_client(g)
    target = (a.target or "ui").strip()
    if target.lower() in ("ui", "launcher", "web", "gui"):
        url = c.post("/api/window", {})["url"]
        if g.json:
            # machine mode is side-effect-free — report the URL, opened=false
            jprint({"url": url, "opened": False})
        else:
            _open_url(url, g, label="launcher UI")
        return 0
    # engine endpoint by rid or port
    untracked = False
    if target.isdigit():
        port = int(target)
        if not 1 <= port <= 65535:
            die(f"port {port} out of range (1–65535)", code=2)
        try:
            st = c.get("/api/state")
            live = {e.get("port") for e in st.get("running", [])
                    if e.get("status") in ("running", "starting", "running (adopted)")}
            untracked = port not in live
        except CliError:
            pass
    else:
        ent = rid_or_die(c, target)
        port = ent.get("port")
    url = f"http://127.0.0.1:{port}"
    if g.json:
        jprint({"url": url, "port": port, "tracked": not untracked, "opened": False})
    else:
        if untracked:
            print(f"{WARN} {yellow(f'port {port} is not a tracked engine — a bare port may be something else')}")
        _open_url(url, g, label=f"engine :{port}")
    return 0


def cmd_env(g, a):
    c = daemon_client(g)
    ent = rid_or_die(c, a.rid)
    port = ent.get("port")
    models = engine_models(port)
    name = models[0] if models else (ent.get("model") or "default")
    if g.json:
        jprint({"OPENAI_BASE_URL": f"http://127.0.0.1:{port}/v1",
                "OPENAI_API_KEY": "local-b70", "OPENAI_MODEL_NAME": name})
    else:
        print(f"export OPENAI_BASE_URL=http://127.0.0.1:{port}/v1")
        print("export OPENAI_API_KEY=local-b70")
        print(f"export OPENAI_MODEL_NAME={shlex.quote(name)}")
        print(dim("# eval \"$(b70 env " + ent["id"] + ")\" to apply"), file=sys.stderr)
    return 0


AGENT_CLIENTS = ("pi", "omp", "droid", "codex", "deepseek", "claude", "opencode", "aider", "cline")
CLIENT_LABELS = {"pi": "Pi", "omp": "OMP", "droid": "Droid", "codex": "Codex",
                 "deepseek": "DeepSeek", "claude": "Claude Code", "opencode": "opencode",
                 "aider": "Aider", "cline": "Cline", "webui": "Web UI", "none": "No app"}


def cmd_agent(g, a):
    c = daemon_client(g)
    label = CLIENT_LABELS.get(a.client, a.client)
    ent, state = resolve_rid(c, a.rid)
    if not any(e.get("status") in ("running", "starting") for e in state.get("running", [])):
        die("no model is running — start one first: b70 launch <model>")
    if isinstance(ent, list):
        die("several servers are running — pick one",
            hint=f"e.g. b70 agent {a.client} {ent[0]['id']}  (running: "
                 + ", ".join(e["id"] for e in ent) + ")")
    if ent is None:
        ent = rid_or_die(c, a.rid)
    if ent.get("status") != "running":
        die(f"{ent['id']} is still loading — open {label} once it is ready",
            hint="check: b70 status")
    avail = (state.get("clients") or {}).get(a.client) or {}
    if avail.get("installed") is False:
        die(f"{label} is not installed on this machine",
            hint="any OpenAI-compatible app works too: b70 env")
    try:
        out = c.post("/api/harness", {"id": ent["id"], "harness": a.client}, timeout=30)
    except CliError as exc:
        line = (getattr(exc, "body", None) or {}).get("line")
        die(str(exc), hint=f"run it yourself: {line}" if line else None)
    if g.json:
        jprint(dict(out, id=ent["id"]))
        return 0
    if out.get("opened"):
        print(f"{OK} opened {label} on {bold(ent['id'])}")
    elif out.get("printed"):
        print(f"{DOT} {label} takes its settings in its own panel — paste these:")
    else:
        print(f"{DOT} {label} was not opened — run this line yourself:")
    if out.get("line"):
        for line in str(out["line"]).splitlines():
            print(f"  {line}")
    if out.get("note"):
        print(f"  {dim(out['note'])}")
    return 0


def _usage_rows(usage, label=lambda key: key, last_used=True):
    """Table rows from {key: {requests, tokens_in, tokens_out, last_used}},
    biggest token total first."""
    def total(item):
        return (item[1].get("tokens_in") or 0) + (item[1].get("tokens_out") or 0)
    rows = []
    for key, u in sorted(usage.items(), key=total, reverse=True):
        row = [label(key), f"{int(u.get('requests') or 0):,}",
               f"{int(u.get('tokens_in') or 0):,}", f"{int(u.get('tokens_out') or 0):,}"]
        rows.append(row + [u.get("last_used") or "-"] if last_used else row)
    return rows


def cmd_usage(g, a):
    c = daemon_client(g)
    doc = c.get("/api/usage")
    if g.json:
        jprint(doc)
        return 0
    clients = doc.get("clients") or {}
    if not clients:
        print("No agent traffic recorded yet.")
        return 0
    heads = ["AGENT", "REQUESTS", "TOKENS IN", "TOKENS OUT", "LAST USED"]
    aligns = ["<", ">", ">", ">", "<"]

    def agent(cid):
        return CLIENT_LABELS.get(cid, cid)

    today = doc.get("today") or {}
    print(bold("  Today"))
    if today:
        print(table(_usage_rows(today, agent), heads, aligns, drop=(4,)))
    else:
        print(f"  {dim('no agent traffic today')}")
    print()
    print(bold("  All time"))
    print(table(_usage_rows(clients, agent), heads, aligns, drop=(4,)))
    speed = (doc.get("speed") or {}).get("by_model") or []
    if speed:
        print()
        print(bold("  Speed by model") + dim("   decode = streamed tok/s after the first token"))
        rows = [[f"{r['model']} · {r['engine']}"[:38], r["requests"],
                 f"{r['decode_tps_median']:.1f}" if r.get("decode_tps_median") is not None else "-",
                 f"{r['decode_tps_p10']:.0f}-{r['decode_tps_p90']:.0f}" if r.get("decode_tps_p10") is not None else "-",
                 f"{r['ttft_s_median']:.2f}s" if r.get("ttft_s_median") is not None else "-",
                 f"{r['prefill_tps_median']:.0f}" if r.get("prefill_tps_median") is not None else "-",
                 f"{r['j_per_ktok']:.0f}" if r.get("j_per_ktok") is not None else "-"] for r in speed]
        print(table(rows, ["MODEL · ENGINE", "REQS", "DECODE", "P10-P90", "TTFT", "PREFILL", "J/1K TOK"],
                    ["<", ">", ">", ">", ">", ">", ">"]))
    by_model = doc.get("by_model") or {}
    if by_model:
        rows = _usage_rows(by_model, last_used=False)
        print()
        print(bold("  By model"))
        print(table(rows[:10], ["MODEL", "REQUESTS", "TOKENS IN", "TOKENS OUT"],
                    ["<", ">", ">", ">"]))
    return 0


def _gib(n):
    n = n or 0
    return f"{n / 1073741824:.1f} GiB" if n >= 107374182 else f"{n / 1048576:.0f} MiB"


def _bar(used, total, width=24):
    frac = 0 if not total else min(1.0, used / total)
    n = round(frac * width)
    return "█" * n + "░" * (width - n)


def _storage_rows(doc, sort="size", query=""):
    """Filterable, sortable storage rows for the table."""
    items = [i for i in doc.get("items", [])
             if i["kind"] != "image" or i.get("managed")]
    q = (query or "").lower()
    if q:
        items = [i for i in items if q in i["name"].lower() or q in i.get("path", "").lower()
                 or any(q in f"{u.get('model_id')}:{u.get('engine')}".lower() for u in i.get("used_by", []))]
    keys = {
        "name": lambda i: (i["name"].lower(), -i["size_bytes"]),
        "last": lambda i: (i.get("last_launched") or "", -i["size_bytes"]),
        "kind": lambda i: (i["kind"], -i["size_bytes"]),
        "size": lambda i: (-i["size_bytes"], i["name"].lower()),
    }.get(sort, lambda i: (-i["size_bytes"], i["name"].lower()))
    items.sort(key=keys)
    return items


def cmd_storage(g, a):
    """Disk use by models, partial downloads and engine images; `rm` removes items."""
    c = daemon_client(g)
    doc = c.get("/api/storage", timeout=90)
    if g.json:
        jprint(doc)
        return 0
    width = term_width()
    barw = 24 if width is None else max(6, min(24, width - 68))
    print(bold("  storage"))
    for v in doc.get("volumes", []):
        pct = 100 * v["used_bytes"] / v["total_bytes"] if v["total_bytes"] else 0
        warn = red if pct >= 95 else yellow if pct >= 85 else green
        mount = v['mount']
        if width is not None:
            mount = mount[:max(6, min(14, width // 8))]
        line = (f"  {mount:<14} {warn(_bar(v['used_bytes'], v['total_bytes'], barw))} {pct:3.0f}%   "
                f"{_gib(v['free_bytes'])} free of {_gib(v['total_bytes'])}")
        if width is None or len(_strip(line)) + 30 <= width:
            line += f"   {dim('launcher: ' + _gib(v['managed_bytes']))}"
        print(line)
    kinds = {"models": "model", "images": "image", "partials": "partial"}
    want = kinds.get(getattr(a, "kind", None) or "")
    query = getattr(a, "query", None) or ""
    rows = []
    for it in _storage_rows(doc, getattr(a, "sort", "size") or "size", query):
        if want and it["kind"] != want:
            continue
        if it["kind"] == "image" and not it.get("managed"):
            continue    # other Docker images are not ours; `--kind images` lists the managed ones only
        use = ", ".join(sorted({f"{u['model_id']}:{u['engine']}" for u in it.get("used_by", [])})) or "-"
        mark = green("●") if it["in_use"] else (yellow("↻") if it.get("suggested") else " ")
        rows.append([it["id"], mark, it["kind"], _gib(it["size_bytes"]), it["name"][:46], use[:34]])
    print()
    if not rows:
        print(f"  {dim('nothing to show')}")
    else:
        print(table(rows, ["ID", "", "KIND", "SIZE", "NAME", "USED BY"], ["<", "<", "<", ">", "<", "<"],
                    drop=(5, 4)))
    s = doc.get("summary", {})
    print(f"\n  {dim('●  in use   ↻ suggested')}   models {_gib(s.get('models_bytes'))} · "
          f"images {_gib(s.get('images_bytes'))} · partials {_gib(s.get('partial_bytes'))}")
    if s.get("suggested_count"):
        print(f"  {s['suggested_count']} suggested, {_gib(s['suggested_bytes'])} free to reclaim:  "
              f"b70 storage rm --suggested")
    for d in doc.get("daemons", []):
        if not d.get("ok"):
            print(f"  {WARN} {d['name']}: {d.get('error') or 'not reachable'}")
    return 0


def cmd_storage_rm(g, a):
    c = daemon_client(g)
    doc = c.get("/api/storage", timeout=90)
    items = doc.get("items", [])
    chosen = []
    for q in a.items:
        ql = q.lower()
        hit = [i for i in items if i["id"] == q or i["id"].split(":")[-1].startswith(ql)
               or ql == i["name"].lower()]
        if not hit:
            hit = [i for i in items if ql in i["name"].lower()]
        if not hit:
            raise CliError(f"no storage item matches '{q}' — see: b70 storage")
        if len(hit) > 1:
            raise CliError(f"'{q}' matches {len(hit)} items ({', '.join(i['id'] for i in hit[:4])}); use the id")
        chosen.append(hit[0])
    if a.suggested:
        chosen += [i for i in items if i.get("suggested") and i.get("deletable")]
    seen, uniq = set(), []
    for i in chosen:
        if i["id"] not in seen:
            seen.add(i["id"])
            uniq.append(i)
    if not uniq:
        raise CliError("nothing selected — pass an id/name or --suggested")
    mode = a.mode or "trash"      # --trash/--permanent; default: trash (models), like the UI
    models = [i for i in uniq if i["kind"] != "image"]
    trashable = [i for i in models if i.get("trash_ok")]
    total = sum(i["size_bytes"] for i in uniq)
    for i in uniq:
        why = "" if i["deletable"] else f"  {red('refused: ' + (i.get('why_kept') or 'not deletable'))}"
        note = ""
        if mode == "trash" and i["kind"] != "image" and not i.get("trash_ok") and i["deletable"]:
            note = f"  {yellow('no trash on this disk — permanent')}"
        print(f"  {i['kind']:<8} {_gib(i['size_bytes']):>10}  {i['name']}{why}{note}")
    print(f"  {bold('total')} {_gib(total)}")
    if a.dry_run:
        r = c.post("/api/storage/delete", {"ids": [i["id"] for i in uniq], "dry_run": True, "mode": mode}, timeout=120)
        print(f"  {dim('dry run: nothing was deleted')}  would free {_gib(r.get('freed_bytes'))}")
        return 0
    ask = (f"move {len(trashable)} to trash and delete the rest permanently? [y/N]"
           if mode == "trash" and models else "delete these permanently? [y/N]")
    if not a.yes:
        if not sys.stdin.isatty():
            raise CliError("refusing to delete without a terminal; pass -y")
        if input("  " + ask + " ").strip().lower() not in ("y", "yes"):
            print("  cancelled")
            return 1
    r = c.post("/api/storage/delete", {"ids": [i["id"] for i in uniq], "mode": mode}, timeout=900)
    bad = 0
    for row in r.get("results", []):
        method = {"trash": " → trash", "permanent": " (permanent)"}.get(row.get("method"), "")
        note = f"  {yellow(row['note'])}" if row.get("note") else ""
        if row.get("ok"):
            print(f"  {OK} {row['name']}  {_gib(row['size_bytes'])}{method}{note}")
        else:
            bad += 1
            print(f"  {ERR} {row.get('name', row['id'])}: {row.get('error')}")
    print(f"  freed {_gib(r.get('freed_bytes'))}")
    return 1 if bad else 0


def cmd_doctor(g, a):
    c = daemon_client(g)
    st = c.get("/api/state")
    pf = st.get("preflight", {})
    scan = st.get("scan", {})
    if g.json:
        jprint({"version": st.get("version"), "api": c.api,
                "preflight": pf, "scan": {"roots": scan.get("roots"), "state": scan.get("state")},
                "token_file": str(token_file(c.port))})
        return 0
    print(bold(f"  doctor — b70-launcher {st.get('version', '?')} @ {c.api}"))
    print(f"  {dim('token file')}  {token_file(c.port)}")
    print(f"  {dim('scan roots')}  {', '.join(scan.get('roots') or ['-'])}  {dim('(' + str(scan.get('state', '?')) + ')')}")
    cards = pf.get("profile", {}).get("cards", [])
    if cards:
        rows = [[d.get("render", "?"), "B70" if d.get("b70") else "other",
                 green("accessible") if d.get("accessible") else red("no access"),
                 human_gb(d.get("vram_total_mib")),
                 f"{d['power_cap_w']}W" if d.get("power_cap_w") else "-"]
                for d in cards]
        print()
        print(table(rows, ["RENDER", "CARD", "ACCESS", "VRAM", "CAP"]))
    problems = (pf.get("blocker_info") or {}).get("all")
    if problems is None:  # a daemon without the failure fields
        problems = [{"error": b} for b in pf.get("blockers", [])]
    for problem in problems:
        title = problem.get("error_title")
        print(f"  {ERR} {bold(red(title)) if title else yellow(problem.get('error', ''))}")
        if title:
            print(wrap(problem.get("error", ""), "      "))
        for step in problem.get("error_next") or []:
            print(f"      {dim('→')} {step}")
    for n in pf.get("notes", []):
        print(f"  {DOT} {dim(n)}")
    default = pf.get("default") or {}
    if default.get("model_id"):
        print(f"  {dim('suggested first launch:')} b70 launch {default['model_id']} -e {default.get('engine')}")
    for index, device in enumerate(pf.get("devices", [])):
        if device.get("busy"):
            print(f"  {WARN} GPU {index} in use: {device.get('busy_by')}")
    if not pf.get("blockers"):
        print(f"\n  {OK} driver/access checks passed; model fit and free GPUs still need checking")
    return 0


def cmd_scan(g, a):
    c = daemon_client(g)
    if a.roots:
        roots = [r for r in a.roots.split(",") if r.strip()]
        try:
            out = c.post("/api/settings", {"scan_dirs": roots})
        except CliError as exc:
            die(str(exc))
        if not out.get("ok"):
            die(out.get("error", "scan roots rejected"))
        print(f"{OK} scan roots updated: {', '.join(out.get('scan_dirs', []))}")
    body = spin_while("scanning artifact roots",
                      lambda: c.get("/api/scan", timeout=120))
    if g.json:
        jprint(body)
        return 0
    print(bold(f"  artifact scan  {dim('(' + str(body.get('state')) + ')')}"))
    print(f"  {dim('roots:')} {', '.join(body.get('roots') or [])}   {dim('free:')} {body.get('free_gb')} GiB")
    cat = body.get("catalog") or []
    if cat:
        rows = [[i.get("kind") or "?", (i.get("name") or "")[:46], human_gb(i.get("size_mib")),
                 i.get("path") or ""] for i in cat]
        print()
        print(table(rows, ["KIND", "NAME", "SIZE", "PATH"], drop=(1,)))
    else:
        print(f"  {dim('no artifacts found under the scan roots')}")
    print(f"\n  {dim('on-disk engines are marked ✓ in:')} b70 list")
    return 0


def cmd_version(g, a):
    info = {"cli": CLI_VERSION}
    try:
        st = Client(api=g.api, token=g.token).get("/api/state", timeout=3)
        info.update({"daemon": st.get("version"),
                     "catalog_ver": st.get("recipes", {}).get("catalog_ver")})
    except CliError:
        info["daemon"] = None
    if g.json:
        jprint(info)
    else:
        print(f"b70 cli {CLI_VERSION}  ·  daemon {info.get('daemon') or 'not running'}"
              + (f"  ·  catalog {info['catalog_ver']}" if info.get("catalog_ver") else ""))
    return 0


def cmd_recipes_update(g, a):
    c = daemon_client(g)
    st = c.get("/api/state")
    model = None
    if a.model:
        model, cands = pick_model(st.get("recipes", {}), a.model)
        if model is None:
            msg, hint = _model_miss(a.model, cands)
            die(msg, hint=hint)
    elif a.engine:
        die("-e needs a model, e.g. b70 recipes-update qwen38-27b -e exl3", code=2)
    engines = [pick_engine(model, a.engine)] if model and a.engine \
        else list(model.get("recipes", {})) if model else [None]

    if a.check:
        notices = [n for n in (st.get("recipe_notices") or {}).values()
                   if (not model or n.get("model_id") == model["id"])
                   and (not a.engine or n.get("engine") == engines[0])]
        remote = st.get("recipes_remote") or {}
        if g.json:
            jprint({"checked": bool(remote.get("checked")),
                    "catalog_ver": remote.get("catalog_ver"), "updates": notices})
            return 0
        if not remote.get("checked"):
            print(f"{DOT} the published catalog has not been checked yet — try again in a minute")
            return 0
        if not notices:
            print(f"{OK} recipes are up to date (published catalog {remote.get('catalog_ver', '?')})")
            return 0
        rows = [[n.get("model_id", "?"), n.get("engine", "?"), n.get("local_ver") or "new",
                 n.get("remote_ver", "?"), n.get("note", "")] for n in notices]
        print(table(rows, ["MODEL", "ENGINE", "LOCAL", "PUBLISHED", "NOTE"], drop=(4,)))
        print(f"\n  {dim('apply:')} b70 recipes-update [model] [-e engine]")
        return 0

    # the API scopes an update to one model:engine — or the whole catalog
    # when neither is sent — so a model without -e is applied engine by engine
    results = []
    for eng in engines:
        body = {"model_id": model["id"], "engine": eng} if model else {}
        try:
            out = spin_while("fetching recipe catalog",
                             lambda: c.post("/api/recipes/update", body, timeout=60))
        except CliError as exc:
            out = {"error": str(exc)}
        results.append(dict(out, engine=eng) if eng else out)
    ok = [r for r in results if r.get("ok")]
    if g.json:
        jprint(results[0] if not model else {"ok": bool(ok), "results": results})
        return 0 if ok else 1
    for r in results:
        where = f"{model['id']}:{r['engine']}" if model else "catalog"
        if r.get("ok"):
            print(f"{OK} {where} updated → catalog {r.get('catalog_ver')}"
                  f"  {dim(str(r.get('applied', 0)) + ' applied')}")
        else:
            print(f"{DOT if ok else ERR} {where}: {r.get('error', 'update failed')}",
                  file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


def cmd_completion(g, a):
    if a.shell != "bash":
        die("only bash completion is bundled (zsh/fish: adapt from it)")
    print(r"""# bash completion for b70 — source this file or drop it in
# ~/.local/share/bash-completion/completions/b70
_b70() {
    local cur prev cmds
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    cmds="serve down list ls recipes show launch stop status ps monitor logs test \
download open ui env agent usage tokens storage disk rm storage-rm doctor scan version recipes-update completion help"
    case "$prev" in
        b70) COMPREPLY=( $(compgen -W "$cmds" -- "$cur") ) ;;
        launch|show|download)
            local models
            models=$(b70 list --json 2>/dev/null | python3 -c \
                'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin)["models"]))' 2>/dev/null)
            COMPREPLY=( $(compgen -W "$models" -- "$cur") ) ;;
        agent) COMPREPLY=( $(compgen -W "pi omp droid codex deepseek claude opencode aider cline" -- "$cur") ) ;;
        stop|logs|test|env|open|pi|omp|droid|codex|deepseek|claude|opencode|aider|cline)
            local rids
            rids=$(b70 status --json 2>/dev/null | python3 -c \
                'import json,sys; print(" ".join(e["id"] for e in json.load(sys.stdin)["running"]))' 2>/dev/null)
            COMPREPLY=( $(compgen -W "$rids ui" -- "$cur") ) ;;
        storage|disk) COMPREPLY=( $(compgen -W "--kind models images partials --sort size name last kind --json" -- "$cur") ) ;;
        rm|storage-rm) COMPREPLY=( $(compgen -W "--suggested --dry-run --trash --permanent -y --json" -- "$cur") ) ;;
        --kind) COMPREPLY=( $(compgen -W "models images partials" -- "$cur") ) ;;
        --sort) COMPREPLY=( $(compgen -W "size name last kind" -- "$cur") ) ;;
        -e|--engine) COMPREPLY=( $(compgen -W "openvino vllm llamacpp exl3 strata xestrata xeserve" -- "$cur") ) ;;
        --effort|--reasoning-effort) COMPREPLY=( $(compgen -W "off none low medium high xhigh" -- "$cur") ) ;;
        --loop-depth) COMPREPLY=( $(compgen -W "2 3" -- "$cur") ) ;;
        --kv) COMPREPLY=( $(compgen -W "q8_0 q5_0/q4_1 q8_0/q4_1 f16 fp8 int8" -- "$cur") ) ;;
        --prefill) COMPREPLY=( $(compgen -W "int8 fp16" -- "$cur") ) ;;
        --cache) COMPREPLY=( $(compgen -W "on off" -- "$cur") ) ;;
        --gpus) COMPREPLY=( $(compgen -W "0 1 0,1 both" -- "$cur") ) ;;
        *) COMPREPLY=( $(compgen -f -W "--json --help" -- "$cur") ) ;;
    esac
}
complete -F _b70 b70""")
    return 0


# ── argparse / entry ───────────────────────────────────────────────────────

EPILOG = """\
quick start
  b70 serve                      start the launcher daemon (auto-starts on demand anyway)
  b70 list                       models by family: status, validated context, engines, why
  b70 launch qwen38-27b          launch the recommended recipe, wait for serving
  b70 launch qwen38-27b -e llamacpp --ctx 65536 --port 8080
  b70 launch ./model.gguf        serve any artifact from a scan root (auto-detect)
  b70 launch qwen36-35b -e vllm --dry-run     resolved command, nothing started
  b70 status · b70 monitor       servers, GPU draw/temp/VRAM, tok/s
  b70 test <rid> "prompt"        end-to-end smoke prompt through the API
  b70 agent pi                   open the Pi agent on the running model
  b70 usage                      tokens each agent used, today and all time
  b70 open · b70 open 8000       UI or an engine endpoint (prints SSH hint headless)
  b70 stop <rid> · b70 down      stop an engine, or the whole daemon
every launch flag maps 1:1 to the recipe API: --ctx --port --slots --kv --prefill --cache
--gpus 0|1|0,1 --power --mtp/--no-mtp --docker/--native --extra --env K=V
xe-serve recipes (no Docker): --effort off|low|high|xhigh --vision [PATH]/--no-vision --loop [DIR] --loop-depth 2|3
  its vision encoder costs about 1.0 GiB of VRAM (851.8 MiB weights + ~0.15 GiB scratch): ~44K tokens
  less context on 1x B70, nothing at 1M on 2x B70; the looped adapter costs +22.8 MiB
native engines (llama.cpp, vLLM venv, XeStrata, xe-serve) need no Docker
"""


def build_parser():
    # global flags also live on every subparser so `b70 launch x --json`
    # works the same as `b70 --json launch x`. Every shared flag needs
    # default=SUPPRESS — otherwise the subparser's default overwrites the
    # value the top-level parser already set.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--api", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--token", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="machine-readable output")
    common.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS,
                        help=argparse.SUPPRESS)
    common.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS,
                        help=argparse.SUPPRESS)
    common.add_argument("--no-autostart", action="store_true",
                        default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    common.add_argument("-V", "--version", action="version",
                        version=f"b70 {CLI_VERSION}", help=argparse.SUPPRESS)

    p = argparse.ArgumentParser(
        prog="b70",
        description="headless CLI for the B70 model launcher — all recipes, no display needed",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", help="daemon base URL (default http://127.0.0.1:7570, env B70_API)")
    p.add_argument("--token", help="API token (env B70_TOKEN or state token file)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--no-color", action="store_true", help="disable ANSI color")
    p.add_argument("-q", "--quiet", action="store_true", help="minimal chatter")
    p.add_argument("--no-autostart", action="store_true",
                   help="fail instead of auto-starting the daemon")
    p.add_argument("-V", "--version", action="version",
                   version=f"b70 {CLI_VERSION}")
    sub = p.add_subparsers(dest="cmd", metavar="<command>", parser_class=argparse.ArgumentParser)

    def add(name, **kw):
        return sub.add_parser(name, parents=[common], **kw)

    s = add("serve", help="start the launcher daemon (idempotent)")
    s.add_argument("--fg", "--foreground", dest="foreground", action="store_true",
                   help="run the daemon in the foreground (tmux/systemd)")
    s.add_argument("--kill", action="store_true",
                   help="replace a running daemon (engines keep running)")
    s.set_defaults(fn=cmd_serve)

    s = add("down", help="stop the launcher daemon")
    s.add_argument("--stop-engines", action="store_true",
                   help="also stop running model servers")
    s.set_defaults(fn=cmd_down)

    s = add("list", aliases=["ls", "recipes"],
            help="list models by family with their engines and status")
    s.add_argument("-e", "--engine", help="only this engine")
    s.set_defaults(fn=cmd_list)

    s = add("show", help="model + recipe detail")
    s.add_argument("model")
    s.add_argument("-e", "--engine")
    s.set_defaults(fn=cmd_show)

    s = add("launch", help="launch a recipe (or an interactive picker)")
    s.add_argument("model", nargs="?", help="model id/name, or a path to a .gguf/IR artifact")
    s.add_argument("-e", "--engine", help="openvino | vllm | llamacpp | exl3 | strata | xestrata | xeserve")
    s.add_argument("--path", help="custom artifact path (must be under a scan root)")
    s.add_argument("-c", "--ctx", type=parse_ctx,
                   help="context tokens, e.g. 64K or 65536 (default: the recipe's validated context)")
    s.add_argument("-p", "--port", type=int, help="endpoint port (default 8000)")
    s.add_argument("-g", "--gpus", help="0 | 1 | 0,1 | both (default: first free B70 or recipe topology)")
    s.add_argument("--kv", help="KV cache dtype: q8_0 | q5_0/q4_1 | q8_0/q4_1 | f16 | fp8 | int8 (Strata)")
    s.add_argument("--prefill", choices=["int8", "fp16"],
                   help="EXL3 prefill mode: int8 (default, fast) | fp16 (max quality, slower cold prefill)")
    s.add_argument("--cache", choices=["on", "off"],
                   help="prefix caching: on | off; correctness depends on the recipe and cache-hit path")
    s.add_argument("-n", "--slots", type=int, help="max parallel sequences")
    s.add_argument("--power", type=int, help="watts hint (advisory; launcher never sets caps)")
    mtp = s.add_mutually_exclusive_group()
    mtp.add_argument("--mtp", dest="mtp", action="store_true", default=None,
                     help="force MTP speculative decoding on")
    mtp.add_argument("--no-mtp", dest="mtp", action="store_false",
                     help="disable MTP speculative decoding")
    s.add_argument("--effort", "--reasoning-effort", dest="reasoning_effort",
                   choices=["off", "none", "low", "medium", "high", "xhigh"],
                   help="default reasoning/thinking effort level: off | none | low | medium | high | xhigh "
                        "(xe-serve takes off | low | high | xhigh and defaults to high; off is its --no-think)")
    vis = s.add_mutually_exclusive_group()
    vis.add_argument("--vision", dest="vision", action="store", nargs="?", const=True, default=None,
                     metavar="PATH",
                     help="enable the vision encoder (xe-serve: its 27-layer BF16 ViT adds about 1.0 GiB of "
                          "VRAM - 851.8 MiB of weights + about 0.15 GiB of scratch - which is about 44K "
                          "tokens less context on 1x B70 and costs nothing at 1M on 2x B70; PATH is the "
                          "encoder checkpoint, else the xeserve_vision setting)")
    vis.add_argument("--no-vision", dest="vision", action="store_false",
                     help="disable vision encoder (text-only mode)")
    lp = s.add_mutually_exclusive_group()
    lp.add_argument("--loop", dest="loop", action="store", nargs="?", const=True, default=None,
                    metavar="DIR",
                    help="xe-serve: experimental third-party Looped-Qwen4 add-on (layers 12-27 run 2-3x/token; "
                         "adds ~0.2 GiB + 16.5 KiB/tok VRAM at T=3 and halves decode speed; install via "
                         "`xe-serve addon install loop`). DIR is its folder, else auto-discovered")
    lp.add_argument("--no-loop", dest="loop", action="store_false",
                    help="serve without the looped adapter")
    s.add_argument("--loop-depth", type=int, choices=(2, 3), metavar="N",
                   help="xe-serve: looped-adapter passes, 2 or 3 (default: the adapter's own, 3; needs --loop)")
    dk = s.add_mutually_exclusive_group()
    dk.add_argument("--docker", dest="use_docker", action="store_true", default=None,
                    help="force the container path")
    dk.add_argument("--native", dest="use_docker", action="store_false",
                    help="force the native llama_bin path")
    s.add_argument("--extra", help="extra raw engine flags, e.g. --extra '--verbose'")
    s.add_argument("-E", "--env", action="append",
                   help="extra env var NAME=value (repeatable)")
    s.add_argument("-d", "--dry-run", action="store_true",
                   help="print the resolved launch plan without starting anything")
    s.add_argument("--no-wait", action="store_true",
                   help="return immediately after the launch is accepted")
    s.add_argument("--pull", action="store_true",
                   help="get the recipe's pinned engine image first if it is missing: a copy "
                        "from your main Docker store when it is there, otherwise a download")
    s.add_argument("--pull-anyway", action="store_true",
                   help="get the image even when the estimate would leave the Docker disk "
                        "under 10 GiB or a tenth of the disk free (implies --pull)")
    s.add_argument("--attach", action="store_true",
                   help="if this recipe is already loading, wait for it instead of returning at once")
    s.add_argument("-t", "--timeout", type=int, default=900,
                   help="seconds to wait for the endpoint (default 900)")
    s.add_argument("--no-test", action="store_true", help="skip the automatic answer check")
    s.add_argument("--open", action="store_true",
                   help="open the endpoint in a browser once serving")
    s.set_defaults(fn=cmd_launch)

    s = add("stop", help="stop a running engine (default: the only one)")
    s.add_argument("rids", nargs="*", help="server id(s), model name, or port")
    s.add_argument("--all", action="store_true", help="stop every running engine")
    s.set_defaults(fn=cmd_stop)

    s = add("status", aliases=["ps"], help="daemon dashboard")
    s.set_defaults(fn=cmd_status)

    s = add("monitor", help="live GPU + engine monitor")
    s.add_argument("--once", action="store_true", help="print one snapshot and exit")
    s.add_argument("-f", "--follow", action="store_true",
                 help="keep streaming snapshots (default on a TTY)")
    s.set_defaults(fn=cmd_monitor)

    s = add("logs", help="tail an engine log")
    s.add_argument("rid", nargs="?", help="server id (default: the only running one)")
    s.add_argument("-n", "--lines", type=int, default=60)
    s.add_argument("-f", "--follow", action="store_true")
    s.set_defaults(fn=cmd_logs)

    s = add("test", help="send a smoke prompt to a running engine")
    s.add_argument("rid", nargs="?", help="server id or bare port (default: only running)")
    s.add_argument("prompt", nargs="?", help="prompt text")
    s.add_argument("--show-thinking", action="store_true", help="also print reasoning text")
    s.set_defaults(fn=cmd_test)

    s = add("download", help="fetch a recipe artifact from Hugging Face")
    s.add_argument("model")
    s.add_argument("-e", "--engine", help="engine recipe to download")
    s.add_argument("--no-wait", action="store_true")
    s.add_argument("--yes", action="store_true",
                   help="skip the question; the source, size and disk check are still printed")
    s.add_argument("--cancel", action="store_true", help="cancel this model's running download (saved files are kept)")
    s.add_argument("-d", "--dry-run", action="store_true",
                   help="show the size and free-space check, download nothing")
    s.set_defaults(fn=cmd_download)

    s = add("open", help="open the UI or an engine endpoint")
    s.add_argument("target", nargs="?", help="ui (default) | server id | port")
    s.add_argument("--print", dest="print_url", action="store_true",
                   help="print the URL instead of opening")
    s.set_defaults(fn=cmd_open)

    s = add("ui", help="shortcut for `open ui` — the launcher web UI")
    s.add_argument("--print", dest="print_url", action="store_true",
                   help="print the URL instead of opening")
    s.set_defaults(fn=cmd_open, target="ui")

    s = add("env", help="print OpenAI client env vars for a server")
    s.add_argument("rid", nargs="?", help="server id (default: only running)")
    s.set_defaults(fn=cmd_env)

    s = add("agent", help="open a coding agent on a running model")
    s.add_argument("client", choices=AGENT_CLIENTS,
                   help=" | ".join(AGENT_CLIENTS) + "  (cline prints the settings to paste into its panel)")
    s.add_argument("rid", nargs="?", help="server id, model name, or port (default: the only running one)")
    s.set_defaults(fn=cmd_agent)

    s = add("usage", aliases=["tokens"], help="tokens each agent used, today and all time")
    s.set_defaults(fn=cmd_usage)

    s = add("storage", aliases=["disk"], help="what models, partial downloads and engine images use on disk")
    s.add_argument("--kind", choices=["models", "images", "partials"], help="show one kind only")
    s.add_argument("--sort", choices=["size", "name", "last", "kind"], default="size",
                   help="row order (default: size)")
    s.add_argument("query", nargs="?", help="only items whose name, path or model matches")
    s.set_defaults(fn=cmd_storage)

    s = add("rm", aliases=["storage-rm"], help="delete models, partial downloads or engine images (see: b70 storage)")
    s.add_argument("items", nargs="*", help="item id or name from `b70 storage`")
    s.add_argument("--suggested", action="store_true", help="also delete everything marked suggested")
    s.add_argument("--dry-run", action="store_true", help="list what would be deleted and the space freed")
    mode = s.add_mutually_exclusive_group()
    mode.add_argument("--trash", dest="mode", action="store_const", const="trash",
                      help="move models to the desktop trash (default; same-disk only)")
    mode.add_argument("--permanent", dest="mode", action="store_const", const="permanent",
                      help="delete from disk without using the trash")
    s.add_argument("-y", "--yes", action="store_true", help="do not ask")
    s.set_defaults(fn=cmd_storage_rm, mode=None)

    s = add("doctor", help="preflight: GPUs, blockers, scan roots")
    s.set_defaults(fn=cmd_doctor)

    s = add("scan", help="artifact scan results")
    s.add_argument("--roots", help="set scan roots (comma-separated), then rescan")
    s.set_defaults(fn=cmd_scan)

    s = add("recipes-update", help="apply published recipe catalog updates")
    s.add_argument("model", nargs="?", help="limit to one model")
    s.add_argument("-e", "--engine", help="limit to one engine of that model")
    s.add_argument("--check", action="store_true",
                   help="list recipes with a newer published version, change nothing")
    s.set_defaults(fn=cmd_recipes_update)

    s = add("version", help="CLI + daemon + catalog versions")
    s.set_defaults(fn=cmd_version)

    s = add("completion", help="print a shell completion script")
    s.add_argument("shell", nargs="?", default="bash", choices=["bash"])
    s.set_defaults(fn=cmd_completion)

    s = add("help", help="show this help")
    s.set_defaults(fn=lambda g, a: (p.print_help(), 0)[1])

    return p


def main(argv=None):
    global _JSON
    p = build_parser()
    args = p.parse_args(argv)
    _init_color(args.no_color)
    _JSON = bool(args.json)
    if not args.cmd:
        if _TTY and not args.json:
            banner()
        p.print_help()
        return 0
    try:
        return args.fn(args, args)
    except DaemonDown as exc:
        if args.json:
            jprint({"ok": False, "error": str(exc), "code": exc.code})
        else:
            print(f"{ERR} {red(str(exc))}", file=sys.stderr)
            print(f"  {dim('start it:')} b70 serve   {dim('or check:')} b70 doctor",
                  file=sys.stderr)
        return exc.code
    except CliError as exc:
        if args.json:
            jprint({"ok": False, "error": str(exc), "code": exc.code})
        else:
            print(f"{ERR} {red(str(exc))}", file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        print(f"\n{WARN} interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except Exception:
            pass
        return 0


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # `b70 status | head` exits clean
    sys.exit(main())
