"""Client commands and opt-out, context-aware configuration sync.

Agents opened from the launcher (Pi, OMP, Droid, Codex, DeepSeek, Claude Code,
opencode, Aider) are pointed at the launcher gateway (b70launcher/gateway.py)
instead of the raw engine port, so their requests and tokens are counted per
agent. Set `meter_clients: false` in settings to point them at the engine
directly.

Two exceptions never go through the gateway. Claude Code speaks the Anthropic
Messages API, which the gateway does not translate: it is pointed straight at
an engine that advertises `messages` (an xe-serve build), and refused with the
reason on any other engine. Codex is pointed straight at an xe-serve build
that advertises `responses`, which saves the translation hop; every other
engine keeps the gateway's Responses-to-Chat translation. Cline is a VS Code
extension: there is nothing to open, so the launcher prints its settings.
"""
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from . import catalog, paths, runtime
from .locks import LOCK, STATE_LOCK

CLIENT_IDS = ("pi", "omp", "droid", "codex", "deepseek", "claude", "opencode", "aider", "cline",
              "webui", "none")
AGENTS = ("pi", "omp", "droid", "codex", "deepseek", "claude", "opencode", "aider", "cline")
LABELS = {"pi": "Pi", "omp": "OMP", "droid": "Droid", "codex": "Codex", "deepseek": "DeepSeek",
          "claude": "Claude Code", "opencode": "opencode", "aider": "Aider", "cline": "Cline",
          "webui": "Web UI", "none": "No app"}
BINARIES = {"pi": "pi", "omp": "omp", "droid": "droid", "codex": "codex", "deepseek": "npx",
            "claude": "claude", "opencode": "opencode", "aider": "aider"}
# Agents with no program to open: the launcher prints what to enter instead.
PRINT_ONLY = ("cline",)
# The wire protocol an agent speaks that not every engine has, and the engine
# whose builds advertise their protocols in `GET /v1/capabilities`.
PROTOCOL_OF = {"claude": "messages", "codex": "responses"}
CAPABILITY_ENGINE = "xeserve"
CHOOSE_MESSAGE = ("Choose Pi, OMP, Droid, Codex, DeepSeek, Claude Code, opencode, Aider, Cline, "
                  "Web UI or no client.")
TOOL_MARKERS = ("--enable-auto-tool-choice", "tool_call_parser", "tool-call-parser", "--tool_parser")


class HeadlessError(ValueError):
    """No GUI to open a terminal in; carries the command to run by hand."""

    def __init__(self, message, line):
        super().__init__(message)
        self.line = line


def daemon_port():
    server = runtime.SERVER
    return server.server_port if server is not None else int(catalog.SETTINGS.get("port", 7570))


def advertised(built, client, port=None):
    """``True`` / ``False`` / ``None``: whether the server ``built`` describes
    advertises, in ``GET /v1/capabilities``, the protocol ``client`` speaks.

    ``None`` means not known: the server is not running (a plan), or its build
    has no capabilities route. The runtime records the advertisement on a
    running entry; when it has not yet (or this is a plan), the server is
    asked now — one loopback GET. Engines other than xe-serve advertise
    nothing: for them the answer is False for a protocol-bearing agent."""
    protocol = PROTOCOL_OF.get(client)
    if not protocol:
        return None
    built = built if isinstance(built, dict) else {}
    if built.get("engine") != CAPABILITY_ENGINE:
        return False
    caps = built.get("capabilities")
    if not (isinstance(caps, dict) and caps.get("known")) and port:
        from .xeserve_api import capabilities
        caps = capabilities(port)  # unknown when nothing answers there
    if not (isinstance(caps, dict) and caps.get("known")):
        return None
    from .xeserve_api import has_protocol
    return has_protocol(caps, protocol)


def protocol_problem(client, built, port=None):
    """Why ``client`` cannot talk to the server ``built`` describes, or None.

    Asked before a launch and whenever a plan is drawn, so an agent that
    needs a protocol this engine does not have is refused up front — not
    after the model has loaded. Codex is never refused: the gateway
    translates the Responses API for engines without it."""
    if client not in PROTOCOL_OF or client == "codex":
        return None
    if advertised(built, client, port) is False:
        engine = (built or {}).get("engine") or "this engine"
        if engine == CAPABILITY_ENGINE:
            return ("Claude Code needs an engine with a native Anthropic Messages API (POST /v1/messages); "
                    "this xe-serve build does not list `messages` in GET /v1/capabilities. Update xe-serve, "
                    "or open another agent.")
        return (f"Claude Code needs an engine with a native Anthropic Messages API (POST /v1/messages); "
                f"the {engine} engine has none. Serve the model with xe-serve (a build that lists "
                "`messages` in GET /v1/capabilities), or open another agent.")
    return None


def protocol_note(client, built, port=None):
    """What is not yet verified about ``client`` on this server, or None: the
    engine did not say which protocols it has."""
    if client in PROTOCOL_OF and advertised(built, client, port) is None \
            and (built or {}).get("engine") == CAPABILITY_ENGINE:
        what = "POST /v1/messages" if client == "claude" else "POST /v1/responses"
        return (f"The engine did not answer GET /v1/capabilities, so it is not verified that this build "
                f"serves {what}, which {LABELS[client]} needs.")
    return None


def client_endpoint(client, engine_port, built=None):
    """Base URL an agent should use: the metering gateway, or the engine.

    The engine directly when it advertises the agent's own protocol (no
    proxy hop then), for an agent the gateway has no route for (Claude Code
    speaks the Anthropic Messages API), for one the launcher cannot open
    (Cline's settings are printed), or when metering is switched off."""
    origin = f"http://127.0.0.1:{int(engine_port)}"
    if client == "claude":      # never the gateway: it has no Messages route
        return origin
    direct = client == "cline" or advertised(built, client, engine_port) is True
    if not direct and catalog.SETTINGS.get("meter_clients", True) and runtime.SERVER is not None:
        from .gateway import gateway_url
        return gateway_url(daemon_port(), client if client in AGENTS else "other", engine_port)
    return origin + "/v1"


def supports_tools(entry):
    """Tool calls work when the engine was started with a tool parser, for
    llama.cpp (Jinja chat templates are on by default), for Strata (its
    server always parses the model's tool calls) and for xe-serve (native
    OpenAI tool calling)."""
    cmd = str(entry.get("cmd") or "")
    engine = entry.get("engine")
    if any(m in cmd for m in TOOL_MARKERS) or engine in ("strata", "xeserve"):
        return True
    return engine == "llamacpp" and "--no-jinja" not in cmd


def supports_vision(entry, port=None):
    """Whether the running server loaded a vision encoder.

    Prefers live ``GET /v1/capabilities`` (``vision: true/false``) when known,
    falling back to the launcher's own launch metadata or command flags."""
    entry = entry if isinstance(entry, dict) else {}
    caps = entry.get("capabilities")
    if entry.get("engine") == CAPABILITY_ENGINE:
        if not (isinstance(caps, dict) and caps.get("known")) and port:
            from .xeserve_api import capabilities
            caps = capabilities(port)
        if isinstance(caps, dict) and caps.get("known") and isinstance(caps.get("vision"), bool):
            return caps["vision"]
    vis = entry.get("vision")
    if isinstance(vis, dict) and isinstance(vis.get("on"), bool):
        return vis["on"]
    cmd = str(entry.get("cmd") or "")
    if "--no-vision" in cmd:
        return False
    return "--vision" in cmd


def _model_block(model_name, ctx, tools, vision=False):
    ctx_i = max(1, int(ctx))
    return {"id": model_name, "name": f"{model_name} (Local B70)", "contextWindow": ctx_i,
            "input": ["text", "image"] if vision else ["text"],
            "maxTokens": min(65536, max(1, ctx_i // 2)), "reasoning": True, "supportsTools": bool(tools)}


def _omp_block(pad, endpoint, model):
    inputs = ", ".join(model.get("input") or ["text"])
    return (f'{pad}b70:\n{pad}  baseUrl: {endpoint}\n{pad}  api: openai-completions\n'
            f'{pad}  apiKey: local-b70\n{pad}  models:\n{pad}    - id: {json.dumps(model["id"])}\n'
            f'{pad}      name: {json.dumps(model["name"])}\n{pad}      input: [{inputs}]\n'
            f'{pad}      contextWindow: {model["contextWindow"]}\n{pad}      maxTokens: {model["maxTokens"]}\n'
            f'{pad}      reasoning: true\n{pad}      supportsTools: {str(model["supportsTools"]).lower()}\n')


def _sync_omp(target, endpoint, model):
    text = target.read_text() if target.exists() else "providers:\n"
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    # Only replace this launcher's provider block, never scan across providers.
    indices = [i for i, line in enumerate(lines) if re.fullmatch(r"\s*b70(?:-vllm)?:\s*\n?", line)]
    if indices:
        i = indices[0]
        indent = len(lines[i]) - len(lines[i].lstrip())
        j = i + 1
        while j < len(lines):
            stripped = lines[j].strip()
            if stripped and not stripped.startswith('#') and len(lines[j]) - len(lines[j].lstrip()) <= indent:
                break
            j += 1
        new = ''.join(lines[:i]) + _omp_block(' ' * indent, endpoint, model) + ''.join(lines[j:])
    else:
        top = next((k for k, line in enumerate(lines) if re.fullmatch(r"providers:\s*\n?", line)), None)
        if top is None:
            new = ''.join(lines) + "providers:\n" + _omp_block("  ", endpoint, model)
        else:
            new = ''.join(lines[:top + 1]) + _omp_block("  ", endpoint, model) + ''.join(lines[top + 1:])
    paths.atomic_write(target, new)


def sync_harness_configs(port=8000, model_name="", model_id="", engine="", ctx=32768, entry=None):
    """Point each installed agent's B70 entry at this server. A config file is
    created only inside an agent directory that already exists."""
    if not catalog.SETTINGS.get("sync_clients", True):
        return
    ent = entry or {"engine": engine}
    tools = supports_tools(ent)
    vision = supports_vision(ent, port=port)
    model = _model_block(model_name, ctx, tools, vision=vision)
    home = Path.home()
    targets = {"pi": home / ".pi/agent/models.json", "droid": home / ".factory/settings.json",
               "omp": home / ".omp/agent/models.yml"}
    for client, target in targets.items():
        if not target.parent.is_dir():
            continue
        endpoint = client_endpoint(client, port)
        try:
            with STATE_LOCK:
                if client == "omp":
                    _sync_omp(target, endpoint, model)
                    continue
                data = json.loads(target.read_text()) if target.exists() else {}
                if client == "pi":
                    providers = data.setdefault("providers", {})
                    providers.pop("b70-vllm", None)
                    providers["b70"] = {"baseUrl": endpoint, "api": "openai-completions", "apiKey": "local-b70",
                                        "models": [model]}
                else:
                    data.setdefault("models", {})["desktop-b70"] = {
                        "name": "Desktop B70 Loaded Model", "provider": "generic-chat-completion-api",
                        "modelId": model_name, "baseUrl": endpoint}
                    custom = data.setdefault("customModels", [])
                    custom[:] = [m for m in custom if m.get("id") != "custom:Desktop-B70-Loaded-Model-0"]
                    custom.insert(0, {"id": "custom:Desktop-B70-Loaded-Model-0", "model": model_name,
                                      "displayName": model["name"], "baseUrl": endpoint, "apiKey": "local-b70",
                                      "provider": "generic-chat-completion-api", "maxOutputTokens": model["maxTokens"],
                                      "noImageSupport": not vision})
                paths.atomic_write(target, json.dumps(data, indent=2) + '\n')
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            print(f"Client config unchanged ({target}): {exc}")


def _client_argv(client, entry, endpoint, name, ctx):
    """argv + env additions for an agent; None for clients that use a shell line."""
    tools = supports_tools(entry)
    ctx = int(ctx)
    if client in ("pi", "omp"):
        return [client, "--model", "b70/" + name] + ([] if tools else ["--no-tools"]), {}
    if client == "droid":
        return ["droid", "--model", "custom:Desktop-B70-Loaded-Model-0"], {}
    if client == "codex":
        from .codex_client import codex_argv, codex_env
        return codex_argv(endpoint, name, ctx, min(16384, max(1, ctx // 4))), codex_env({})
    if client == "deepseek":
        from .dsh_client import dsh_prepare
        return dsh_prepare(endpoint, name, ctx, paths.DATA / "dsh")
    from . import agent_clients
    if client == "claude":
        return ["claude"], agent_clients.claude_env(endpoint, name, ctx)
    if client == "opencode":
        return ["opencode"], agent_clients.opencode_env(endpoint, name, ctx, tools)
    if client == "aider":
        return agent_clients.aider_argv(endpoint, name, ctx), agent_clients.aider_env()
    return None


def harness_line(cfg, built):
    """One shell line that opens the selected agent on this server (for
    Cline, the settings to enter by hand: there is nothing to run)."""
    port = int(cfg.get("port") or built.get("port") or 8000)
    name = built.get("served_name") or built.get("model_name") or cfg.get("model") or ""
    client = cfg.get("harness") or catalog.SETTINGS.get("open_with", "pi")
    ctx = built.get("ctx") or cfg.get("ctx") or 32768
    if client in AGENTS:
        endpoint = client_endpoint(client, port, built)
    else:
        endpoint = built.get("endpoint") or f"http://127.0.0.1:{port}/v1"
    # the OpenAI variables name the server's /v1 view; an agent with its own
    # variables (Claude Code) gets its own base URL after them
    shown = built.get("endpoint") or f"http://127.0.0.1:{port}/v1" if client == "claude" else endpoint
    prefix = (f"OPENAI_BASE_URL={shlex.quote(shown)} OPENAI_API_KEY=local-b70 "
              f"OPENAI_MODEL_NAME={shlex.quote(name)} ") if not paths.IS_WIN else ""
    custom = cfg.get("harness_cmd")
    if custom:
        return prefix + str(custom)
    if client == "none":
        return prefix.strip()
    if client == "webui":
        return "xdg-open http://localhost:3000"
    if client not in AGENTS:
        raise ValueError(CHOOSE_MESSAGE)
    if client in PRINT_ONLY:
        from . import agent_clients
        return agent_clients.cline_text(endpoint, name, ctx)
    argv, env = _client_argv(client, built, endpoint, name, ctx)
    extra = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
    # Claude Code must not inherit a key set for another server: the token above is the key
    unset = ""
    if client == "claude" and not paths.IS_WIN:
        from .agent_clients import CLAUDE_UNSET
        unset = f"env -u {CLAUDE_UNSET} "
    return prefix + unset + (extra + " " if extra else "") + shlex.join(argv)


TERMINALS = ("kitty", "gnome-terminal", "xfce4-terminal", "x-terminal-emulator", "xterm")
_CLIENTS_CACHE = {"ts": 0.0, "data": {}}


def _display_ok():
    """A GUI is reachable (X11 or Wayland). Headless sessions cannot open
    terminals or browsers even when every binary is installed."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _installed(client):
    if client in PRINT_ONLY:
        return True   # nothing to install: the launcher prints what to enter
    if client == "deepseek":
        from .dsh_client import dsh_installed
        return dsh_installed()
    return bool(shutil.which(BINARIES[client]))


def clients_available():
    """Which target clients this machine can actually open right now.
    Cached briefly: /api/state polls this. webui is an external app the
    launcher does not manage — availability is a live port probe, cached."""
    import socket as _socket
    now = time.monotonic()
    if now - _CLIENTS_CACHE["ts"] < 10:
        return _CLIENTS_CACHE["data"]
    term = next((name for name in TERMINALS if shutil.which(name)), None)
    webui = False
    try:
        with _socket.create_connection(("127.0.0.1", 3000), timeout=.3):
            webui = True
    except OSError:
        pass
    display = _display_ok()
    data = {}
    for client in AGENTS:
        data[client] = {"installed": _installed(client), "openable": display}
        if client in PRINT_ONLY:
            # opened with any display, or none: the settings are only printed
            data[client].update(openable=True, print_only=True)
    data.update({
        "webui": {"installed": webui, "openable": display,
                  "url": "http://localhost:3000",
                  "detail": "" if webui else "no server answered on localhost:3000"},
        "none": {"installed": True, "openable": True},
        "terminal": {"installed": bool(term), "name": term or ""},
        "display": {"available": display,
                    "reason": "" if display else "no DISPLAY/WAYLAND_DISPLAY in this session — "
                                                 "copy the client command instead"},
    })
    _CLIENTS_CACHE.update(ts=now, data=data)
    return data


def _terminal_argv(title, command):
    for name in TERMINALS:
        binary = shutil.which(name)
        if not binary:
            continue
        if name == "kitty":
            return [binary, "--title", title, "sh", "-c", command]
        if name == "gnome-terminal":
            return [binary, "--title", title, "--", "sh", "-c", command]
        if name == "xfce4-terminal":
            return [binary, "--title", title, "-e", "sh -c " + shlex.quote(command)]
        return [binary, "-e", "sh", "-c", command]
    return None


def open_harness(cfg, built):
    """Open the target client for a READY server. Returns {line, opened,
    client}: opened is True only when a client process was actually spawned —
    server readiness (the caller's gate) and app-open success stay separate
    facts, and failures raise ValueError with the exact reason."""
    if built.get("status") != "running":
        raise ValueError("Wait for this server to be ready before opening a client.")
    client = cfg.get("harness") or catalog.SETTINGS.get("open_with", "pi")
    if client in AGENTS and not _installed(client):
        hint = {"deepseek": "install Node.js (npx) — the DeepSeek harness runs as npx @deepseek-ai/dsh"}.get(
            client, f"`{BINARIES[client]}` is not on PATH")
        raise ValueError(f"{LABELS[client]} is not installed: {hint}.")
    # an agent that needs a protocol this engine does not have is refused here,
    # with the reason, before anything is opened
    problem = protocol_problem(client, built, built.get("port") or cfg.get("port"))
    if problem:
        raise ValueError(problem)
    if client in AGENTS:
        # the config files must match this server before the agent reads them
        sync_harness_configs(built["port"], built.get("served_name") or built.get("model_name") or "",
                             built.get("model_id"), built.get("engine"), built.get("ctx") or 32768, entry=built)
    line = harness_line(cfg, built)
    note = protocol_note(client, built, built.get("port") or cfg.get("port"))
    if client == "none":
        return {"line": line, "opened": False, "client": "none", "note": note}
    if client in PRINT_ONLY:
        # nothing to open on any display: the caller shows `line`
        return {"line": line, "opened": False, "client": client, "printed": True, "note": note}
    if not _display_ok():
        raise HeadlessError("No display available in this session (headless) — the server is ready; "
                            "copy the client command and run it where you have a GUI.", line)
    if paths.IS_WIN:
        argv = catalog.SETTINGS["terminal_windows"] + [line]
    elif client == "webui":
        argv = ["xdg-open", "http://localhost:3000"]
    else:
        # start in the user's work folder; keep the terminal open after the agent exits
        workdir = Path(os.path.expanduser(catalog.SETTINGS.get("agent_dir") or "~"))
        command = (f"cd {shlex.quote(str(workdir))} 2>/dev/null; {line}; "
                   f"printf '\\n%s exited. Press Enter to close.' {shlex.quote(LABELS.get(client, client))}; read _")
        argv = _terminal_argv(f"{LABELS.get(client, client)} · {built.get('served_name') or 'B70'}", command)
        if argv is None:
            raise ValueError("No terminal found. Copy the client command and run it in a terminal.")
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    runtime.TRANSIENT_PROCS.append(proc)
    try:
        # terminal emulators legitimately fork+exit 0; a nonzero immediate
        # exit is a real open failure and must not be reported as success
        rc = proc.wait(timeout=1.2)
    except subprocess.TimeoutExpired:
        rc = None
    if rc not in (None, 0):
        raise ValueError(f"Client ({client}) exited immediately with code {rc} — "
                         "copy the client command and run it in a terminal.")
    with LOCK:
        entry = runtime.RUNNING.get(built.get("id", ""))
        if entry is not None:
            entry["client_open"] = time.strftime("%Y-%m-%d %H:%M:%S")
            entry["client"] = client
    return {"line": line, "opened": True, "client": client, "note": note}
