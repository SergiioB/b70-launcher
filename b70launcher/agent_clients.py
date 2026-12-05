"""Launch argv + env for agents that need no config file, and the settings
Cline takes by hand.

Every function returns plain data (argv, env) for ``harness.py`` to render as
one shell line — the pattern of ``codex_client.py``: nothing is written into
a user's own configuration. The one file written is the model metadata aider
reads (``--model-metadata-file``), kept in the launcher's state folder.

The base URL each function takes is whatever ``harness.client_endpoint``
chose: the launcher's metering gateway, or the engine itself when it speaks
the agent's own protocol.
"""
import json
from pathlib import Path

from . import paths

#: The launcher's placeholder bearer. The gateway ignores it and every engine
#: this launcher runs accepts any non-empty key on loopback.
API_KEY = "local-b70"
#: Claude Code's request timeout: long prefills on a big context take minutes.
API_TIMEOUT_MS = 900000
#: An environment variable that must not reach Claude Code: set, it is sent as
#: the key instead of the auth token, and a stale one then masks this server.
CLAUDE_UNSET = "ANTHROPIC_API_KEY"


def max_output(ctx):
    """A reply's token budget for a context of ``ctx``: a quarter of it, at
    most 32K (the same rule the launcher gives Pi, OMP, Droid and Codex)."""
    return min(32000, max(1, int(ctx) // 4))


def _no_proxy(env):
    """Loopback hosts bypass any ambient HTTP proxy, in both spellings
    curl/libcurl and Node honour (a proxy in the environment breaks 127.0.0.1)."""
    hosts = [part.strip() for part in env.get("NO_PROXY", "").split(",") if part.strip()]
    for host in ("127.0.0.1", "localhost", "::1"):
        if host not in hosts:
            hosts.append(host)
    value = ",".join(hosts)
    env["NO_PROXY"] = env["no_proxy"] = value
    return env


def _int(ctx):
    try:
        return max(1, int(ctx))
    except (TypeError, ValueError):
        return 32768


def anthropic_base(url):
    """``ANTHROPIC_BASE_URL``: the server's origin, without ``/v1`` — Claude
    Code appends ``/v1/messages`` itself."""
    url = str(url or "").rstrip("/")
    return url[:-3] if url.endswith("/v1") else url


def claude_env(base_url, model, ctx):
    """Environment that points Claude Code at ``base_url`` (the origin, see
    :func:`anthropic_base`) and makes every model slot this server's model."""
    model = str(model)
    return _no_proxy({
        "ANTHROPIC_BASE_URL": anthropic_base(base_url),
        "ANTHROPIC_AUTH_TOKEN": API_KEY,
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "ANTHROPIC_SMALL_FAST_MODEL": model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "API_TIMEOUT_MS": str(API_TIMEOUT_MS),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_output(ctx)),
    })


def opencode_config(base_url, model, ctx, tools=True):
    """The provider block opencode reads from ``OPENCODE_CONFIG_CONTENT``: one
    OpenAI-compatible provider named ``b70`` whose only model is this
    server's, with its real context window."""
    return {
        "provider": {"b70": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "B70 Local Engine",
            "options": {"baseURL": str(base_url), "apiKey": API_KEY},
            "models": {str(model): {"limit": {"context": _int(ctx), "output": max_output(ctx)},
                                    "tool_call": bool(tools), "reasoning": True}},
        }},
        "model": "b70/" + str(model),
    }


def opencode_env(base_url, model, ctx, tools=True):
    config = json.dumps(opencode_config(base_url, model, ctx, tools), separators=(",", ":"))
    return _no_proxy({"OPENCODE_CONFIG_CONTENT": config})


def aider_argv(base_url, model, ctx, aider_bin="aider", state_dir=None):
    """argv for aider against ``base_url`` (the ``.../v1`` root). Aider sizes a
    model's context from its own table and treats an unknown model as tiny, so
    the real window is handed to it in a metadata file the launcher owns."""
    folder = Path(state_dir) if state_dir else paths.DATA / "aider"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / "models.json"
    metadata.write_text(json.dumps({"openai/" + str(model): {
        "max_input_tokens": _int(ctx), "max_output_tokens": max_output(ctx)}}))
    return [aider_bin, "--model", "openai/" + str(model), "--openai-api-base", str(base_url),
            "--openai-api-key", API_KEY, "--model-metadata-file", str(metadata),
            "--no-show-model-warnings"]


def aider_env():
    return _no_proxy({})


def cline_settings(base_url, model, ctx):
    """What to enter in the Cline extension's provider settings, as
    ``(label, value)`` rows. Cline is a VS Code extension: there is no program
    to open, so the launcher prints these instead."""
    return [("Provider", "OpenAI Compatible"), ("Base URL", f"{str(base_url).rstrip('/')}/v1"
                                                 if not str(base_url).rstrip("/").endswith("/v1")
                                                 else str(base_url).rstrip("/")),
            ("API Key", API_KEY), ("Model ID", str(model)),
            ("Context window", f"{_int(ctx):,} tokens"),
            ("Max output", f"{max_output(ctx):,} tokens")]


def cline_text(base_url, model, ctx):
    rows = cline_settings(base_url, model, ctx)
    width = max(len(label) for label, _value in rows)
    head = "Cline is a VS Code extension, so there is nothing to open: enter these in its provider settings."
    return head + "\n" + "\n".join(f"  {label.ljust(width)}  {value}" for label, value in rows)
