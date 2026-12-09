"""What a running xe-serve says about itself: ``GET /health`` and ``GET /v1/capabilities``.

Both are loopback GETs with short timeouts, asked only once the server already
answered ``/v1/models``. A build earlier than the one that added
``/v1/capabilities`` answers 404 for it: that means "this engine does not
advertise its protocols", never an error, so every caller goes through
:func:`has_protocol` and treats an unknown advertisement as absent.
"""
import json
import urllib.error
import urllib.request

# How each protocol may be spelled in a capabilities document.
_PROTOCOL_ALIASES = {
    "chat": ("chat", "chatcompletions"),
    "completions": ("completions", "textcompletions", "legacycompletions"),
    "messages": ("messages", "anthropicmessages"),
    "responses": ("responses", "openairesponses"),
}


def _norm(name):
    return "".join(ch for ch in str(name or "").lower() if ch.isalnum())


def _get(port, path, timeout=1.5):
    """Parsed JSON body of a loopback GET, or ``(None, why)``."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}{path}", timeout=timeout) as response:
            if getattr(response, "status", 200) != 200:
                return None, f"HTTP {response.status}"
            return json.loads(response.read(1 << 20).decode("utf-8", "replace")), ""
    except urllib.error.HTTPError as exc:
        exc.close()
        return None, f"HTTP {exc.code}"
    except (OSError, ValueError) as exc:
        return None, str(exc) or type(exc).__name__


def health(port, timeout=1.5):
    """``GET /health`` as a dict (status, model, device, vram_gib, max_seq), or None."""
    body, _why = _get(port, "/health", timeout)
    return body if isinstance(body, dict) else None


def parse_capabilities(obj):
    """A ``/v1/capabilities`` document in the shape the launcher reads:
    ``{"known", "protocols", "version", "max_seq", "max_concurrent",
    "prefix_cache", "tier", "tools", "reasoning"}``.

    ``known`` is False whenever the document is missing or is not the
    advertised shape; such a document advertises no protocol, so nothing is
    ever routed to an endpoint on the strength of it."""
    if not isinstance(obj, dict) or not isinstance(obj.get("protocols"), list):
        return {"known": False, "protocols": []}
    protocols = set()
    for name in obj["protocols"]:
        if isinstance(name, str) and name.strip():
            protocols.add(name.strip().lower())
    out = {"known": True, "protocols": sorted(protocols)}
    version = obj.get("version")
    out["version"] = version.strip() if isinstance(version, str) and version.strip() else None
    for key in ("max_seq", "max_concurrent"):
        value = obj.get(key)
        out[key] = value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None
    for key in ("prefix_cache", "tools", "reasoning", "vision"):
        value = obj.get(key)
        out[key] = value if isinstance(value, bool) else None
    tier = obj.get("tier")
    out["tier"] = dict(tier) if isinstance(tier, dict) else None
    return out


def capabilities(port, timeout=1.5):
    """``GET /v1/capabilities`` of a running server, or an unknown document
    when the build has no such route (404) or did not answer."""
    body, _why = _get(port, "/v1/capabilities", timeout)
    return parse_capabilities(body)


def has_protocol(caps, name):
    """Whether a capabilities document advertises protocol ``name``
    (``chat``, ``completions``, ``messages``, ``responses``). Unknown is False:
    an engine that says nothing about its routes is not trusted to have one."""
    if not isinstance(caps, dict) or not caps.get("known"):
        return False
    wanted = _norm(name)
    for alias in _PROTOCOL_ALIASES.get(_norm(name), (wanted,)):
        if alias in {_norm(p) for p in caps.get("protocols") or []}:
            return True
    return False


def probe(port, timeout=1.5):
    """``(health, capabilities)`` of a running server; either part is an
    unknown/empty value when the build does not answer that route."""
    return health(port, timeout), capabilities(port, timeout)
