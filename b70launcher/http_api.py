"""Loopback-only JSON API and authenticated desktop surface."""
import hmac
import json
import mimetypes
import re
import secrets
import shutil
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from . import builders, catalog, downloads, gateway, hardware, harness, launch_errors, paths, requestlog, runtime, scan, selfupdate, storage, telemetry
from .locks import LOCK

API_TOKEN = ''
BOOTSTRAPS = {}


def bootstrap_nonce():
    nonce = secrets.token_urlsafe(24)
    BOOTSTRAPS[nonce] = time.monotonic() + 30
    return nonce


def scan_response():
    sc = scan.scan_blocking()
    matches = {}
    for model in catalog.RECIPES.get('models', []):
        matches[model['id']] = {}
        for engine in model['recipes']:
            det, reason = scan.detect_status(model, engine)
            det = det or {}
            matches[model['id']][engine] = {'detected': bool(det), 'path': det.get('path'),
                                           'size_mib': det.get('size_mib'), 'ctx_native': det.get('ctx'),
                                           'reason': reason,
                                           'needs': scan.recipe_needs(model, engine, det)}
    probe = Path(catalog.SETTINGS.get('models_dir') or '~').expanduser()
    while not probe.is_dir() and probe != probe.parent:
        probe = probe.parent
    try:
        free_gb = round(shutil.disk_usage(probe).free / 1073741824, 1)
    except OSError:
        free_gb = None
    return {'state': sc.get('state'), 'ts': sc.get('ts'), 'error': sc.get('error'),
            'roots': sc.get('roots', []), 'catalog': sc.get('catalog', []), 'matches': matches, 'free_gb': free_gb}


LAST_UI_POLL = 0.0  # monotonic time of the last /api/state call (a window is open)


def state_response():
    global LAST_UI_POLL
    LAST_UI_POLL = time.monotonic()
    running = runtime.servers_snapshot()
    return {'recipes': catalog.RECIPES, 'settings': catalog.SETTINGS, 'running': running,
            'version': paths.VERSION, 'is_win': paths.IS_WIN,
            'update': dict(catalog.UPDATE_INFO, install=selfupdate.status()),
            'recipe_notices': catalog.recipe_notices(), 'recipes_remote': catalog.RECIPE_REMOTE,
            'preflight': runtime.preflight(reconcile=False), 'scan': {'state': scan.SCAN.get('state'), 'ts': scan.SCAN.get('ts'), 'roots': scan.SCAN.get('roots', [])},
            'clients': harness.clients_available(),
            'custom_templates': builders.CUSTOM_TEMPLATES}


SYSTEM_FOLDERS = ("/etc", "/usr", "/var", "/boot", "/bin", "/sbin", "/lib", "/lib64",
                  "/proc", "/sys", "/dev", "/root", "/home")


def _too_broad(p):
    """A scan root is the delete boundary: refuse the filesystem root, your home, anything that
    contains your home, and system folders."""
    home = Path.home().resolve()
    return p == Path('/') or p == home or p in home.parents or str(p) in SYSTEM_FOLDERS


def _settings(cfg):
    allowed = {'scan_dirs', 'models_dir', 'open_with', 'sync_clients', 'meter_clients', 'pcie_links'}
    if not cfg or set(cfg) - allowed:
        raise ValueError('Only model folders, download folder, default client, client sync, agent metering and PCIe link overrides may be changed here.')
    values = {}
    if 'scan_dirs' in cfg:
        roots = cfg['scan_dirs']
        if not isinstance(roots, list) or len(roots) > 8:
            raise ValueError('Use at most eight model folders.')
        cleaned = []
        for root in roots:
            if not isinstance(root, str) or not Path(root).expanduser().is_absolute():
                raise ValueError('Use absolute model folder paths.')
            p = Path(root).expanduser().resolve()
            if _too_broad(p) or not p.is_dir():
                raise ValueError(f'Choose an existing model folder, not an entire home or filesystem: {root}')
            if str(p) not in cleaned:
                cleaned.append(str(p))
        values['scan_dirs'] = cleaned
    if 'models_dir' in cfg:
        raw = cfg['models_dir']
        if not isinstance(raw, str) or not Path(raw).expanduser().is_absolute():
            raise ValueError('Use an absolute download folder path.')
        p = Path(raw).expanduser().resolve()
        if not p.is_dir() or _too_broad(p):
            raise ValueError('Choose an existing download folder, not your home or filesystem root.')
        values['models_dir'] = str(p)
    if 'open_with' in cfg:
        if cfg['open_with'] not in harness.CLIENT_IDS:
            raise ValueError(harness.CHOOSE_MESSAGE)
        values['open_with'] = cfg['open_with']
    for key in ('sync_clients', 'meter_clients'):
        if key in cfg:
            if not isinstance(cfg[key], bool):
                raise ValueError(f'{key} must be true or false.')
            values[key] = cfg[key]
    if 'pcie_links' in cfg:
        # merged onto the stored map so a UI can post one card at a time
        values['pcie_links'] = hardware.clean_pcie_links(cfg['pcie_links'],
                                                         catalog.SETTINGS.get('pcie_links'))
    with LOCK:
        catalog.SETTINGS.update(values)
        catalog.save_override(tuple(values))
    if set(values) - {'pcie_links'}:
        scan.start_scan_async(force=True)
    if 'pcie_links' in values:
        hardware.PREFLIGHT_CACHE["ts"] = 0   # next /api/state recomputes the link
    return dict(values, ok=True)


def _with_default_gpus(cfg):
    """An API caller that sends no `gpus` gets the daemon's default card from
    the preflight that knows which cards this launcher's own engines hold."""
    if cfg.get('gpus') is not None:
        return cfg
    model = catalog.find_model(cfg.get('model_id') or cfg.get('model') or '')
    recipe = ((model or {}).get('recipes') or {}).get(cfg.get('engine')) if model else None
    if not recipe:
        return cfg
    from .builders import common
    return dict(cfg, gpus=common.default_gpus(recipe, runtime.preflight()))


def _harness_fields(cfg, built):
    """The client line for a plan or a launch's answer. An agent that cannot
    talk to this engine (Claude Code on an engine without the Anthropic
    Messages API) is reported in `harness_error`; the launch itself is not
    refused, since the server may well be used through other clients."""
    client = cfg.get('harness') or catalog.SETTINGS.get('open_with', 'pi')
    port = cfg.get('port') or built.get('port') or 8000
    problem = harness.protocol_problem(client, built, port)
    if problem:
        return {'harness_error': problem}
    out = {}
    note = harness.protocol_note(client, built, port)
    if note:
        out['harness_note'] = note
    out['harness_line'] = harness.harness_line(cfg, built)
    return out


def _preview(cfg):
    cfg = _with_default_gpus(dict(cfg, dry_run=True))
    built = builders.build(cfg)
    if not built.get('error'):
        built.update(_harness_fields(cfg, built))
        # a plan is read before anything starts: say here what the agent cannot do
        for key in ('harness_error', 'harness_note'):
            if built.get(key):
                built.setdefault('warnings', []).append(built[key])
    return built


def _launch(cfg):
    cfg = _with_default_gpus(cfg)
    built = builders.build(cfg)
    if built.get('error'):
        return built, 400  # build() attaches error_code/title/next step when it knows the cause
    if cfg.get('dry_run'):
        runtime.launch(cfg, built)
        built.update(_harness_fields(cfg, built))
        built['id'] = built['rid']
        return built, 200
    hardware.invalidate_clients()
    hardware.PREFLIGHT_CACHE["ts"] = 0
    hardware.VRAM_CACHE.clear()
    check = runtime.preflight()
    category = 'native' if built['native'] else 'exl3' if built['kind'] == 'exl3' else 'docker'
    blocked = launch_errors.error_body(
        (check.get('blocker_info') or {}).get(category) or check['blockers_by_kind'][category],
        id=built['rid'])
    if blocked.get('error_code'):
        return blocked, 409
    if not built['detected']:
        model_id = cfg.get('model_id') or cfg.get('model') or ''
        recipe = ((catalog.find_model(model_id) or {}).get('recipes') or {}).get(built['engine']) or {}
        return launch_errors.error_body(
            launch_errors.model_missing(model_id, built['engine'], (recipe.get('download') or {}).get('repo')),
            id=built['rid']), 409
    devices = check['devices']
    free = [i for i, d in enumerate(devices) if d.get('b70') and d.get('accessible') and not d.get('busy')]
    for g in built['gpus']:
        device = devices[g] if g < len(devices) else None
        if device is None:
            return launch_errors.error_body(launch_errors.gpu_missing(g, len(devices)), id=built['rid']), 409
        if not device.get('b70'):
            return launch_errors.error_body(launch_errors.gpu_not_b70(g, device.get('label')), id=built['rid']), 409
        if not device.get('accessible'):
            return launch_errors.error_body(launch_errors.gpu_no_access(g, device.get('render')), id=built['rid']), 409
        if device.get('busy'):
            with LOCK:
                held = next((e for e in runtime.RUNNING.values()
                             if e.get('status') in runtime.HOLDING_STATES and g in (e.get('gpus') or [])), {})
                owner = held.get('id', '')
            stop_id = next((f['id'] for f in check.get('foreign') or []
                            if f.get('id') and g in (f.get('gpus') or [])), '')
            return launch_errors.error_body(
                launch_errors.gpu_busy(g, device.get('busy_by') or '', owner=owner, stop_id=stop_id,
                                       owner_state=held.get('status') or '',
                                       free_gpus=free, model_id=cfg.get('model_id'), engine=built['engine'],
                                       path=cfg.get('custom_path')), id=built['rid']), 409
    if (not cfg.get('pull') and not built['native']
            and built.get('effective_binary') and not built.get('image_hint')):
        # never a surprise multi-GB pull: ask first, with the numbers a yes
        # commits to. The isolated EXL3 dockerd has its own store, so its
        # socket is asked too — but only when it answers: before its first
        # launch it is not running yet, and the launch starts it and asks the
        # same question from the entry it creates.
        isolated = bool(built.get('docker_sock'))
        try:
            present = runtime.image_present(built)
        except launch_errors.LaunchFailure as exc:
            if not isolated or exc.code not in ('docker_daemon_down', 'docker_error'):
                return launch_errors.error_body(exc, id=built['rid']), 409
            present = None      # not up yet: the launch asks once it is
        if present is False:
            gate = runtime.image_gate(built, cfg.get('model_id') or cfg.get('model') or '',
                                      built['engine'], path=cfg.get('custom_path'))
            return launch_errors.error_body(gate, id=built['rid']), 409
    try:
        rid = runtime.launch(cfg, built)
    except launch_errors.LaunchFailure as exc:
        return launch_errors.error_body(exc, id=built['rid']), 409
    except ValueError as exc:
        return {'error': str(exc), 'id': built['rid']}, 409
    return {'id': rid, 'status': 'starting', **_harness_fields(cfg, built),
            'isolation': built.get('isolation')}, 200


def _download(cfg):
    model = catalog.find_model(cfg.get('model_id') or cfg.get('model'))
    engine = cfg.get('engine')
    if not model or engine not in model['recipes']:
        raise ValueError('Choose a model and engine.')
    plan = downloads.plan_download(model, engine)
    if not cfg.get('confirm', False):
        return plan, 200
    if plan.get('error') or not plan['enough']:
        return plan, 409
    shown = cfg.get('commits')
    if shown is not None and shown != [g['commit'] for g in plan['groups']]:
        # the user confirmed a source; a newer upload since then needs its own look
        return {**plan, 'enough': False, 'error_code': 'changed',
                'error': 'Hugging Face has a newer upload than the one you confirmed. '
                         'Look at the new source and confirm again.'}, 409
    did, error = downloads.start_download(model, engine, plan)
    return {'id': did, 'error': error}, 400 if error else 200


def _harness(cfg):
    runtime.servers_snapshot()
    with LOCK:
        entry = runtime.RUNNING.get(cfg.get('id', ''))
        if not entry:
            entry = runtime.entry_for_port(runtime.parse_port(cfg.get('port', 8000)))
        entry = dict(entry) if entry else None
    if not entry or entry.get('status') != 'running':
        raise ValueError('Choose a ready server to open a client.')
    cfg = dict(cfg, port=entry['port'])
    # open_harness reports the app-open outcome; readiness was gated above
    try:
        return harness.open_harness(cfg, entry)
    except harness.HeadlessError as exc:
        return {'error': str(exc), 'line': exc.line}, 400


def _storage_delete(cfg):
    """Sync by default (CLI); "async": true starts a background job the UI polls."""
    if cfg.get('async') and not cfg.get('dry_run'):
        return {'job': storage.start_delete(cfg.get('ids'), cfg.get('mode') or 'permanent')}
    return storage.delete(cfg.get('ids'), bool(cfg.get('dry_run')), cfg.get('mode') or 'permanent')


def _open_state_folder():
    """Open the launcher state folder (settings-override.json lives there).
    No client input: the path is fixed."""
    opened, error = storage.open_folder(paths.DATA)
    return {'ok': opened, 'path': str(paths.DATA), 'opened': opened, 'error': error}


GET_ROUTES = {
    '/api/state': state_response,
    '/api/scan': scan_response,
    '/api/power': lambda: {'power': hardware.power_probe() if not paths.IS_WIN else []},
    '/api/servers': lambda: {'running': runtime.servers_snapshot(), 'scan': {'state': scan.SCAN.get('state'), 'ts': scan.SCAN.get('ts')}},
    '/api/downloads': downloads.snapshot,
    '/api/metrics': telemetry.metrics_snapshot,
    '/api/usage': lambda: dict(telemetry.usage_summary(), **gateway.summary(), speed=requestlog.summary()),
    '/api/storage': storage.snapshot,
    '/api/storage/jobs': lambda: {'jobs': storage.jobs_status()},
}
POST_ROUTES = {
    '/api/build': _preview,
    '/api/preview': _preview,
    '/api/launch': _launch,
    '/api/download': _download,
    '/api/download/cancel': lambda cfg: {'ok': downloads.cancel_download(cfg.get('id', ''))},
    '/api/stop': lambda cfg: {'ok': runtime.stop_server(cfg.get('id', ''))},
    '/api/gpu/stop-client': lambda cfg: runtime.stop_gpu_client(cfg),
    '/api/test_prompt': runtime.test_prompt,
    '/api/harness': _harness,
    '/api/storage/refresh': lambda cfg: storage.snapshot(force=True),
    '/api/storage/delete': _storage_delete,
    '/api/storage/open': lambda cfg: storage.open_item_folder(cfg.get('id', '')),
    '/api/settings/open': lambda cfg: _open_state_folder(),
    '/api/recipes/update': lambda cfg: catalog.apply_recipe_update(cfg.get('model_id'), cfg.get('engine')),
    '/api/settings': _settings,
    '/api/update/install': selfupdate.start_install,
    '/api/update/restart': selfupdate.restart,
}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def _send(self, body, code=200, ctype='application/json'):
        self.send_response(code)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; font-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, code=200):
        self._send(json.dumps(obj).encode(), code)

    def _host_ok(self):
        return self.headers.get('Host') in ('127.0.0.1', 'localhost', f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')

    def _token_ok(self, supplied):
        # bytes: compare_digest raises TypeError on non-ASCII str input
        return bool(supplied) and hmac.compare_digest(supplied.encode('utf-8', 'surrogateescape'), API_TOKEN.encode())

    def _auth(self):
        if self._token_ok(self.headers.get('X-Launcher-Token', '')):
            return True
        name = f'b70_token_{self.server.server_port}'
        match = re.search(r'(?:^|;\s*)' + name + r'=([^;]+)', self.headers.get('Cookie', ''))
        return bool(match and self._token_ok(match.group(1)))

    def _gateway(self, method):
        if not self._host_ok():
            self._json({'error': 'unauthorized request'}, 403)
            return
        try:
            gateway.handle(self, method)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:
            try:
                self._json({'error': {'message': f'Launcher gateway failed: {exc}'}}, 500)
            except OSError:
                self.close_connection = True

    def do_GET(self):
        if self.path.startswith('/gw/'):
            self._gateway('GET')
            return
        if not self._host_ok():
            self._json({'error': 'unauthorized request'}, 403)
            return
        parsed = urllib.parse.urlsplit(self.path)
        query = urllib.parse.parse_qs(parsed.query)
        nonce = query.get('nonce', [''])[0]
        if parsed.path == '/' and BOOTSTRAPS.pop(nonce, 0) > time.monotonic():
            self.send_response(302)
            self.send_header('Location', '/')
            self.send_header('Set-Cookie', f'b70_token_{self.server.server_port}={API_TOKEN}; Path=/; SameSite=Strict; HttpOnly')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if not self._auth():
            self._json({'error': 'unauthorized request'}, 403)
            return
        try:
            if parsed.path in ('/', '/index.html'):
                self._send((paths.HERE / 'web/index.html').read_bytes().replace(b'__API_TOKEN__', API_TOKEN.encode()), ctype='text/html; charset=utf-8')
            elif parsed.path == '/api/logs':
                if query.get('id', [''])[0] not in runtime.RUNNING:
                    self._json({'error': 'no such server'}, 404)
                    return
                offset = query.get('offset', [None])[0]
                self._json(runtime.read_logs(query.get('id', [''])[0], offset))
            elif parsed.path in GET_ROUTES:
                self._json(GET_ROUTES[parsed.path]())
            elif parsed.path.startswith('/assets/'):
                root = (paths.HERE / 'web/assets').resolve()
                file = (root / parsed.path[len('/assets/'):]).resolve()
                if root not in file.parents or not file.is_file():
                    self._json({'error': 'not found'}, 404)
                    return
                self._send(file.read_bytes(), ctype=mimetypes.guess_type(str(file))[0] or 'application/octet-stream')
            else:
                self._json({'error': 'not found'}, 404)
        except (ValueError, OSError) as exc:
            self._json({'error': str(exc)}, 400)

    def do_POST(self):
        if self.path.startswith('/gw/'):
            self._gateway('POST')
            return
        port = self.server.server_port
        if (not self._host_ok() or not self._token_ok(self.headers.get('X-Launcher-Token', ''))
                or self.headers.get('Origin') not in (None, f'http://127.0.0.1:{port}', f'http://localhost:{port}')
                or self.headers.get('Content-Type', '').split(';')[0] != 'application/json'):
            self._json({'error': 'unauthorized request'}, 403)
            return
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 <= size <= 65536:
                raise ValueError('request too large')
            cfg = json.loads(self.rfile.read(size) or b'{}')
            if not isinstance(cfg, dict):
                raise ValueError('expected JSON object')
        except ValueError:
            self._json({'error': 'invalid JSON body'}, 400)
            return
        path = urllib.parse.urlsplit(self.path).path
        try:
            if path == '/api/window':
                self._json({'url': f'http://127.0.0.1:{port}/?nonce={bootstrap_nonce()}'})
                return
            if path == '/api/shutdown':
                self._json({'ok': True})
                threading.Thread(target=runtime.graceful_shutdown, args=(bool(cfg.get('stop_engines')),), daemon=True).start()
                return
            fn = POST_ROUTES.get(path)
            if not fn:
                self._json({'error': 'not found'}, 404)
                return
            result = fn(cfg)
            if path == '/api/recipes/update' and isinstance(result, dict) and not result.get('ok'):
                result = (result, 400)
            obj, status = result if isinstance(result, tuple) else (result, 200)
            self._json(obj, status)
        except (ValueError, OSError) as exc:
            self._json({'error': str(exc)}, 400)
        except Exception as exc:
            self._json({'error': f'Launcher request failed: {exc}'}, 500)
