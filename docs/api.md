# B70 Launcher HTTP API

`launcher.py` (desktop window/daemon) and `cli.py` (headless `b70` command) both
drive the same local HTTP API, served from `b70launcher/http_api.py` by a stdlib
`ThreadingHTTPServer` on `127.0.0.1`, default port `7570` (`settings.json`
`port`, override with `--port`). The route tables `GET_ROUTES` and `POST_ROUTES`
in that module are the authority; this document mirrors them. There is no
OpenAPI spec and no versioning — the served UI and the API ship together.

## Package layout

The backend lives in `b70launcher/`; `launcher.py` and `cli.py` are entry
points, not implementation:

| module | contents |
|---|---|
| `paths.py` | `VERSION`, install/state/log paths, per-port token read/write, atomic writes |
| `locks.py` | the shared `LOCK`, `STATE_LOCK`, `USAGE_LOCK` |
| `catalog.py` | `recipes.json` + `settings.json` load, user overrides, remote recipe overlay, update check |
| `scan.py` | disk scan, artifact detection/quant pinning, context resolution |
| `hardware.py` | GPU preflight (device list, per-kind blockers, busy attribution), power/VRAM probes |
| `launch_errors.py` | why a launch failed: one `LaunchFailure` per cause (code, title, message, next steps). Docker, port and GPU checks, engine-log classification, load-timeout wording, image-pull progress. `cli.py` and `web/index.html` render its fields and classify nothing themselves |
| `images.py` | engine-image facts: the compressed size from the registry manifest (anonymous token, linux/amd64 layers, cached per image, a hung or failed probe remembered too), the estimate unpacked, what a *copy* of the image writes into another store (`disk_cost`: the store type comes from `docker info --format '{{json .DriverStatus}}'` — `io.containerd.snapshotter.v1` or the legacy graphdriver; a legacy store's `Size` *is* the unpacked layers, while on a containerd store the snapshots are read from the Engine API, `GET /images/<ref>/json?manifests=1` over the daemon's unix socket — resolved as the CLI resolves it, `DOCKER_HOST` first and otherwise `docker context inspect` (so a rootless or Docker Desktop current context is that context's daemon, not `/var/run/docker.sock`), and never a `tcp://`/`ssh://`/`npipe://` endpoint; the socket and the store type are one cached record (`daemon_info`), the read is bounded as a whole so a socket that drips bytes cannot stall a request, and `docker image inspect` never prints `Manifests`; an unreadable figure is the estimate, flagged), the free space of the store that would receive it (`docker info --format {{.DockerRootDir}}` on that socket), whether the same digest already sits in the main Docker store (an image the isolated daemon can copy instead of downloading), and the content identity of a copy (`RootFS.Layers` + config) plus the `b70-local/…` tag it is given |
| `downloads.py` | Hugging Face download plan / confirm / cancel / worker |
| `builders/` | launch command construction: `common.py`, `ovms.py`, `vllm.py`, `llamacpp.py`, `exl3.py`, `strata.py` |
| `runtime.py` | server state machine, launch/stop/adopt, snapshots, preflight entry point |
| `telemetry.py` | engine metrics scraping, token accounting, usage history |
| `harness.py` | client config sync and terminal spawning |
| `http_api.py` | the API described here (route tables + auth middleware) |
| `exl3_stack.py` | isolated containerd/dockerd startup for EXL3 recipes |

Importing any module has no side effects; the entry point calls
`paths.init_state(port)` and `catalog.load()` explicitly.

## Transport rules

- **Host header**: `127.0.0.1`, `localhost`, `127.0.0.1:<port>`, or
  `localhost:<port>` for this server's port. Anything else gets
  `403 {"error": "unauthorized request"}`.
- **Token**: `paths.write_token(port)` writes `secrets.token_urlsafe(32)` to
  `<state>/token-<port>` (mode 0600) at startup. `GET /?nonce=<nonce>` and
  `POST /api/window` are the only ways to hand the token to a browser.
- **GET** needs the token, via either
  - `X-Launcher-Token: <token>` header, or
  - the `b70_token_<port>` cookie (`HttpOnly`, `SameSite=Strict`, `Path=/`).
  Otherwise `403 {"error": "unauthorized request"}`.
- **Nonce bootstrap**: `POST /api/window` mints a nonce (`secrets.token_urlsafe(24)`,
  valid 30 s) and returns it as `/?nonce=<nonce>`. A GET of that URL is consumed
  on first use (`BOOTSTRAPS.pop`) and answers `302` to `/` with
  `Set-Cookie: b70_token_<port>=<token>; Path=/; SameSite=Strict; HttpOnly`, so
  the token never appears in the page URL. There is no `?token=` bootstrap.
- **POST** needs all of: valid Host, `X-Launcher-Token` header (the cookie alone
  is not accepted), `Origin` absent or exactly `http://127.0.0.1:<port>` /
  `http://localhost:<port>`, `Content-Type: application/json`, and a JSON object
  body of at most 64 KiB. Otherwise `403`.
- Responses are JSON with `Cache-Control: no-store`,
  `X-Content-Type-Options: nosniff`, and
  `Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`.
- Errors: unknown path `404 {"error": "not found"}`; malformed JSON body
  `400 {"error": "invalid JSON body"}`; a `ValueError`/`OSError` inside a handler
  `400 {"error": "<message>"}`; any other POST exception
  `500 {"error": "Launcher request failed: <exc>"}`. Broken-pipe writes while
  sending a response are swallowed.

## GET endpoints

Served from `GET_ROUTES` plus three special paths (`/`, `/index.html`,
`/api/logs`).

### `GET /` and `GET /index.html`

Serves `web/index.html` with `__API_TOKEN__` replaced by the session token
(`text/html; charset=utf-8`). The page then talks to the API with the
`X-Launcher-Token` header for both GETs and POSTs.

### `GET /api/state`

Full launcher state; the UI polls it every ~2.5 s (power every ~1.5 s).

```json
{
  "recipes":  "merged catalog: recipes.json + recipes-remote.json overlay + recipe_overrides",
  "settings": "merged settings.json + settings-override.json",
  "running":  ["server entries, see POST /api/launch"],
  "version":  "0.6.17",
  "is_win":   false,
  "update":   {"checked": true, "has_update": false, "latest_version": "", "message": "", "download_url": "https://xecores.com/start#install-launcher"},
"recipe_notices": {"<model_id>:<engine>": {"model_id", "engine", "model_name", "local_ver", "remote_ver", "note", "recommended", "is_new", "can_apply"}},
  "recipes_remote": {"checked": true, "catalog_ver": "2026-10-15.2", "recipes_url": "...", "entries": {"<model_id>:<engine>": {"ver", "note", "recommended"}}},
  "clients": {"pi": {"installed", "openable"}, "omp": {...}, "droid": {...}, "codex": {...}, "deepseek": {...},
              "webui": {"installed", "openable", "url", "detail"},
              "none": {"installed": true, "openable": true},
              "terminal": {"installed", "name"}, "display": {"available", "reason"}},
  "custom_templates": {"llamacpp": {...}, "openvino": {...}, "vllm": {...}, "exl3": {...}},
  "preflight": {"devices": [...], "blockers": [...], "blockers_by_kind": {"native": [], "docker": [], "exl3": []},
                "notes": ["..."], "profile": {"b70_count": 1, "cards": [...]},
                "default": {"model_id", "engine", "reason", "gpus": [0]}},
  "scan": {"state": "idle|scanning|done", "ts": 0, "roots": ["..."]}}
 ```

`clients` reports which target applications this machine can open right now
(cached ~10 s): `installed` = binary present (`webui`: a server answered on
localhost:3000), `openable` = a GUI display is reachable. `custom_templates`
is `builders.CUSTOM_TEMPLATES` verbatim, so clients don't duplicate engine
defaults. Server entries in `running` additionally carry the launch-time
recipe snapshot — `quant`, `variant`, `found_name`, `custom`, `recipe_ver`,
`ctx_source`, `detected_path`, `artifact_mib`, `client` (target app), and
`client_open` (timestamp of the last successful app open) — plus `ready`
(true exactly when `status` is `running`, i.e. the endpoint answered
`/v1/models`). These fields never change after launch: later catalog, scan
or settings edits do not rewrite an existing session (`served_name` is the
one exception — the engine reports it at first ready). `image` is the container
image the entry runs. `engine_started_at` is when the engine process or
container actually started (a download or copy before it is not part of the
load), and `load_s` — recorded in `load-history.json` and turned into
`load_expected_s`/`load_last_s` — is `ready_at - engine_started_at`.

A session that stopped says why: `error` (one plain sentence), `error_code`,
`error_title`, `error_next` (the fix steps), `exitcode` and `log_tail` (the last
meaningful lines of its log, at most 8; when a process the engine started logged an
error with a traceback — vLLM's `(EngineCore pid=…) ERROR` lines — the frame it was
raised in, its exception line and the log's last line, because the parent only
summarises it). The cause is only named when the exit status
or an exact log line shows it: `oom` (`memory` is `gpu`, `system` or `unknown`),
`ctx_too_large` (vLLM's check that one request of the model's max seq len fits in the
KV cache: `ctx`, `kv_needed_gib`, `kv_available_gib`, `ctx_max_fit` — vLLM's estimate,
null when it gave none — and `suggested_ctx`, the estimate rounded down, absent below
1,024 tokens (`--ctx` reads 1–512 as thousands, and less is no fix); never claimed for a
kill or crash signal; the fix steps name `--ctx`, a free card and `--kv fp8` only
when they apply), `engine_killed` (signal 9), `engine_crash`, `bad_flag`, `file_missing`,
`file_permission`, `gpu_unavailable`, `port_in_use`, `docker_error`,
`docker_gpu_runtime`, `docker_permission`, `docker_daemon_down`. Anything else is
`engine_exited` (`engine_stopped` once the engine had been serving) with the tail and
`b70 logs <id>`. An engine image that is not in Docker is never downloaded unasked:
without `pull: true` the launch answers `409` with code `image_not_pulled` (the image,
the registry, the `--pull` command) before anything starts. That pre-check also
runs for the isolated EXL3 daemon, which has a store of its own: its socket is
asked whenever it answers, so the app's confirm and the CLI's question appear
before anything starts. Before its first launch that dockerd is not running, so
the check cannot answer — the entry then ends with the same `image_not_pulled`
body, and both clients ask the same question from it (the CLI relaunches with
`pull: true`, the app relaunches with the settings on screen plus `pull: true`,
and it drops the question on every other outcome so a stale one can never
relaunch an older recipe later). The
message carries the measured numbers — `compressed_bytes` and `unpacked_bytes`
(an estimate, about four times the compressed size, for a download; for a copy
it is what `docker save | docker load` will write, measured by Docker itself)
plus `free_bytes`,
`after_bytes`, `floor_bytes` and `store` for the disk that would receive it —
and says the size is unknown when the registry cannot be asked (`images.size()`
answers from a cache and waits at most ~3.5 s for the registry, in a background
thread). `copy_from` is set when the same pinned digest already sits in the
main Docker store: an image the isolated EXL3 daemon cannot see is never called
"not on this computer"; with `pull: true` it is copied (`docker save | docker
load`) instead of downloaded, and the entry's `pull` block shows
`mode: "copy"`, `source` (the socket it came from) and the same `pct`/`detail`
progress. `unpacked_bytes` for a copy is the unpacked size, never the source
daemon's `Size`: with the containerd image store that field is the compressed
content only (7.78 GB for an EXL3 image whose copy writes 22.3 GiB). The
store type is read from `docker info`'s `DriverStatus`, and on the containerd
store the figure comes from the Engine API (`GET
/images/<ref>/json?manifests=1` on the daemon's unix socket,
`Manifests[].ImageData.Size.Unpacked`) — the CLI never prints `Manifests`,
whatever the store is. When that cannot be read (no socket, a remote
`DOCKER_HOST`, an API that will not answer) the number is the four-times
estimate, labelled as one. The `pct` of a copy counts the bytes `docker save`
streams (the compressed blobs on a containerd source), not the unpacked bytes
`docker load` writes: the two are different quantities.
A pull or copy whose estimate would leave the store under 10 GiB or
under 10% of the disk free is refused with code `disk_low` (the estimate, the
free space and the shortfall) unless the request sets `pull_anyway: true`.
When the numbers say it will not fit, `image_not_pulled` carries that in
`disk_ok: false` and its next steps are the ways to make room (free space,
move the store) plus the explicit `--pull --pull-anyway` override: a
question never leads with the command `disk_low` is about to refuse.

A copy is proved before anything runs under it, because `docker save | docker
load` keeps neither the digest nor the image id: the address in the main store
is the registry's manifest digest, the copy on the classic store is identified
by its config digest, so equal ids prove nothing. `images.identity()` reads
`RootFS.Layers` (the diff ID of every layer) and the image config from both
daemons; a copy that does not match is removed (`docker image rm`) and the
entry ends with code `image_copy_failed` (message, `socket`, `detail`) — never
with a silent download, since a download is a different yes. A copy that does
match is tagged `b70-local/<repo-basename>:<digest hex prefix>`
(`images.local_tag`; Docker cannot tag by digest), and from then on the launch
that daemon runs uses that tag whenever the pinned reference itself is absent:
`docker run repo:tag@sha256:…` against a store that only holds the copy would
make Docker download the whole image again, on every launch. The tag is never
trusted by its name — anyone can `docker tag` anything into that namespace — so
it is checked again before it is run: its `images.identity()` is compared with
the pinned image in the main Docker store while that store still has it, and
otherwise with the identity the launcher recorded when it made and proved the
copy (`image-copies.json` in the launcher state folder). A tag that matches
neither is not run: the launch asks for the image again. A copy is only
possible for a reference that pins its digest (the tag is derived from it), so
a tag-only image is refused with `image_copy_failed` and `pinned: false`
before a byte is streamed, and the same happens when the main store cannot
describe the image — a copy that cannot be proved is not worth streaming.
A main store that will not export the image (a pruned layer, a busy daemon) also
ends in `image_copy_failed`, carrying save's own error: a `load` that failed
after a failed save only ever saw the short stream that followed, so its
"unexpected EOF" is not reported as a network problem. A copy that fails never
becomes a download: the next steps offer `--pull` explicitly.

No `docker run` this launcher builds relies on Docker's default pull. Every
container plan carries `--pull=never` (`common.run_head`, Docker >= 20.10), so
the image a launch names is one it has already checked, copied and proved, and
the launch's own question is the only way one arrives. An image that is missing
at run time — a copy without a digest, a tag removed between the presence check
and the run, any race — fails the run instead of pulling up to 32 GB, and a
`b70-local/…` name can never resolve on Docker Hub.
With `pull: true`, while the image is fetched the entry is `starting` with
`phase` `pulling image` and `pull: {image, label, note, pct, layers_done,
layers_total, detail, started, finished, free_gb, mode, source}` — `pct` is
null until Docker reports progress, `mode` is `pull` or `copy` and `source` is
the socket a copy came from.
`first_load_note` is the engine kind's
first-load sentence, and `slow_load` — the same four fields, code `load_slow` — is
present once a load is well past its usual time.
Preflight is cached for 10 s (`hardware.PREFLIGHT_CACHE`); `runtime.preflight()`
re-runs `enrich_busy` on top so the `busy`/`busy_by` fields are current. A B70 is
identified by PCI ID `8086:e223`, from any board partner (the subsystem ID only
names the board vendor: Intel reference `8086:1701`, ASRock `1849:6025`, …).

`preflight.blockers` is a list of sentences, one per problem; `preflight.blocker_info`
holds the same blockers per launch kind (`native`, `docker`, `exl3`) and as `all`, each
as `{error_code, error_title, error, error_next, …}` — a stable code, a short title,
the sentence and the fix steps (`b70launcher/launch_errors.py`). At most one GPU
blocker is reported: `gpu_none` (no render node), `gpu_not_b70` (no card with PCI ID
`8086:e223`), `gpu_no_access` (a B70 this user cannot open). Docker blockers are
`docker_missing`, `docker_daemon_down`, `docker_remote` (`DOCKER_HOST`/`DOCKER_CONTEXT`
set) and `docker_permission`, whose message names the group that owns the socket
(`socket`, `group` in the details).

Each `preflight.devices[]` entry carries `pcie: {gen, width, gt_s, max_gen,
max_width, gbps, source, detected}`. `gen`/`width` are the link the card
trained at, read from the root port above it (the B70's internal switch
reports a virtual 2.5 GT/s x1 below that and is ignored); `max_gen`/`max_width`
are the card's own maximum from its uplink; `gbps` is the approximate one-way
bandwidth. `source` is `sysfs`, `user` (a `pcie_links` override, with the sysfs
values kept in `detected`), or `unknown` (all null). The UI shows the link on
every GPU choice and warns when a multi-card recipe would run over a narrower
or uneven link; `POST /api/build` adds the same warning.

Each device also carries display fields: `is_display` (any DRM connector under
`/sys/class/drm/<card>-*/status` reads `connected`, or — when no connector
status is readable — a desktop-class client holds VRAM on the card),
`desktop_vram_mib` (VRAM held by recognized desktop/compositor clients, summed
per DRM client id so an app sharing its client id is not counted twice), and
`usable_vram_mib` (`vram_free_mib` when the driver reports it, else
`vram_total_mib - desktop_vram_mib`). `preflight.clients` is the sanitized
list of every detected render-node holder —
`{pid, name, render, vram_mib, desktop, container, stoppable}` — so the UI can
show what is on each card. `desktop` rows never mark a card `busy` and are
never stoppable; `stoppable` marks a non-desktop foreign workload the
`/api/gpu/stop-client` endpoint will accept (it re-verifies everything
itself). A card counts as a display card when `is_display` is true **or** its
`desktop_vram_mib` is at least 512 MiB, and `preflight.default.gpus` is the
first free, accessible B70 that is not one — a display card only when it is the
only free card. That one choice (`hardware.default_launch_gpus`) is what the
CLI default, the picker, `POST /api/build` when no `gpus` are sent, and the
app's preselected card all use. When a launch still selects a display card
(`is_display`, or `desktop_vram_mib` ≥ 512 MiB), `POST /api/build`/`preview`
caps `--gpu-memory-utilization` to leave the measured desktop footprint plus
1 GiB untouched, steps a non-explicit `ctx` down to `ctx_safe`, and — when the
capped budget is below the recipe's own `gmu` budget — adds a warning that
names the desktop VRAM in use, says the recipe's context may not fit, and names
the free non-display card to launch on instead (`-g N`). The same sentence is
printed by `b70 launch` before it posts the launch.

### `GET /api/scan`

Artifact detection; runs `scan.scan_blocking()` (a forced rescan when the roots
changed or the last scan is older than 120 s, waiting up to 5 s for an in-flight
scan). `roots` is the configured scan dirs plus any existing Hugging Face hub
cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, else
`~/.cache/huggingface/hub`) not already covered by one of them.

```json
{
  "state": "done", "ts": 0, "error": null,
  "roots": ["/home/user/models"],
  "catalog": [{"kind": "gguf|openvino|vllm|exl3", "name", "path", "size_mib", "ctx"}],
  "free_gb": 111.0,
  "matches": {"<model_id>": {"<engine>": {"detected": true, "path": "...", "size_mib": 21504.0, "ctx_native": 131072, "reason": "", "needs": []}}}
}
```

`catalog` is every artifact found under the scan roots (depth 8, 90 s budget,
dot-dirs and common junk skipped). `free_gb` is free space on the `models_dir`
filesystem. `error` carries partial-scan notes. Each match's `reason` is `""`
when `detected` is true, `"incompatible: …"` when a same-family artifact exists
on disk but no variant satisfies the recipe (wrong format, quantization pin,
sidecar, or a sibling another recipe owns), and `"not downloaded"` when nothing
matching is on disk. `needs` lists settings the recipe needs that this machine
has not provided — `[{"setting": "xestrata_root", "hint": "…"}]` for a native
engine checkout (`xestrata_root`, `strata_root`) or `model_path` when a
recipe cannot be downloaded and its artifact is not on disk. Empty when the
recipe is ready; the UI shows it as "Setup needed".

### `GET /api/power`

`{"power": [...]}` — one entry per `xe` hwmon device, empty on Windows. Each
entry: `{index, name, pci, active, watts, cap_w, temp_c, freq_mhz, util_pct,
vram_total_gb, vram_used_gb}`. `watts` comes from `energy1_input` deltas between
calls (null on the first sample); `util_pct` is `act_freq / max_freq`, which the
UI labels "GPU clock" because the xe driver exposes no busy counter.
`vram_*_gb` is null without passwordless sudo (`/sys/kernel/debug/dri/.../vram_mm`).

### `GET /api/servers`

`{"running": [server entries], "scan": {"state", "ts"}}` — the lightweight poll
the UI uses for live status; it refreshes container status, readiness, load
phase, and token counters as a side effect. A container Docker still reports as
`created` (made, not yet started) stays `starting` while its `docker run`
client is alive; only a client exit or a stopped container is `exited`.

### `GET /api/downloads`

`{"<model_id>-<engine>": {"id", "model_id", "model", "engine", "state", "done", "total",
"pct", "speed", "eta", "dest", "quant", "started", "finished", "file",
"files_done", "files_total", "resumed_bytes", "note"?, "error"?}}` — `state` is
`queued | resolving | downloading | done | cancelled | error`. `total` is the
planned byte size and `done` includes bytes already on disk when the transfer
began (`resumed_bytes`). `speed` is bytes/s averaged over the last 5 s across
files (0 until 1 s of samples); `eta` is seconds left or null. `file` is the
file in transfer, `started`/`finished` are epoch seconds. Finished entries stay
listed until the daemon restarts. `note` names a draft/sidecar group when one
is being fetched. A 401/403 from Hugging Face stops at once (no retries, the
`.part` stays) with `error_code` `gated` or `auth` plus `repo_url`. The internal
cancel flag is not exposed.

### `GET /api/metrics`

Full telemetry snapshot for debug callers (the UI polls `/api/power` and
`/api/servers` instead, and `docker stats` only runs while a live server exists).

```json
{
  "power": [ ...same entries as /api/power... ],
  "vram":  {"used_mib", "total_mib", "source"},
  "<rid>": {"toks", "engine_mem", "tokens_in", "tokens_out", "requests",
            "tok_s", "metrics_source", "stats": {"cpu", "mem"}}
}
```

Per-server counters come from the engine's own Prometheus `/metrics`, asked
for with `Accept: text/plain` (Strata answers JSON without it)
(`metrics_source: "engine /metrics"`), falling back to log parsing
(`"engine log"`). `tok_s` is a smoothed completion rate; `stats` is
`docker stats` cpu/mem for container engines. `vram` is the first card's sysfs
`mem_info_vram_used` (`"sysfs"`) or an estimate (`artifact_mib x 1.1`).

### `GET /api/usage`

`{"sessions": [last 50 records], "totals": {tokens_in, tokens_out, requests,
sessions}, "clients": {...}, "today": {...}, "by_model": {...}, "speed": {...}}`.
`sessions`/`totals` come from `usage-history.json` (500 records kept on disk). A
session record: `{id, model, engine, port, started, ended, status, tokens_in,
tokens_out, requests, peak_tok_s, artifact_mib}`.

`clients` (all time) and `today` map an agent id (`pi`, `omp`, `droid`,
`codex`, `deepseek`, `other`) to `{requests, tokens_in, tokens_out, errors,
last_used}`; `by_model` maps a served model name to the same shape. They count
requests that went through the client gateway (below) and are stored in
`client-usage.json` in the state directory (one row per day, one year kept). A
request the agent cancelled counts as a request, not an error; an engine reply
other than HTTP 200 counts as an error and is printed in the daemon output.

`speed` is `{"by_model": [...], "recent": [newest 25 requests], "total_requests"}`
from `request-log.jsonl` in the state directory (the newest 2,000 requests). One
line per finished gateway request: `ts, client, model, engine, port, gpus, ctx,
ok, stream, tokens_in, tokens_out, wall_s` and, when measurable, `ttft_s`
(seconds to the first generated token, streaming only), `decode_tps` (streamed
tokens per second after the first token), `prefill_tps` (prompt tokens over
`ttft_s`; includes queueing and prompt-cache hits), `overall_tps` (tokens over
wall time, the only speed a non-streamed request has), and `card_j`, `avg_w`,
`j_per_ktok` (joules the engine's card or cards drew during the request, from the
xe hwmon `energy1_input` counter; it is the whole card, so a second job on it
inflates the figure). `by_model` rows give median, p10 and p90 decode speed, median
and p90 `ttft_s`, median prefill and energy per 1,000 generated tokens, per
model + engine. Failed requests are logged but excluded from the statistics.

### `GET /api/storage`

What the launcher's files occupy. `{"ts", "volumes": [{mount, total_bytes,
used_bytes, free_bytes, managed_bytes, paths}], "items": [...], "daemons":
[{name, socket, ok, error}], "summary": {models_bytes, images_bytes,
partial_bytes, suggested_bytes, suggested_count}, "roots", "scan_state"}`. Each
item is `{id, kind: model|partial|image, name, path, size_bytes, used_by:
[{model_id, name, engine, role?}], last_launched, in_use, deletable, why_kept,
suggested, hint, trash_ok}`; images add `daemon, socket, image_id, managed,
created` and carry `trash_ok: null`. Model sizes are a recursive byte count.
Image sizes are what `docker image ls` prints (disk use); layers shared with
another image free less. Images that no recipe pins (your own containers) are
listed with `managed: false` and are never deletable here. `suggested` marks
old `.part` files (untouched for 15 minutes or more) and pinned images no
downloaded model uses. `trash_ok` is true for a model/partial whose
filesystem is the one the freedesktop home trash lives on — those can be
trashed instead of deleted. Each item's `mount` names the filesystem it sits
on. The snapshot is cached for 30 s; `POST /api/storage/refresh` rebuilds it.

### `GET /api/storage/jobs`

`{"jobs": [{id, state: running|done|error, mode, ids, total, done, current,
results, freed_bytes, error, started, finished}]}` — live and recent
background deletes, newest first (10 finished jobs kept 15 minutes). One job
per delete request; ids are resolved once against the snapshot the job
started from, `current` names the item being removed, `results` grows per
item (`{id, name, kind, size_bytes, ok, method?, note?, error?}`).

### `POST /api/storage/delete`

`{"ids": ["model:ab12…", …], "dry_run": false, "mode": "trash|permanent",
"async": false}`. Ids come from the latest snapshot; the API never takes a
path. Refused per item: a running server uses it, a container uses the image,
the image is not a pinned launcher image, the path is outside every scan
root, is a scan root, or is a link. `mode` applies to models and partials:
`trash` moves them into the freedesktop home trash (`~/.local/share/Trash`+
`$XDG_DATA_HOME/Trash`, `.trashinfo` written first, `.2`/`.3` name suffixes
on collision) when that is on the same filesystem — a cross-disk item is
deleted permanently instead and its result row carries
`note: "this disk has no trash…"`. Images always go through `docker image
rm` without `--force` (`method: "docker"`). With `"async": true` the call
starts a background job (see `GET /api/storage/jobs`) and returns at once
with `{"job": {…}}`; without it the call is synchronous and returns
`{"results": [{id, name, ok, size_bytes, method?, note?, error?}],
"freed_bytes", "dry_run", "mode", "snapshot"}` (snapshot only for a real
delete).

### `POST /api/storage/open`

`{"id": "model:ab12…"}` → `{ok, path, opened, error?}` — opens the item's
folder in the desktop file manager. Models and partials only (an image is
refused with `ok: false`); the id is resolved against the current snapshot,
never a client path. On a headless session `opened` is false and `path` names
the folder so the UI can copy it.

## Client gateway `/gw/<client>/<engine_port>/v1/...`

Agents opened from the launcher get `http://127.0.0.1:<daemon port>/gw/<client>/<engine port>/v1`
as their base URL, so the launcher can count tokens per agent. No token is
needed (agents are local CLI processes), but the Host check applies and any
request carrying an `Origin` header (a web page) gets `403`. A port without a
`running` server answers `503`.

- `POST .../v1/chat/completions` and `.../v1/completions`: forwarded. A streamed
  request without `stream_options.include_usage` gets it added, and the extra
  usage-only chunk is removed before the agent sees it.
- `POST .../v1/responses` (Codex): llama.cpp, vLLM and EXL3 serve it natively;
  the gateway first merges `instructions` and developer/system messages into one
  leading system message and drops `store`/`include`. OpenVINO OVMS gets a
  Responses ↔ Chat Completions translation (`b70launcher/responses_translate.py`).
- Anything else (`GET .../v1/models`, …) is passed through unchanged.

Each server entry gains `clients: {"<client>": {requests, tokens_in,
tokens_out, errors, last_used}}` for the current session. Set
`"meter_clients": false` to point agents at the engine port directly.

### `GET /api/logs?id=<rid>&offset=<bytes>`

Byte-offset log tail, used by `b70 logs -f` and the UI log dialog.

- Without `offset`: the last 64 KiB of the log, trimmed to the last 200 lines.
- With `offset`: up to 64 KiB starting at that byte offset, untrimmed; an offset
  past the end is clamped to the file size and a negative one to zero.
- Response: `{"id", "offset", "lines", "eof"}` — pass the returned `offset` back
  on the next poll. `eof` is true when the read reached the current end of file.
- Unknown `id` → `404 {"error": "no such server"}`; a non-numeric `offset` → `400`.
  A missing log file returns an empty tail rather than an error.

### `GET /assets/<path>`

Static files under `web/assets/` (icons and engine/model logos), any file type,
`Content-Type` from `mimetypes`. Paths are resolved and must stay inside that
directory; anything else → `404 {"error": "not found"}`.

## POST endpoints

All bodies are JSON objects. `model_id` (or legacy `model`) + `engine` identify
the recipe. Fields read by the shared `builders.build()` path: `model_id`,
`engine`, `ctx`, `port`, `slots`, `kv`, `prefill` (EXL3: `int8` default or `fp16`), `cache` (`on` or `off`; omitted =
recipe default, which is `on` unless the recipe sets `prefix_caching: false`; any other value warns and uses the
recipe default), `gpus` (list of ints), `power`, `extra`
(raw engine flags string), `extra_env` (`NAME=value` lines), `mtp` (bool),
`use_docker` (bool), `dry_run`, `models_dir`, `harness`, `harness_cmd`,
`no_test`, `pull` (download a missing engine image first; default false),
`pull_anyway` (get it even when the estimate would leave the Docker disk under
10 GiB or 10% free; implies `pull`), and
`custom_path` when `model_id` is `"__custom__"`.

Native XeStrata also accepts `reasoning_effort` (`none`, `low`, `medium`, `high`, `xhigh`)
and `vision` (bool). An omitted field preserves the recipe/config default. These overrides
and `ctx` are applied to a temporary launch config; a plan or dry run never edits the source.
XeStrata supports configured contexts up to 350,000 tokens, with experimental YaRN scaling
above its 262,144-token native window.

### `POST /api/window`

`{}` → `{"url": "http://127.0.0.1:<port>/?nonce=<one-time>"}`. The nonce is
valid 30 s and consumed by the first GET that uses it. Used by `launcher.py` to
open the desktop window or browser, and by `b70 open`.

### `POST /api/build` and `POST /api/preview`

Same handler: builds with `dry_run: true` and appends `harness_line`. The
bundled UI calls `/api/build` for the live plan and warning text; `/api/preview`
is kept as an alias.

```json
{"cmd", "tokens", "env", "warnings", "operator_hold", "cname", "docker_sock",
 "endpoint", "served_name", "model_name", "engine", "kind", "rid", "gpus",
 "ctx", "ctx_source", "quant", "variant", "found_name", "custom", "recipe_ver",
 "detected", "detected_path", "native", "effective_binary", "image_hint",
 "isolation", "artifact_mib", "harness_line"}
```

`isolation` is `{"where": "container"|"host", "summary", "detail"}`: one
plain sentence on where the engine runs and what it can touch. Containers
separate the user-space stack (Python, oneAPI, Level Zero); the kernel and GPU
driver are always the host's. The real-launch response
(`{"id", "status", "harness_line", "isolation"}`) carries it too.

or `{"error", "warnings"}` (unknown model+engine, unknown recipe kind, or a
rogue `models_dir`). `effective_binary` is the
native binary when one is used, else the recipe image. `image_hint` is how to
get a missing image that is built locally rather than pulled (Strata), else
`""`; a launch refuses with it instead of pulling. A build refusal carries
`error` plus `error_code` (`build_error`, `recipe_hold`, `gpu_missing`),
`error_title` and `error_next`. `ctx_source` is
`"config.json on disk"`, the recipe's `ctx_note`, or the built-in default label
for that recipe kind. A recipe with `operator_hold` set only warns here; a real
launch is refused.

### `POST /api/launch`

Builds and (unless `dry_run`) starts the engine. `id` = `<model_id>-<engine>-<port>`
(sanitized), i.e. `rid`.

- Build error → `400` with the build's `error` and its `error_code` /
  `error_title` / `error_next` — including a recipe on `operator_hold`
  (`recipe_hold`), which only warns in the dry-run/plan path.
- `dry_run` → `200 {"id", "harness_line", "cmd", "warnings", ...}` plus the
  build fields above; nothing is spawned, and an occupied port only adds a warning
  that names what holds it and the next free port.
- Preflight blockers for this launch kind → `409` with every blocker's code,
  title and fix; a not-detected artifact → `409` (`model_missing`, with the
  download command); a selected GPU that does not exist, is not a B70, cannot be
  opened by this user or is busy → `409` (`gpu_missing`, `gpu_not_b70`,
  `gpu_no_access`, `gpu_busy` — naming what holds the card and a free card).
- `runtime.launch()` refusals → `409`: `already_running`, `port_in_use` (by
  which process or launcher server, with `suggested_port`), `gpu_busy` (a
  selected GPU is held by another tracked server).
- Success → `{"id", "status": "starting", "harness_line"}`.

Every refusal has one shape:
`{"error", "error_code", "error_title", "error_next": [...], "failures": [...], "id"}`.
With a single cause its fields are at the top level; with several (for example no
B70 and no Docker access) `error_code` is `blocked` and `failures` lists each
`{error_code, error_title, error, error_next}`. `error` stays the joined sentences
for callers that read only it. The CLI and the app render these four fields
unchanged.

Real-launch side effects: an attached `docker run --rm` whose output streams into
the server log (or a native `llama_bin` process when the recipe/settings
`llama_bin` exists and `use_docker` is not set). The container receives only the
selected cards' render/card nodes and their `/dev/dri/by-path` links. The log file
`logs/<rid>-<epoch>.log` also receives the command line; harness config sync
(writes `~/.pi/agent/models.json`, `~/.omp/agent/models.yml`,
`~/.factory/settings.json` when those files exist), and `servers-state.json`
persistence. EXL3 recipes start their isolated containerd/dockerd first
(`exl3_stack.ensure_exl3_stack`, `sudo -n`, never deletes daemon state; a failure
is `sudo_required` or `exl3_stack`). When the recipe's image is not on the
computer, the launch first runs `docker pull` on the pinned reference — never a
different digest — streams Docker's output into the server log and its progress
onto the entry (`pull`), and refuses with `docker_*`, `disk_low`, `network`,
`image_not_found`, `image_auth` or `image_rate_limited` when that fails. When
the main Docker store already holds that exact digest the bytes are copied
instead (`docker save <ref> | docker -H unix://<socket> load`, `pull.mode`
`"copy"`), so an isolated daemon never re-downloads an image the computer has.
`POST /api/stop` cancels a running download or copy. An image that is built
locally (Strata,
`image_hint`) is not pulled: the launch stops as `image_missing` with the hint.
Engines always publish on `127.0.0.1` only.

### `POST /api/download`

`{"model_id", "engine", "confirm"?}`.

- Without `confirm`: the plan —
  `{"size_bytes", "partial_bytes", "remaining_bytes", "dest_dir", "free_bytes", "free_after_bytes", "need_bytes", "enough", "error", "error_code", "groups"}` with
  `groups: [{"repo", "dest_dir", "files", "size_bytes", "partial_bytes", "label", "revision", "pinned", "commit", "source_url", "license", "author", "last_modified", "verifiable_files", "gated", "repo_url"}]` (an
  `exl3`/`vllm-dflash` recipe can have a `main` and a `draft` group).
  The plan resolves the recipe's `revision` (or `main`) to one `commit`;
  `pinned` says whether the recipe named it. `source_url` is
  `https://huggingface.co/<repo>/tree/<commit>` — what the user is asked to
  confirm. `verifiable_files` counts files with a listed hash.
  `error_code` names a refusal: `space`, `gated`, `auth`, `hold`, `recipe`,
  `unapproved`, `listing`, `offline`, `timeout`, `network`, `tls`,
  `not_found`, `rate_limited`, `server`.
  `partial_bytes` counts complete files of the right size plus `.part` files
  already on disk; `enough` compares free space with `remaining_bytes` × 1.05, so
  a paused download can resume on a nearly full disk. Cancelling keeps the
  `.part` files and the next start resumes them. `gated` (`false|"auto"|"manual"`),
  `hf_token` (a Hugging Face token was found: `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`,
  `$HF_HOME/token`, then `~/.cache/huggingface/token`) and `repo_url` describe
  access. A gated repo without a token is refused at plan time with the steps to
  fix it. The token is sent only to `huggingface.co`, never across a redirect to
  another host, and never appears in a response or log.
- With `confirm: true` and a usable plan → `{"id", "error": null}` and a
  background worker; a rejected plan (space, unknown size, operator hold, repo
  not in `HF_APPROVED_REPOS`, pinned filename missing, unsafe paths) → `409`.
- Download start failure after confirm → `400 {"id", "error"}`.

`download.repo` must be in `HF_APPROVED_REPOS` (`b70launcher/downloads.py`);
`download.revision` is validated as `[A-Za-z0-9._-]+`. `kind=file` fetches
`name` + `extra_files` into `models_dir`; `kind=snapshot` fetches the repo into
`ovms_repo` (openvino) or `models_dir` (others), under the repo basename or
`download.dest`. The transfer fetches the plan's `commit`, never a newer
`main`. Files stream via `.part` (4 attempts for network-shaped failures —
timeouts, dropped connections, 429, 5xx — and none for 401/403, 404, a full
disk or a write permission error). Each file must match the hash Hugging Face
lists for it (SHA-256 for LFS files, git blob SHA-1 otherwise) before it is
renamed into place: a mismatched transfer deletes its `.part`; a mismatched
file already on disk is left untouched and named in the error. Free space must
cover the remaining bytes × 1.05, and an unknown remote size refuses the
download. Completion triggers a rescan. A directory only counts as a detected
model when its weights are complete: no `.part` left, at least one weight
file, and every shard its weight index names.

### `POST /api/download/cancel`

`{"id"}` → `{"ok": bool}`. Cooperative: the worker stops at the next chunk
boundary. `false` for an unknown or already finished id.

### `POST /api/stop`

`{"id"}` → `{"ok": bool}` (`false` for an unknown id). Containers:
`docker stop --time 5` then `docker rm` on the recipe's socket, each bounded by
60 s (`runtime.DOCKER_STOP_S`: a GPU container's teardown can outlast `--time`);
"No such container" is tolerated. Native processes: `SIGTERM` to the
process group (or the adopted PID), `SIGKILL` after ~5 s; then the group gets up
to 5 s (`runtime.STOP_GROUP_S`) to empty (a child such as `VLLM::EngineCore` can
outlive its leader) and whatever is left is `SIGKILL`ed. A leader this launcher
spawned that already died on its own still has its group stopped the same way,
as long as no new process holds its number (an engine adopted after a restart
whose pid is gone is marked stopped; a child it left shows as a foreign process). A command that fails
or times out is not the verdict: the container or process is looked at again
(up to 10 s for a container still exiting), and only one that really still runs
ends as `stop_failed`; one that is gone is `stopped`. The request therefore can
take longer than the 15 s default of an API client; `b70` waits up to 180 s.
Records usage, persists state; a container that still runs raises →
`400 {"error": "Stop failed: ..."}` and the entry stays `stop_failed`.

An entry in `stopping` or `stop_failed` still holds its port and cards, so
launches on them are refused with the entry named and its state spelled out
("is being stopped and has not exited yet", "could not be stopped and is still
running"; "still loading" is only for `starting`). Once its container or
process is gone, any `/api/state`, `/api/servers` or launch reconciles it to
`stopped` and it stops blocking. The check is one `docker inspect` per socket,
every socket asked at the same time with one 3 s bound (live engines included), shared
by the whole `/api/state` request; the GPU attribution asks the sockets the same way, so a
hung Docker costs `/api/state` at most three of those bounds (about 9 s, measured), however many sockets or entries there are; a Docker that does
not answer proves nothing, so the entry keeps blocking. After a launcher restart
such an entry is adopted as `stop_failed` with its `clear_cmd`. `/api/state` and `/api/servers` list such
entries (`status` `stopping` / `stop_failed`, `phase` the same words) with
`clear_cmd` (`b70 stop <id>`), and `preflight` counts them as owning their
card rather than showing a foreign workload.

### `POST /api/gpu/stop-client`

Stops one detected foreign GPU client — a workload `gpu_clients()` currently
sees on a card that does not belong to the launcher. Body: exactly one of
`{"pid": <int>}` or `{"container": "<name-or-id>"}`, plus optional
`{"gpu": <device index>}` to pin the target to one card. Same auth as every
POST (loopback, `X-Launcher-Token`, JSON object).

Success → `200`:

```json
{"ok": true, "kind": "process", "pid": 1234, "name": "vllm",
 "signal": "SIGTERM", "gpus": [1]}
{"ok": true, "kind": "container", "container": "abc", "cid": "abc…", "pids": […]}
```

Refusals return `{"ok": false, "refused": true, "error": "…"}` with a status:
`404` the PID/container is not currently detected on a GPU (never an arbitrary
kill), `403` a desktop/compositor client (`desktop` flag or the desktop
allow-list — stopping it would take the session down), `403` the PID is owned
by another uid (`os.stat("/proc/<pid>").st_uid` must equal the daemon's, with a
hint to stop its container instead when it runs in one), `409` the target is
a launcher-managed server or a descendant of one (`/api/stop` owns those), `400` malformed body.
Processes get `SIGTERM` only — never an immediate `SIGKILL`; containers get
`docker stop -t 10 <container>` on the Docker socket that manages them. The
endpoint re-probes `gpu_clients()` on every call, so a target that exited or
was reclassified between the UI's snapshot and the click is refused rather
than signaled.

### `POST /api/test_prompt`

`{"id"?, "port"?, "model"?, "prompt"?, "max_tokens"?}` → proxies one chat
completion to `127.0.0.1:<port>` with `temperature 0`, `enable_thinking: false`,
and `max_tokens` 512 by default (120 s timeout). The `id` is looked up in the
running table; otherwise the port is used (default 8000). A port outside
1-65535 → `400`. A bare port resolves to the tracked server that owns it now:
a live one (`running`, then `starting`, `stopping`, `stop_failed`) wins, and a
`stopped` or `exited` entry left on a port that was reused never answers for it
(an untracked port is probed as is). An id/port resolving to a server that is
not `running` returns `ok: false` without dialing the endpoint:
`"Server <id> is <status> (<phase>); the endpoint is not ready yet."` (the
phase is left out once it only repeats the status, as for `stopped`).

```json
{"ok", "answer", "reasoning", "finish_reason", "http_status", "elapsed_s",
 "tok_s", "error", "model"?, "tokens"?}
```

Reasoning text is separated from the answer: `reasoning_content`/`reasoning`
plus any `<think>...</think>` blocks are moved to `reasoning`, and `ok` is true
only when `answer` is non-empty. A reasoning-only reply fails with
`"Engine returned reasoning without an answer."`; an engine error is reported in
`error` with `ok: false` (HTTP 200, not a 5xx).

### `POST /api/harness`

`{"id"|"port", "harness"?, "harness_cmd"?}` → `{"line", "opened", "client"}`.
The id (or fallback port) must name a server whose status is `running`, otherwise
`400 {"error": "Choose a ready server to open a client."}`. `line` is the shell
line that was spawned with `OPENAI_BASE_URL` / `OPENAI_API_KEY` /
`OPENAI_MODEL_NAME`. Clients:

- `pi`, `omp`: `<client> --model b70/<served name>`, plus `--no-tools` when the
  engine has no tool parser (`harness.supports_tools`).
- `droid`: `droid --model custom:Desktop-B70-Loaded-Model-0`.
- `codex`: Codex CLI with `-c` overrides only (`b70launcher/codex_client.py`),
  nothing written to `~/.codex`: provider `b70`, `wire_api="responses"`,
  `env_key` + `requires_openai_auth=false`, the context window, web search off,
  no update check.
- `deepseek`: `npx -y @deepseek-ai/dsh@0.2.0-rc.2 web --patch <state>/dsh/gateway.yml --port 0`
  with `DSH_HOME=<state>/dsh/home`, so `~/.dsh` is untouched
  (`b70launcher/dsh_client.py`). dsh 0.2 has no terminal UI; it opens its web UI.
- `webui` (`xdg-open http://localhost:3000`), or `none` (line only, `opened: false`).

Before an agent opens, its config (`~/.pi/agent/models.json`,
`~/.omp/agent/models.yml`, `~/.factory/settings.json`) is pointed at this
server through the gateway; a file is created only inside an agent folder that
already exists. The agent runs in a terminal titled `<Agent> · <model>`, starts
in `settings.agent_dir` (default `~`), and the terminal waits for Enter after it
exits. An agent that is not installed → `400` naming the missing binary.
Headless (no `DISPLAY`/`WAYLAND_DISPLAY`) → `400 {"error", "line"}` with the
command to run by hand. A missing terminal (kitty, gnome-terminal,
xfce4-terminal, x-terminal-emulator, xterm) or a client that exits nonzero
within ~1.2 s → `400` with the exact reason while the server stays ready. A
successful open stamps `client_open` and `client` on the server entry.
`harness_cmd` overrides the command text.

### `POST /api/recipes/update`

`{"model_id"?, "engine"?}` → fetches the catalog referenced by the update
manifest's `recipes_url` (https, or `http://127.0.0.1` / `http://localhost` for
testing; 8 MiB cap).

- With both `model_id` and `engine`: only that model's named recipe is overlaid.
- Without them: the whole published document is applied.

The overlay is field-merged, not wholesale: model fields are limited to
`REMOTE_MODEL_FIELDS`, recipe fields to `REMOTE_RECIPE_FIELDS`
(`b70launcher/catalog.py`) — exec-shaping keys (`kind`, `image`, `llama_bin`,
`docker_sock`, `fixed_flags`, `serve_config`, `env`, and the Strata paths
`strata_bin`, `strata_python`, `strata_pack`, `strata_mtp`, `expert_profile`,
`mtp_draft_vocab`) and host paths (`model_path`, `gguf`, `source_model`) never
come from the wire. Models or engines this app
does not ship are refused, not added.

Response `{"ok": true, "applied": <count>, "catalog_ver": "..."}` or
`400 {"error"}` — including `"nothing newer to apply"` and
`"recipe needs a newer launcher app (update b70-launcher): <keys>"`. Side
effects: persists `recipes-remote.json` in the state dir, re-applies
`recipe_overrides` from `settings-override.json` (they always win), and triggers
a rescan. See `docs/recipe-format.md`.

### `POST /api/settings`

```json
{"scan_dirs"?: ["..."], "models_dir"?: "...", "open_with"?: "pi|omp|droid|codex|deepseek|webui|none",
 "sync_clients"?: true, "meter_clients"?: true,
 "pcie_links"?: {"<pci>": {"gen": 1-6, "width": 1|2|4|8|16} | null} | null}
```

Any other key, or an empty body, → `400`. `scan_dirs`: at most 8 absolute,
existing directories; `/` and the home directory are refused. `models_dir`: one
absolute, existing directory (same refusals). Persists into
`settings-override.json` (other keys preserved) and starts a rescan.
`pcie_links` sets a card's PCIe link by PCI address (`0000:0b:00.0`) when the
detected value is wrong. It is merged onto the stored map, so one card can be
posted at a time; a `null` entry removes that override and a `null` map clears
all of them. Invalid values → `400`. It invalidates the cached preflight and
does not rescan unless other keys are posted with it. No other
settings key is writable here; edit the file for `ovms_repo`, `llama_bin`,
`exl3_data_root`, `strata_root`, `strata_data`, `xestrata_root`, `agent_dir`, and
`recipe_overrides`.

### `POST /api/settings/open`

`{}` → `{ok, path, opened, error?}` — opens the launcher state directory
(the folder `settings-override.json` lives in) in the desktop file manager.
No client input; the path is fixed. `opened` is false on a headless session
(`path` still names the folder).

### `POST /api/shutdown`

`{"stop_engines"?: bool}` → `{"ok": true}`, then shuts down asynchronously
(`runtime.graceful_shutdown`): cancels all downloads, optionally stops every
tracked server, persists `servers-state.json`, and stops the HTTP server. The
same path runs on SIGINT/SIGTERM (without `stop_engines`). Closing the app
window runs it only when no engine is starting or running; otherwise the daemon
stays up for the agents using its gateway and exits once no engine is left and
no window has polled `/api/state` for a minute.
