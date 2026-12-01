# Tests for B70 Launcher

Stdlib-only `unittest` suite — no pytest, no third-party deps, matching the
project's own constraint.

## Run

```bash
cd b70-launcher
python3 -m unittest discover -s tests -v
```

Expected runtime: under 60 seconds (usually under 10).

The same result on every machine, GPU or not: the suite runs on the fake host
in `tests/fakehw/fake_host.py`, never on the cards of the box it runs on. To
re-run it as a machine with no GPU at all (what a CI runner looks like):

```bash
B70_TEST_HOST=empty python3 -m unittest discover -s tests -v
```

Two families of cases need files from outside this repo and skip without them:
`B70_CHANNEL_DIR` (downloaded release-channel files) and `B70_GET_SH` (the
published `get.sh` from the site repo). Neither defaults to a path on someone's
disk — that made the result depend on who ran the suite.

## Layout

| File               | Covers |
|--------------------|--------|
| `support_env.py`   | Shared fixture: fake HOME / XDG_STATE_HOME, the fake machine (see `fakehw/`), inert update URL, free-port and file helpers, `LauncherStateCase` (snapshots/restores every mutable launcher global). Imported before `launcher` by every test module — this is what keeps the suite off real state. |
| `fakehw/fake_host.py` | The deterministic host: two Arc Pro B70 cards (`0000:0b:00.0`/`renderD128`, `0000:0f:00.0`/`renderD129`, 32 GB visible VRAM, 300 W hwmon cap), no connected connector and no desktop client (so neither card drives a display), and a `/proc` with no GPU clients. `install()` points `hardware.SYSFS_ROOT`, `hardware.PROC_ROOT`, `hardware._render_accessible` and the default `gpu_clients()` at it. |
| `fakehw/sitecustomize.py` | Installs the same fake host in a child interpreter (`launcher.py`, `cli.py`, `codex`-adjacent runs) through `PYTHONPATH` — no product-code switch. |
| `test_fake_host.py` | Pins that contract: probe roots are the fake tree, `hardware_preflight()` reports exactly the two documented cards (PCI ids, render nodes, VRAM, cap, not a display card), the fake tree is never cached, `enrich_busy` finds no workload and picks GPU 0, `gpu_clients()` invents nobody; plus the no-GPU case (an empty sysfs root reports zero devices and names the missing pieces, an empty `/proc` has no clients, an absent PCIe link stays `unknown`). |
| `test_pure.py`     | Pure functions: `safe_artifact`, `_norm`/`_as_list`/`_first_nonempty`, `fmt_bytes`, `_ver_key`, `_stamp_ver`, `pretty`, `read_ctx_from_config`, `container_path`, `resolve_repo`, Prometheus parsing/classification, `scan_roots`, `_walk_root` classification (gguf/openvino/vllm/exl3, skip dirs, depth limit, deadline), `build_catalog`, `_dir_size_mib`, `_exl3_roots`, pid helpers. |
| `test_detect.py`   | `detect()` exact-vs-family matching, `prefer`/`match` filters, mmproj & draft-sidecar exclusion, snapshot kind filtering per engine, direct-path recipe fields with `~` expansion; `resolve_ctx` precedence + `ctx_max` clamp; `_resolve_draft` host-path/scan resolution; `prepare_custom` confinement, engine/kind agreement, format sniffing, ctx sniffing. |
| `test_display_card.py` | F4: a card that drives the desktop (a connected connector, or ≥ 512 MiB of desktop VRAM) is never the default launch card — one policy (`hardware.default_launch_gpus`) reached from the CLI default, the picker, `build()` when no `gpus` are sent and `preflight.default.gpus`, which the app preselects; a display card is used only when it is the only free one, and the plan then warns. An explicit `-g 0` keeps the choice but warns before the launch POST in `b70` and in the plan (desktop VRAM in use, "context may not fit", free card named); an explicit `ctx` is never lowered; dual-card recipes still get `[0,1]`. |
| `test_build.py`    | `build()` command generation: llama.cpp docker & native paths, `kv_map` for every KV option + `fixed_flags` suppression, recipe `env` (`GGML_SYCL_*` only, caller `extra_env` wins), tiered-memory flags, `draft_model` resolution into `-md`/`--spec-type` tokens, OVMS/vLLM/vLLM-TP2/vLLM-MTP/vLLM-AutoRound shapes, validation errors, `__custom__` flow; `record_usage` deltas, `usage_summary`, `persist_state` filtering; `harness_line` per harness. |
| `test_strata.py`   | Strata builder against a fake checkout/data folder (no GPU, nothing executed): container shape (selected cards only, `SYS_PTRACE`, `memlock`, loopback port, read-only mounts, shard 2 mounted by its real path), the server config written in the container (`--expert-parallel-device`, MTP flags, ctx/kv/slots clamps, `--cache off`, `--no-mtp`), env order (`STRATA_*` recipe env, caller `extra_env` wins), refusals with every missing piece named (unset/relative `strata_root`, engine, venv, pack, MTP, shards, one card, Windows) while a dry run still renders, recipe paths kept inside their folders, remote overlay cannot set `kind`/`image`/`env`/`fixed_flags`/Strata paths, `strata_root` override merge, tool support and the locally built image hint. |
| `test_reasoning_parser.py` | `reasoning_parser` on the engine command line: the five shipped vLLM container recipes set it (`qwen3` / `nemotron_v3`) and launch with `--reasoning-parser` exactly once; every container kind (`vllm-mtp`, `vllm-autoround`/generic, `vllm-tp2` default and entry, `vllm-dflash`) emits it when the recipe sets one and nothing when it does not; a parser in `fixed_flags` or the caller's extra flags is not duplicated; `vllm-native` keeps passing its parser through `fixed_flags`. The leaked-reasoning smoke test lives in `test_runtime.py`. |
| `test_recipes.py`  | Settings-override merge (whitelist + `recipe_overrides`), remote catalog overlay (`apply_recipe_doc`, `_load_remote_overlay`; `image`/`llama_bin`/`gguf`/`fixed_flags`/`env` never come from the wire), user-override precedence over remote recipes, `local_recipe_ver`, `recipe_notices` matrix, `fetch_remote_recipes` URL policy, `apply_recipe_update` with a mocked fetch. |
| `test_http.py`     | Real `launcher.py` subprocess on an ephemeral port: `/api/state` shape (9 models + version), the daemon enumerates the fake test host (not the box), token substitution in `index.html`, POST auth (missing/wrong token, bad Origin, bad Content-Type -> 403), bad Host -> 403, body limits -> 400, `/api/build` + `/api/launch` dry-run, `/api/recipes/update` error path, `/api/settings` + `/api/scan` detection flow, `/api/shutdown` terminates the process cleanly. |
| `test_session.py`  | Redesign regressions: readiness gating (`/api/test_prompt` never dials an unready tracked session — id or CLI port form; `/api/harness` refuses anything but a ready session, `opened` stays false with no client target), duplicate starts (live-rid refusal matrix, port reservation, mid-launch snapshot tick must not re-open the launch window, dead native pid still reaped), session identity + target app frozen at launch against recipe-file/override/settings drift, `detect_status` mismatch categories (incompatible vs not downloaded). |
| `test_launch_errors.py` | Every way a launch fails ends in one `LaunchFailure` (code, title, message, next steps) that `cli.py` and the app render unchanged. No GPU, Docker or network: `docker` is a Python script on PATH in a temp dir, engine logs are files, ports are loopback sockets the test binds, `/proc` is a fake tree, preflight results are injected. Case 1: Docker not installed / not running / socket refusing the user (messages for not-in-group, added-but-not-logged-in, unknown group), the Docker client's own error texts, preflight `blocker_info`. Case 2: a missing image is pulled with visible progress then run (`read1` streaming), a present image is not pulled, a locally built one is refused with its hint, permission / disk-full pulls, stop during the download cancels it, the progress parser. Case 3: the listening process is named (real socket and fake `/proc`), next free port, messages for a foreign process / launcher server / loading launch / unknown owner, `runtime.launch` refusals, dry-run warning. Case 4: busy (foreign, launcher-owned, none free), missing, not-B70, locked cards through `http_api._launch` and `runtime.launch`, blockers as `blocked` failures, model not downloaded. Case 5: `classify_exit` per cause (OOM kinds, kill, bad flag with the option named, missing model file vs other file, GPU not visible, port, permission, crash by signal/assertion/`what()`, Docker daemon errors, unknown → tail + "cannot tell why"), `log_tail` rules, snapshot classification for native and container exits, end-to-end OOM and bad-flag containers, missing binary, EXL3 stack failures. Case 6: timeout wording with/without a measured load and during a pull, slow-load thresholds, `_public` fields. CLI: refused launch output and `--json`, engine-stopped block with log tail, timeout block, `--attach`, stopped/lost entries, `_wait_ready`, load notes, status words, `doctor` with its own port's token file. |
| `test_stop_and_ports.py` | Stopping and what a half-stopped entry blocks, on a stateful fake `docker` on PATH (a container is a file; `stop` sleeps, fails or removes it; no real container or GPU): a stop that takes 16 s (past the old 15 s bound), exits non-zero or times out but ends with the container gone reports `stopped`; only a container that really still runs is `stop_failed`, with the reason; a `stopping`/`stop_failed` entry whose container or pid is gone no longer blocks the port or the GPU (reconciled by launch and by the snapshot), one whose process still runs does; the refusal says "being stopped" / "could not be stopped and is still running", never "still loading"; `b70 status` and `/api/servers` show such an entry with the port/GPU it blocks and `b70 stop <id>`; `b70 stop` waits long enough and asks the daemon after a client timeout; a stopped entry never answers for a reused port (`test_prompt` by port or id, `b70 test` sends its id), and a stopped entry never reads "ready"; a Docker that does not answer (down, hung) keeps entries blocking, never frees a port or card, and `/api/state` asks it once per socket, briefly; `b70 stop` with no name stops the single live engine next to a stuck leftover; `/api/harness` by port and `entry_for_port` prefer the live entry in every order; a stuck entry is adopted as `stop_failed` after a restart. |
| `test_native_children.py` | F14: a host-native engine's child processes are the engine. On a fake `/proc` with a real parent chain (launcher → `vllm` → `VLLM::EngineCore`, the child holds the card, `fakehw.add_process(ppid=…)` + `proc_tree()`): the card is busy by "Launcher server", `foreign` is empty and `b70 stop` offers only the engine; a stranger on the same card, a process that merely shares the launcher as parent, and a stopped entry's leftover stay foreign; a child that called `setsid()`, a grandchild and a `/proc` parent loop are handled; `stop_gpu_client` refuses the child as launcher-owned (409) and still stops a stranger; the client cache is dropped on engine start and stop, and a stop that lands during a scan voids that scan; `stop_server` gives the group its grace, SIGKILLs a child that ignores SIGTERM, still stops the group of a leader that died on its own, and never signals a pid number a new process holds. |
| `test_downloads.py` | Download progress against a local throttled `http.server` with Range support standing in for huggingface.co (`downloads.HF` and `hf_files` are patched; a second server on 127.0.0.2 plays the CDN; no network, HF token env cleared): entry fields (`model_id`, `file`, `files_done`/`files_total`, `started`/`finished`, `resumed_bytes`), sliding-window `speed` that survives file boundaries (plus a fake-clock window/stall test), falling `eta`; `.part` + complete-file resume counted in plan `partial_bytes`/`remaining_bytes` and `resumed_bytes`; `enough` judged on remaining bytes; oversized `.part` refused; cancel keeps the `.part` and the next start resumes it with a Range request; gated plan without a token refused (`gated`/`hf_token`/`repo_url`); 401/403 stop after one attempt with `error_code` `gated`/`auth` and keep the `.part`; the token reaches only the HF origin (kept on same-origin redirects, dropped on CDN redirects); token lookup order (env over `$HF_HOME/token` over the XDG/home cache file). |

| `test_images.py` | Engine images end to end, on a fake `docker` (per-socket image stores, ids that differ between them, `RootFS.Layers` that do not) and a fake registry that enforces the distribution reference grammar: a `llama_bin` that is missing or not executable warns with its path and the container that runs instead (a usable one still runs natively) and `b70 launch` says it before starting; the registry manifest behind an anonymous bearer token gives the linux/amd64 compressed size, asked by digest alone (a manifest reference is a tag or a digest, never `tag@sha256:`), cached per image, with a hung probe remembered instead of waited on again, and an unaskable registry saying "unknown size"; `image_not_pulled` carries the download size, the four-times estimate unpacked and the free space of the store that would receive it; a pull whose estimate would leave the disk under 10 GiB / 10% is refused as `disk_low` with the shortfall, and `pull_anyway` overrides it; an isolated daemon whose target store lacks a digest the main Docker store holds says so and copies it (`docker save`/`docker load`, `pull.mode` `copy`, never `pull`), proves the copy by layers and config, tags it `b70-local/…`, runs that tag (the digest does not survive the round trip, so running the pinned reference would download the image again), removes a copy whose content differs and stops (`image_copy_failed`), and stops the same way when the main store will not export it (`--pull` offered, never taken); a full disk during the copy is `disk_full` from load's own words, not a broken pipe; a cancelled copy says `copy stopped`; a copy's disk cost is its unpacked size, not the size the source store advertises: the store type comes from `docker info` `DriverStatus` and the unpacked size from a fake Engine API on an AF_UNIX socket (`GET /images/<ref>/json?manifests=1`, `Manifests[].ImageData.Size.Unpacked` — the live EXL3 numbers, 7 782 324 675 compressed but 23 985 549 312 unpacked, so a copy into a 34.5 GiB store is refused under the 10% floor instead of being called fine; the fake `docker` prints exactly what the real CLI does, no `Manifests` field), a classic-store source keeps its exact `Size`, and a missing socket, a snapshots-pruned image or a remote `DOCKER_HOST`/context says "estimate" instead of passing the compressed content off as the disk cost, while the copy's percentage still counts the `docker save` stream; the Engine API socket is resolved as the CLI resolves it (`DOCKER_HOST` wins, else `docker context inspect` — a rootless/Desktop context is that daemon, a remote context or `tcp://` host is never read from the local socket, and one socket's answer is not mixed with another's), a socket that drips a byte at a time cannot hold the call past its budget, and a copy that does not fit leads with freeing space (the `--pull` it would otherwise offer is what `disk_low` refuses) in the message, in the CLI question and in the app's confirm; the API's image pre-check runs for the isolated daemon when its socket answers and the CLI asks from the entry when it does not; `load_s` is measured from `engine_started_at`, so a download is neither load time nor a slow load. |

## Isolation guarantees

- `support_env` sets `HOME` and `XDG_STATE_HOME` to a temp dir **before**
  `import launcher`, so `DATA`/`LOGDIR`/override/usage/state files all live
  under `/tmp/b70-launcher-tests-*` (removed at exit). The real
  `~/.local/state/b70-launcher` is never touched.
- Every test sees the fake machine from `fakehw/fake_host.py`: two B70 cards,
  no display card, no GPU clients. `hardware` exposes three plain seams for
  this (`SYSFS_ROOT`, `PROC_ROOT`, `_render_accessible`) and caches only for the
  real `/sys`, so the real detection code still runs — against the fake tree.
  A test that wants a different machine (a display card, a four-card host, a
  non-B70 die, clients in a fake `/proc`) passes its own `sysfs_root=`,
  `clients=` or `proc_root=` and is unaffected.
- Child processes (`launcher.py` from `test_http`/`test_cli`) get the same fake
  host through `PYTHONPATH=tests/fakehw`, whose `sitecustomize.py` installs it
  before the entry point runs — otherwise the daemon would enumerate the real
  cards while the parent asserts on the fake ones.
- `gpu_clients()` is stubbed to nobody for the default view: the real scan
  shells out (`sudo -n python3` first) and the suite must not fork it. The scan
  itself is covered by `test_hardware_detect.py` on a fake `/proc` tree.
- GPU-side blockers (`Docker CLI missing`, socket access) are still the real
  toolchain probe: that is the environment the suite deliberately controls via
  `PATH`, not hardware.
- `B70_TEST_HOST=empty` switches the same seams to a path with no devices, so
  the suite can be proven on the "no GPU" view too; both runs must pass.
- The integration case against the real `codex` CLI runs it in an isolated
  `HOME`/`CODEX_HOME` with a minimal environment, and skips (with the reason)
  when that binary cannot work there — a host wrapper (mise/npx) must never
  read or write the user's real config.
- `B70_UPDATE_URL` is a `file://` path that fails instantly — the update
  thread opens no socket.
- The HTTP test's subprocess gets `PATH` pointed at an empty directory, so
  `docker`, `sudo`, `pkill`, `fuser`, `lspci`, terminals and browsers cannot
  be invoked from inside it.
- Ports are allocated ephemerally (never 8765, never <1024). `/api/launch`
  is only ever exercised with `dry_run: true`; a non-dry launch is asserted
  to fail preflight (docker unreachable) rather than touching the GPU.
- Cases that need a file from another repo skip unless it is named explicitly:
  `B70_CHANNEL_DIR` (release-channel files) and `B70_GET_SH` (the published
  `get.sh`). Nothing defaults to a path under a developer's home.
- `images.PROBE_WAIT_S` is `0` for the whole suite (`support_env` sets it), so
  an engine-image size is answered from the cache and nothing reaches a
  registry. `test_images.py` raises it for its own scope, where a
  `ThreadingHTTPServer` on 127.0.0.1 plays the registry (anonymous bearer
  token, OCI index, linux/amd64 manifest) and `shutil.disk_usage` is mocked.
- `test_launch_errors.py` runs real launches only against its fake `docker`
  (a script that answers `image`, `info`, `pull`, `stop`, `rm`, `run` from
  environment variables and records every call); no real Docker command,
  engine image or GPU is ever reached, and nothing reads the real `/sys`.
- `test_images.py` uses the same trick with a fake `docker` that also answers
  `save` and `load`, per socket (main daemon vs isolated), and a fake registry
  on 127.0.0.1 for manifests and anonymous tokens.
