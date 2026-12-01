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
| `test_build.py`    | `build()` command generation: llama.cpp docker & native paths, `kv_map` for every KV option + `fixed_flags` suppression, recipe `env` (`GGML_SYCL_*` only, caller `extra_env` wins), tiered-memory flags, `draft_model` resolution into `-md`/`--spec-type` tokens, OVMS/vLLM/vLLM-TP2/vLLM-MTP/vLLM-AutoRound shapes, validation errors, `__custom__` flow; `record_usage` deltas, `usage_summary`, `persist_state` filtering; `harness_line` per harness. |
| `test_strata.py`   | Strata builder against a fake checkout/data folder (no GPU, nothing executed): container shape (selected cards only, `SYS_PTRACE`, `memlock`, loopback port, read-only mounts, shard 2 mounted by its real path), the server config written in the container (`--expert-parallel-device`, MTP flags, ctx/kv/slots clamps, `--cache off`, `--no-mtp`), env order (`STRATA_*` recipe env, caller `extra_env` wins), refusals with every missing piece named (unset/relative `strata_root`, engine, venv, pack, MTP, shards, one card, Windows) while a dry run still renders, recipe paths kept inside their folders, remote overlay cannot set `kind`/`image`/`env`/`fixed_flags`/Strata paths, `strata_root` override merge, tool support and the locally built image hint. |
| `test_recipes.py`  | Settings-override merge (whitelist + `recipe_overrides`), remote catalog overlay (`apply_recipe_doc`, `_load_remote_overlay`; `image`/`llama_bin`/`gguf`/`fixed_flags`/`env` never come from the wire), user-override precedence over remote recipes, `local_recipe_ver`, `recipe_notices` matrix, `fetch_remote_recipes` URL policy, `apply_recipe_update` with a mocked fetch. |
| `test_http.py`     | Real `launcher.py` subprocess on an ephemeral port: `/api/state` shape (9 models + version), the daemon enumerates the fake test host (not the box), token substitution in `index.html`, POST auth (missing/wrong token, bad Origin, bad Content-Type -> 403), bad Host -> 403, body limits -> 400, `/api/build` + `/api/launch` dry-run, `/api/recipes/update` error path, `/api/settings` + `/api/scan` detection flow, `/api/shutdown` terminates the process cleanly. |
| `test_session.py`  | Redesign regressions: readiness gating (`/api/test_prompt` never dials an unready tracked session — id or CLI port form; `/api/harness` refuses anything but a ready session, `opened` stays false with no client target), duplicate starts (live-rid refusal matrix, port reservation, mid-launch snapshot tick must not re-open the launch window, dead native pid still reaped), session identity + target app frozen at launch against recipe-file/override/settings drift, `detect_status` mismatch categories (incompatible vs not downloaded). |
| `test_downloads.py` | Download progress against a local throttled `http.server` with Range support standing in for huggingface.co (`downloads.HF` and `hf_files` are patched; a second server on 127.0.0.2 plays the CDN; no network, HF token env cleared): entry fields (`model_id`, `file`, `files_done`/`files_total`, `started`/`finished`, `resumed_bytes`), sliding-window `speed` that survives file boundaries (plus a fake-clock window/stall test), falling `eta`; `.part` + complete-file resume counted in plan `partial_bytes`/`remaining_bytes` and `resumed_bytes`; `enough` judged on remaining bytes; oversized `.part` refused; cancel keeps the `.part` and the next start resumes it with a Range request; gated plan without a token refused (`gated`/`hf_token`/`repo_url`); 401/403 stop after one attempt with `error_code` `gated`/`auth` and keep the `.part`; the token reaches only the HF origin (kept on same-origin redirects, dropped on CDN redirects); token lookup order (env over `$HF_HOME/token` over the XDG/home cache file). |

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
