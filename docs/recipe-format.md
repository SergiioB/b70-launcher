# recipes.json format

Reference for editing `recipes.json` and publishing recipe updates. Every field
listed here is observed in the shipped catalog or read by the `b70launcher/`
package — unknown keys are ignored by the backend (the UI may still read some;
see "Inert fields" below).

## Add a recipe

1. **Copy an existing entry** in `recipes.json` matching the target model architecture and engine (`vllm`, `llamacpp`, `openvino`, `exl3`, or `strata`).
2. **Fill fields** according to the schema below (weights, prompt template, context window, arguments, and recommended hardware).
3. **Run recipe tests** to verify catalog integrity:
   ```bash
   python3 -m unittest tests.test_recipes
   ```
4. **Open a PR** with your changes to `recipes.json`.

Alternatively, request a new recipe via the [Recipe Request issue form](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/issues/new?template=recipe-request.yml).

## Top level

```json
{
  "catalog_ver": "YYYY-MM-DD",
  "engines": [ ... ],
  "models":  [ ... ]
}
```

`catalog_ver` is the fallback `recipe_ver` for any recipe that omits its own
and the baseline the update channel compares against. Keep it a date — version
comparison splits on non-digits (`"2026-10-05"` → `[2026,10,5]`), so any
`YYYY-MM-DD` or plain integer works.

## `engines[]` — engine metadata shown in the UI

```json
{"id": "openvino", "label": "OpenVINO (OVMS)", "tag": "OVMS",
 "tagline": "Easiest · Intel's official server", "note": "..."}
```

`id` must match the recipe keys used under each model. Engine keys in use:
`openvino`, `vllm`, `llamacpp`, `exl3`, `strata`. `label` is the engine button text; `tag`,
`tagline`, and `note` are shipped with the catalog but are not rendered by the
current UI.

## `models[]`

```json
{
  "id": "qwen38-27b",
  "name": "Qwen3.8-27B",
  "arch": "Dense 27B",
  "blurb": "one-line pitch",
  "badge": "MAXIMUM INTELLIGENCE · 2× B70 TIERED",
  "tags": [{"t": "Top tier 180B", "c": "violet"}],
  "brand": "qwen",
  "subtitle": "Dense 27B • Balanced performance",
  "chips": ["LLM", "Instruct", "~16 GB"],
  "recommended_engine": "exl3",
  "recommendation": "one-paragraph reason",
  "family": "Qwen3.8-27B",
  "recipes": {"<engine_id>": { ... }}
}
```

- `id`: stable slug — joins the update manifest, downloads, state, and user
  overrides. Never rename casually.
- `recommended_engine`: must be a key of `recipes`; the engine the UI preselects
  when that model is chosen.
- `badge`: truthy sorts the model above unbaged models in the library list
  (after on-disk models).
- `chips`: joined into the library search text.
- `recommendation`: shown in Recipe notes when the recipe has no `recipe_note`.
- `brand`: shipped and allow-listed for recipe updates but not read by the
  current UI (the app header uses `web/assets/b70-launcher.svg`; the other
  engine/model logo files in that directory are unused).
- `subtitle` and `tags`: shipped in the catalog and allow-listed for recipe
  updates, but not rendered by the current UI.
- `family`: the model family the library groups by (and xecores.com shows
  as one card with a variant list). Rows under a family drop the family prefix
  from the name. Without it the UI guesses a family from the name. A string;
  allow-listed for recipe updates. Display only: no `recipe_ver` bump needed.

## Recipe fields — all engines

| field | meaning |
|---|---|
| `kind` | selects the command builder: `ovms`, `vllm`, `vllm-mtp`, `vllm-tp2`, `vllm-arext`, `vllm-autoround`, `vllm-dflash`, `vllm-native`, `gguf`, `gguf-tiered`, `exl3`, `strata`, `xestrata` |
| `image` | container image (ignored when a `llama_bin` native path exists) |
| `ctx` | default context; clamped by `ctx_max` |
| `ctx_max` | hard ceiling; user ctx above it is clamped with a warning |
| `ctx_safe` | context the UI preselects ("Safe" preset); falls back to `ctx` when absent. Also the step-down target when a launch selects a GPU that drives the desktop: a non-explicit `ctx` above `ctx_safe` is reduced to it with a warning, and `--gpu-memory-utilization` is capped to leave the detected desktop VRAM plus ~1 GiB headroom (an explicit `ctx` override is kept and only warned about). When that cap lands below the recipe's own `gmu` budget, the plan warns that the context may not fit and names a free card that does not drive the display |
| `ctx_note` | context hint line under the context field; used as the `ctx_source` label when no on-disk `config.json` value wins |
| `vision_supported` | whether the recipe may serve image inputs (currently `vllm-native`, `xestrata`). `vllm-native`: caller `vision: true` drops `--language-model-only`, adds `--limit-mm-per-prompt {"image":4}`, and defaults `ctx` to the recipe's vision envelope |
| `vision` | recipe default for the vision toggle; `false` keeps text-only launches for maximum context |
| `kv_options` | list of KV choices the UI offers for this recipe. The UI falls back to `q8_0/q4_1`, `q8_0`, `q5_0/q4_1`, `f16` for `gguf`, `auto` for `ovms`, and `fp8` otherwise; the llama.cpp/vLLM/EXL3/Strata builders validate a caller-supplied `kv` against the recipe list (or `q8_0/q4_1`, `fp8`, `fp8_e4m3`, `fp8_e5m2`, `fp16`, `bf16`, `auto`, `fp8`, `int8`) and warn + fall back to the recipe `kv` or the first option when it is not listed. `ovms` does not read `kv` at all |
| `prefill_options` | EXL3 only: prefill modes the UI offers (`int8`, `fp16`). `int8` is the engine default and adds nothing to the command; `fp16` adds `--set env.EXL3_INT8_PREFILL=0`. An unlisted value warns and falls back to `int8`; other engines warn that the option is ignored |
| `prefix_caching` | every engine: prefix caching is on unless this is `false`. `false` makes off the recipe default (vLLM `--no-enable-prefix-caching`, EXL3 `--set vllm.enable_prefix_caching=false`, OVMS `--enable_prefix_caching false`, llama.cpp `--no-cache-prompt`, Strata `--prompt-cache 0 --conversation-cache-mib 0`); a caller `cache: "on"` (`--cache on`) still forces it on, with a warning. Set it only with a `prefix_caching_note` |
| `prefix_caching_note` | why `prefix_caching` is `false` (for example a reproduced cache corruption); shown in the launch warnings, the Prefix cache hint and Recipe details |
| `operator_hold` | non-empty text blocks the recipe: launches are refused and downloads are not authorized; only a dry run still renders, with a warning |
| `power` | advisory watts hint: when it exceeds the selected card's current hwmon cap the plan warns; never applied, and no power-cap command is generated |
| `perf` | throughput note shown in Recipe notes |
| `fixed_flags` | argv appended verbatim (for `gguf`: placed before the KV flags, so including `--cache-type-k` suppresses the recipe's `--cache-type-k/-v` pair) |
| `search_name` | artifact match fallback (see Detection) |
| `model_path` / `source_model` / `gguf` | direct artifact path (supports `~`); checked on disk before scan results. `source_model` also sets the OVMS `--source_model` arg |
| `download` | see below |
| `draft` | speculative-draft sidecar: `{"path": "<abs dir>"}` or `{"search": "<name fragment>"}` plus an optional `download` block fetched as a second download group |
| `recipe_ver` | per-recipe version for the update channel (`YYYY-MM-DD` or int) |
| `why` | one plain sentence (max 80 characters, no engine jargon) on who should pick this variant; shown after the model line in the app, in `b70 show`, and on xecores.com. Display only: no `recipe_ver` bump needed |
| `recipe_note` | copied into the published manifest as the update notice text |
| `recipe_recommended` | truthy marks the manifest entry "recommended" |

### `download`

```json
{"kind": "file|snapshot", "repo": "org/repo", "revision": "abc123",
 "name": "file.gguf", "extra_files": ["mmproj-*.gguf"],
 "search": "...", "match": "qwen3.8-27b" | ["alt1", "alt2"],
 "prefer": ["w4a16", "gptq"], "exclude": ["sc_5.00bpw"], "dest": "dir-name",
 "quant": "GPTQ-INT4 sym G128", "quant_method": "gptq",
 "verify": ["config.json"], "note": "..."}
```

- `kind=file`: a single file (`name`) + optional `extra_files` sidecars, fetched
  into `models_dir`; matched against GGUF basenames from the scan.
- `kind=snapshot`: a whole repo tree into `ovms_repo` (openvino) or
  `models_dir` (everything else); matched against detected model directories.
  The directory is the repo basename unless `dest` names another single
  directory; use `dest` when two recipes pin different branches of one repo.
  Detected directories come from `scan_dirs`, the download destinations, and
  the Hugging Face hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, else
  `${XDG_CACHE_HOME:-~/.cache}/huggingface/hub`): each
  `models--<org>--<repo>/snapshots/<rev>` counts as a model dir named `<repo>`
  (`refs/main` preferred), and its file links must resolve inside the repo.
  For container engines the whole repo dir is mounted so `../../blobs` links
  stay alive; native engines use the snapshot path directly.
- `quant_method`: pin the quantization format a snapshot may satisfy. A
  same-family directory whose `quantization_config.json` (or root
  `quant_method`) records a different format is rejected, so a GPTQ repo cannot
  satisfy an AutoRound or EXL3 recipe. An artifact that records no format falls
  through to the `prefer`/`exclude` filters. This affects detection only — the
  download plan checks repository, paths, sizes, and free space.
- `repo`: automatic download is only offered when it is in the
  `HF_APPROVED_REPOS` allow-list in `b70launcher/downloads.py`; otherwise the
  download plan is rejected with "Automatic download unavailable …" and the
  user obtains the artifact manually. `search` is a detection hint, not a link.
- `match` / `search` / `name` accept a string or a list of alternates;
  `prefer` narrows same-family hits to the right quant/format; `exclude`
  drops same-family hits whose normalized name contains any listed string
  (e.g. a sibling branch that another recipe owns).
- `quant`, `note`: display only. `verify` is inert metadata — nothing reads it.
- Download guidance shown before a fetch comes from the recipe name/search and
  the daemon's plan text; the current code and UI have no recipe-documentation
  link handling.
- A plan whose remote file sizes cannot be listed is rejected before the
  download starts (`remote file sizes unknown`), and free space must cover
  `size × 1.05`.

### Detection order

1. Direct recipe path (`gguf`, `model_path`, `source_model`) that exists on
   disk wins immediately.
2. Exact `download.name` basename in the scan pool.
3. Same-family match: normalized `match` → `search` → `name` → `search_name` →
   repo basename, filtered by `prefer`, by `download.quant_method`, and (for
   snapshots) by detected kind. `mmproj*` and `*dflash*`/`*draft*` basenames
   never satisfy a recipe unless the recipe itself asks for them.
4. `draft_model` (llama.cpp MTP) is a host path with `~`, or a bare
   `*.gguf` basename resolved through the last scan. `draft.search` /
   `draft.path` (vLLM DFlash) resolve a draft model *directory*: the directory
   must contain `config.json` plus weights, and is looked up under the scan
   roots to depth 4.

The default context is the recipe's tested `ctx`, lowered to the detected
`config.json` limit (`max_position_embeddings` etc., incl. `text_config`) when
that is smaller, then capped at `ctx_max`. `kind: ovms` ignores the IR config
because OVMS manages KV internally. Without a recipe `ctx` the detected value
is used. A recipe that lists two `gpus` refuses a single-card selection.

## Per-kind fields

### `kind: ovms` (engine `openvino`)

`source_model` (repo id or on-disk dir), `tool_parser`, `reasoning_parser`,
`cim_long_ctx` (adds `--cache_interval_multiplier N` when ctx > 20480).
Mounts the artifact dir at `/models` (file) or `/models/model` (dir); OVMS
manages KV internally — `ctx` is advisory.

### `kind: vllm` family (engine `vllm`)

Common: `model_path`, `dtype`, `kv` (`"fp8"` adds `--kv-cache-dtype fp8`),
`kv_options`, `spec_tokens` (enables MTP `--speculative-config`; the caller
sends `mtp:false` to disable), `speculative` (string draft model id, or a dict
for `vllm-dflash`), `gpus`/`tp` (dual-card intent — see Caveats).

`reasoning_parser` (every vLLM kind below, `vllm-native` included): adds
`--reasoning-parser <name>` so the engine moves the
model's thinking out of `message.content` into `message.reasoning`. Without it
vLLM returns the thinking inside the answer (`... </think> answer`) and every
agent reads it as the reply. The name must be registered in the pinned image
(`qwen3` for Qwen3.x, `nemotron_v3` for Nemotron 3.x in
`vllm/vllm-openai-xpu:v0.31.0`). A `--reasoning-parser` already in
`fixed_flags` or the caller's extra flags wins and nothing is added twice. Set
it only when the image is known to register the name: an unknown name stops
`vllm serve` at startup (qwen36-27b-ar on `intel/llm-scaler-vllm` carries none
until that image is checked). The smoke test (`b70 test`, `/api/test_prompt`,
the launch's answer check) still passes when the engine answers, but adds
`warning`: "The engine returns its reasoning inside the answer…" when thinking
markup (`<think`, `</think`, `<thinking>`) shows up in the raw answer, and the
CLI and the app show it. Changing it changes launch flags, so bump `recipe_ver`.

- `vllm` (generic): plain `docker run` + `vllm serve` flags; mounts the HF
  cache, `ONEAPI_DEVICE_SELECTOR=level_zero:<sel>`; `--tensor-parallel-size`
  added when `gpus` has two entries.
- `vllm-mtp`: mounts `patches/patch_mtp_nightly.py` + `patch_mtp_boundary.py`,
  runs them before `vllm serve` (GPTQ, fp8 KV). Requires the artifact on disk.
- `vllm-arext`: AutoRound W4A16 path; also mounts
  `patch_champion_stack_overlay.py`; requires the artifact on disk.
- `vllm-tp2`: dual-card tensor parallel; `--cap-add SYS_PTRACE`, `--ipc=host`,
  `--shm-size` only when the recipe sets `shm_size`; `tp` defaults 2.
  Default path: mounts `patch_vllm_worker_affinity.py`, runs it, sets the
  oneCCL threshold env, then `vllm serve`. With `entry` (a script under
  `patches/`): mounts `patches/` read-only at `/patches` and runs
  `bash /patches/<entry> serve /model ...`; the wrapper applies its own
  patches and checks. `patches[]` lists the files it needs (build fails if
  any is missing), and only `env` plus the device env are passed. Other keys:
  `env` (`CCL_*`, `FI_*`, `VLLM_*`, `B70_*`, `HF_HUB_*` only), `network: "host"`
  (`--network host` instead of the port publish; adds `--host 127.0.0.1`),
  `quantization` (default `fp8`; `null` omits the flag so vLLM reads
  config.json), `gmu` (default `0.90`), `batched_tokens` (default 4096),
  `max_num_seqs` (used when the caller sets no `slots`), `async_scheduling`
  and `language_model_only` (both default true).
- `vllm-dflash`: `patches[]` (each name must exist under `patches/`, else the
  build fails), `quantization` (default `gptq`), `shm_size`, `draft`
  (directory mount; without a detected draft it serves without speculation and
  warns), `speculative` dict (`method`, `model`, `num_speculative_tokens`,
  default 7).
- `vllm-autoround`: generic path + `--enforce-eager` via `fixed_flags` and the
  FP16 crash-guard warning.
- `vllm-native`: runs a local host-venv `vllm serve` (Linux-only) for out-of-tree
  XPU plugins such as `vllm-inkling2-xpu`. Settings (`settings-override.json` or
  per-recipe override): `vllm_venv` — absolute path to the venv containing
  `bin/vllm`. Automatically sets `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`,
  `ZE_AFFINITY_MASK`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, and a short
  `/tmp/b70-vllm-ipc-*` `VLLM_RPC_BASE_PATH`. When `swa_mbt_profiles: true` is
  set, `--max-num-batched-tokens` and `--gpu-memory-utilization` auto-adapt to
  the requested context and speculation state (e.g. `mbt=2048` up to `106K`
  DSpark / `200K` no-spec BF16 KV, `mbt=1024` for `163K` DSpark / `256K`
  no-spec; `kv: "fp8"` roughly doubles each envelope — ~`180-200K` DSpark /
  ~`384K` no-spec at `mbt=2048`, `256K+` DSpark / ~`512K` no-spec at
  `mbt=1024`). `vision_supported: true` + `vision: false` default keeps the
  `--language-model-only` pin for maximum context; a caller `vision: true`
  drops that flag, adds `--limit-mm-per-prompt {"image":4}`, and defaults the
  context to the vision envelope (`81,920` BF16 KV / `163,840` fp8 KV) unless
  `ctx` is set explicitly.
  Allowed `env` prefixes: `INK2_`, `VLLM_`, `TRITON_`, `ZE_`, `ONEAPI_`, `SYCL_`.
  Patched `vllm-inkling2-xpu` venvs get their opt-in accelerators armed
  automatically: `INK2_HYBRID_PREFIX_SDPA=1` when installed plugin sources read
  that flag, and `INK2_ESIMD_DECODE_ATTN=1` + `INK2_ESIMD_SWA_SPLITS=16` +
  `INK2_ESIMD_FULL_SPLITS=128` when an `_inkling_esimd_attn_xe2*.so` extension
  exists in the package. Missing pieces stay off (stock Triton) with a warning;
  recipe `env` and caller `extra_env` always win — `=0` disables, `=1`
  force-arms a non-standard install.
  When prefix caching is enabled on an Inkling 2 recipe (`cache: "on"`), a
  patched venv also auto-arms `INK2_RING_PREFIX_CACHE=1` — the exact-tail
  single-slot ring prefix cache verified in cookbook v1.22.0 — only when one
  site-packages dir carries both `vllm_inkling2_xpu/ring_prefix_worker.py`
  and the `INK2_RING_PREFIX_CACHE` hook in
  `vllm/v1/core/kv_cache_manager.py`, and the launch is single-slot. An
  unpatched venv or `slots > 1` leaves the flag off and warns that the stock
  prefix-cache path is unverified on this stack (vllm#53912); an explicit
  `INK2_RING_PREFIX_CACHE=0` opts out cleanly, `=1` force-arms. Editable
  installs cannot be probed and are never auto-armed.

Every `vllm*` kind passes `--enable-prefix-caching` by default and
`--no-enable-prefix-caching` when the recipe sets `prefix_caching: false` or the
caller passes `cache: "off"`.

### `kind: gguf` / `gguf-tiered` (engine `llamacpp`)

`gguf` (default path), `llama_bin` (recipe- or settings-level native binary;
`~` expanded — when it exists and `use_docker` is false, no container is used),
`kv` (`q8_0`, `q5_0/q4_1`, `q8_0/q4_1`, `f16`; a UI override maps to
`--cache-type-k/-v`), `kv_options`, `tensor_split`, `split_mode`,
`offload_tensors` (`-ot`), `inner_port` (container-side port, Docker only,
default 8080: the port the llama.cpp server image's own health check asks;
`127.0.0.1:<port>` is published to it), `draft_model` (host path or bare basename resolved
through the last scan), `draft_device` (default `SYCL1`), `spec_tokens`,
`spec_p_min`, `env` (engine settings as `{"NAME": "value"}`; only
`GGML_SYCL_*` names are accepted, any other name fails the build; passed as
`docker -e` before the caller's env or set in the native env, and a caller
`extra_env` entry with the same name wins).

The GGUF's folder is mounted at `/models`, so a sidecar downloaded next to it
(`download.extra_files`) is referenced in `fixed_flags` as `/models/<name>`,
for example `--mmproj /models/mmproj-<model>.gguf`.

Native runs get `ONEAPI_DEVICE_SELECTOR`/`ZE_AFFINITY_MASK`/`SYCL_*` env, all
`/opt/intel/oneapi/*/latest/lib` dirs prepended to `LD_LIBRARY_PATH`, and bind
`127.0.0.1`. `gguf-tiered` additionally sets `LLAMA_ATTN_ROT_DISABLE=1` and
disables immediate command lists. Every llama.cpp launch gets `-ngl 99`,
`--flash-attn on`, `--metrics`.

### `kind: exl3` (engine `exl3`)

`model_path` (required on disk), `serve_config` (passed as first arg to the
image entrypoint), `docker_sock` (isolated daemon socket — `exl3_stack` starts
it via `sudo -n` containerd/dockerd when down and never deletes its state),
`inner_port` (container-side port, default 8100; a value that is not a TCP
port refuses the build). Linux only; fp8 KV;
`gpu_memory_utilization` 0.90 (<128K ctx) or 0.94 (≥128K). `prefill_options` / caller `prefill`
(`int8` default, `fp16` max quality). Every `extra_env` entry is passed both as `-e` and as
`--set env.NAME="value"`, because the serve config's `env:` block overrides `docker -e`.

### `kind: xestrata` (engine `xestrata`)

Runs a local XeStrata server from the user's own XeStrata checkout — the
launcher neither builds nor ships XeStrata. Settings
(`settings-override.json` only, like `llama_bin`): `xestrata_root` — the
checkout, an absolute path. All engine files resolve inside it:

| field | meaning | default |
|---|---|---|
| `py_exe` | server's venv Python, relative to the checkout | `.venv/bin/python` |
| `server_script` | server entry point, relative to the checkout | `serve/server.py` |
| `vision_exe` | CPU vision encoder, relative to the checkout | empty (config's own value) |
| `config_file` | user-level XeStrata config (`~` expands) | none — the recipe must name it |
| `mmproj` | vision projector: a bare basename resolved through the last model scan, or an explicit `~`/absolute path | empty |
| `model_path` | ships **empty**; a host that keeps the GGUF outside the scan roots pins it with `recipe_overrides` in `settings-override.json` (detection then goes through `download.name`/scan matching like every portable recipe) | empty |

A real launch is refused, with every missing piece named, when the checkout,
the venv Python, the server script, the config file, or (with vision on) the
encoder or projector is missing; a dry run renders with a warning instead, and
an unset `xestrata_root` warning says exactly which setting to fill in.

The GGUF must match the native pack and tokenizer named in that config.
IQ3_S and IQ3_XXS require separate packs; they can share the byte-identical PLE lookup shard and MTP files.

The launcher copies the config to a temporary file at execution time. `ctx` changes `--max-context`;
above 262,144 tokens it selects YaRN with scale `ctx / 262144`. This is an experimental
capacity setting, not a long-context quality claim. Dry runs do not modify files.

`reasoning_effort` sets the default (`none`, `low`, `medium`, `high`, `xhigh`); API requests may override it.
`vision` is optional: unset preserves the config, false removes its encoder, true enables it.
For vision, set `vision_exe` and `mmproj` or retain them in the config. The wrapper uses the selected
quant's `--native` shard as the encoder's language-model file and rejects missing files.
The CPU encoder avoids allocating GPU weights; vision accuracy must still be checked with real images.
Relative fields that name a path outside the checkout (`../`, absolute) fail
the build — the same `safe_artifact` rule the Strata paths follow.

### `kind: strata` (engine `strata`)

Runs [Strata](https://github.com/Niko1221/Strata)'s server
(`sycl/serve/server_intel.py`) and its SYCL engine from the user's own Strata
checkout, in one container of the user's locally built image (`image`, default
recipe value `strata-sycl-dev`, built by `docker build -t strata-sycl-dev
sycl/tools` in the checkout). The launcher neither builds nor ships Strata, and
runs none of Strata's setup. Linux only.

Settings (`settings-override.json` only, like `llama_bin`): `strata_root` — the
checkout, an absolute path; `strata_data` — the data folder Strata's setup
writes (default `<strata_root>/../Strata-data`, setup's own default).

Recipe paths, each relative and checked to stay inside its folder:
`strata_bin` (default `build-sycl-aot/strata`), `strata_python` (default
`.venv-sycl/bin/python`: a venv made with the image's Python, holding the
server's packages), `expert_profile` (default `data/expert-profile-sycl.bin`)
and `mtp_draft_vocab` (optional) inside the checkout; `strata_pack` (default
`packs/iq3_xxs`) and `strata_mtp` (default `mtp/rt`) inside the data folder.

Other fields: `kv` / `kv_options` (`--kv`, default option `int8`), `parallel`
(the server config's `"parallel"`: requests decoded together, at most 8; a
caller `slots` overrides it), `spec_tokens` (`--spec N` with the MTP draft
layer; the caller sends `mtp:false` to run without), `spec_p_min`
(`--spec-min-p`, default 0.5), `fixed_flags` (engine argv after the rendered
ones), and `env` (`{"NAME": "value"}`; only `STRATA_*` names with single-line
values are accepted, any other fails the build; passed as `docker -e` after
`ONEAPI_DEVICE_SELECTOR=level_zero:*`, `SYCL_CACHE_PERSISTENT=0` and
`ZES_ENABLE_SYSMAN=1`, and a caller `extra_env` entry with the same name wins).

The detected artifact is shard 1 of a two-shard GGUF
(`*-00001-of-00002.gguf`); shard 2 must sit next to it (a symlink is fine — each
shard is mounted by its real path). A real launch is refused, with every missing
piece named, when the checkout, engine binary, server venv, expert profile,
pack, MTP draft layer (with MTP on), draft vocabulary or either shard is
missing; a dry run renders with a warning instead.

The command: `docker run --pull=never --rm` with the selected cards' nodes only,
`--cap-add SYS_PTRACE` on two cards (Level Zero IPC under Docker's default
seccomp), `--ulimit memlock=-1`, `--oom-score-adj 1000`, `-p 127.0.0.1:<port>`,
and read-only mounts at `/strata` (checkout), `/strata-data/pack`,
`/strata-data/mtp` and `/models/<shard>`. The script writes the rendered
server config to `/tmp/b70-strata/config.json` inside the container, tails the
engine log into the container output (the launcher's server log), and execs
the server with `--host 0.0.0.0 --port <port>`. The config carries `exe`,
`cwd`, `tokenizer` (`<pack>/tokenizer`), `model_name` (the model's `name`),
`gpu`, `parallel`, `log` and `args`: `--pack --native --ple-gguf`,
`--expert-parallel-device 1` on two cards, `--expert-profile`,
`--max-context <ctx>` (per slot), `--kv`, the MTP flags, then `fixed_flags`,
the cache-off overrides and the caller's `extra` flags. The build result's
`image_hint` is what a launch shows, as an `image_missing` refusal, when the
image is not on the computer: a locally built image is never pulled.

### `kind: strata-hy4` (engine `strata`)

The Hy4-Flash shape of the Strata route: `strata-hy4-sycl`, the standalone
engine binary built from a patched [Niko1221/Strata](https://github.com/Niko1221/Strata)
v0.2.20 checkout (`engine/src/hy4flash/sycl/build_hy4_sycl.sh bmg`, output
`build-hy4-sycl-bmg/strata-hy4-sycl`), served by the checkout's
`engine/sycl/serve/server_intel.py` in the same `strata-sycl-dev` image. The
launcher neither builds nor ships Strata. Linux only. The verified recipe is
Tencent Hy4-Flash SQ-64 on two Arc Pro B70s (cookbook:
`docs/hy4-flash/HY4-FLASH-STRATA-SYCL.md`, recipe field `cookbook_url`).

Settings (`settings-override.json` only): `strata_hy4_root` — the v0.2.20
checkout, an absolute path (falls back to `strata_root` when the same
checkout serves both kinds).

Recipe paths, relative to the checkout and held inside it by the same
`safe_artifact` rule: `hy4_bin` (default `build-hy4-sycl-bmg/strata-hy4-sycl`),
`hy4_python` (default `.venv-sycl/bin/python`), `hy4_server` (default
`engine/sycl/serve/server_intel.py`).

Artifact fields: `engram_file` — the bare name of the mandatory Engram shard,
sitting next to the detected `.strata` pack. Both packs mount read-only at
`/models/<name>`.

Engine knobs, rendered into the engine config's `args`:

| field | flag / meaning | default |
|---|---|---|
| `draft` | `--draft` (`dfly2` or `off`); caller `mtp:false` forces `off`, `mtp:true` forces `dfly2` | `dfly2` |
| `threads` | `--threads` | 8 |
| `vram_experts_by_ctx` | `--vram-experts-gb` — the verified primary-card budget per context ceiling (`{"32768": 17, "131072": 15, "262144": 14}`); `vram_experts_gb` is the scalar fallback | 17 |
| `peer_vram_experts_gb` | `--peer-vram-experts-gb`; `-1` drops the flag | 25 |
| `ram_experts_gb` | `--ram-experts-gb` | 36 |
| `kv_host_above` | `--kv-host-above`, raised to `ctx` when `ctx` is deeper (256K stays all-VRAM) | 131072 |
| `env` | `HY4S_*`/`STRATA_*` names only, `docker -e` after `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, `SYCL_CACHE_PERSISTENT=0`, `ZES_ENABLE_SYSMAN=1`; caller `extra_env` wins | — |

`--gpus` names host GPU indices in primary-first order (the mapped cards
enumerate in PCI order under `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`): the highest
non-display card is primary, the desktop-driving card is always a peer. When
a selected card drives the desktop its expert budget is capped at the same
`gmu` fraction other engines get (`gmu_cap` × VRAM) and context steps down to
`ctx_safe`, unless the user forced a context. `kv`/`kv_options` are `fp16`
only — the engine serves fp16 KV. Prefix caching maps to `--session-reuse`
(`0` when off). The server config carries `arch: "hy4flash"`, `exe`, `cwd`,
`tokenizer` (`/tmp/b70-strata/tokenizer` — the server generates `vocab.json`
from the pack's Section 0), `model_name`, `gpu`, `gpu_order: "as_given"`,
`parallel`, `drafting`, `log` and `args`; the container command is the same
`docker run` shape as `kind: strata`, with `--cap-add SYS_PTRACE` on two cards.

## Custom artifacts (`model_id: "__custom__"`)

`Browse… / Set Custom Path` in the UI posts `custom_path` with
`model_id="__custom__"`. Rules:

- The resolved path must be inside a configured scan root and exist.
- Files: only `.gguf` (engine must be `llamacpp`). Directories are sniffed:
  `openvino_language_model.*` or xml+bin → `openvino`; else `vllm`, or `exl3`
  when `quantization_config.json` has `quant_method=exl3`. Picking the wrong
  engine fails the build with a "pick the matching engine" error.
- The recipe is a generic template (image, ctx 32768/20480/65536, power,
  `kv_options`) plus `ctx` from the artifact's `config.json` when present. There
  is no verified-recipe tuning — the launch warning says so.

## Recipe update channel (end to end)

1. **Publish.** `packaging/release.py` emits `version.json` (with
   `recipes_manifest_url`), `recipes-manifest.json`, and `recipes.json` into
   `release/`. The manifest is data-only:
   `{catalog_ver, recipes_url, recipes: {"<model_id>:<engine>": {ver, note?, recommended?}}}`
   where `ver` = `recipe_ver` or `catalog_ver`, `note` = `recipe_note`,
   `recommended` = `recipe_recommended`.
2. **Notice.** At startup the launcher fetches `version.json`
   (`B70_UPDATE_URL`, default `https://xecores.com/downloads/version.json`),
   then the manifest (`recipes_manifest_url`, else same directory). Each entry
   newer than the local `recipe_ver`/`catalog_ver` — or naming a model/engine
   absent locally — becomes a notice: card badge, "Get updated recipe" box, and
   a "New in the catalog" strip for unknown models.
3. **Apply.** `POST /api/recipes/update` fetches `recipes_url` (https, or
   localhost for testing; 8 MiB cap) and overlays the document in
   `catalog.apply_recipe_doc`:
   - model fields are replaced only from `REMOTE_MODEL_FIELDS`
     (`recommended_engine`, `recommendation`, `badge`, `blurb`, `subtitle`,
     `tags`, `chips`, `brand`);
   - recipe fields are **field-merged** over the local recipe, limited to
     `REMOTE_RECIPE_FIELDS` (`ctx`, `ctx_max`, `ctx_note`, `ctx_safe`, `power`,
     `dtype`, `kv`, `kv_options`, `prefill_options`, `prefix_caching`, `prefix_caching_note`,
     `download`, `spec_tokens`, `spec_p_min`,
     `speculative`, `draft_device`, `tensor_split`, `split_mode`,
     `offload_tensors`, `tool_parser`, `reasoning_parser`, `cim_long_ctx`,
     `search_name`, `inner_port`, `tp`, `perf`, `topology`, `recipe_ver`,
     `cookbook_url`) plus a bare `draft_model` filename;
   - exec-shaping keys (`kind`, `image`, `llama_bin`, `docker_sock`,
     `fixed_flags`, `serve_config`, `env`, and the Strata paths `strata_bin`,
     `strata_python`, `strata_pack`, `strata_mtp`, `expert_profile`,
     `mtp_draft_vocab`, `hy4_bin`, `hy4_python`, `hy4_server`, `engram_file`)
     and host paths (`model_path`, `gguf`, `source_model`)
     never come from the wire, so a catalog cannot swap the binary/image, pick
     a socket, append container argv, or remount host paths;
   - a model or engine this app does not ship is **refused**, not added: the
     payload cannot carry its `kind`/`image`, and the response says it needs a
     newer launcher app;
   - recipes missing `recipe_ver` are stamped with the applied `catalog_ver`;
   - `recipe_overrides` from `settings-override.json` are re-applied last and
     always win.
4. **Persist.** Applied models go to
   `${XDG_STATE_HOME:-~/.local/state}/b70-launcher/recipes-remote.json`
   (`{catalog_ver, applied_at, payload:{models}}`, merged by model id, newer
   `catalog_ver` kept) and are re-loaded at startup before notices are
   computed. The installed `recipes.json` is never modified. A disk rescan
   follows each apply.

## Caveats / inert fields

- The UI sends `model_id`, `engine`, `port`, `ctx`, `kv`, `prefill` (EXL3), `cache`, `gpus` (list of ints),
  `harness`, and `no_test`; it never sends `slots`, `mtp`, `use_docker`,
  `power`, `extra`, `extra_env`, or `models_dir`. Dual-GPU recipes rely on
  recipe-level `tp`/`tensor_split`/`gpus`.
- Shipped but not read by the backend: recipe `ver` (the code reads
  `recipe_ver`), `perf_note`, `topology` (allow-listed for updates but not
  consumed), and `download.verify`. The UI shows `perf`, not `perf_note`.
- `settings.json` `power_modes`, `vllm_kv_options`, `llamacpp_kv_options`,
  `terminal_linux`, and `harnesses` are shipped but unused — the UI hardcodes
  the power/KV choices, `harness.harness_line` fixes the client commands, and
  `open_harness` probes terminals itself.
- `POST /api/settings` can write only `scan_dirs`, `models_dir`, `open_with`,
  and `sync_clients`; `settings-override.json` also accepts `ovms_repo`,
  `llama_bin`, `exl3_data_root`, `strata_root`, `strata_data`, `strata_hy4_root`,
  `xestrata_root`, and `recipe_overrides` when edited by hand.
