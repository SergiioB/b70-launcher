<p align="center">
  <img src=".github/banner.png" alt="B70 Launcher — local LLM inference on Intel Arc Pro B70" width="720">
</p>

<p align="center">
  <a href="https://github.com/SergiioB/b70-launcher/releases/latest"><img src="https://img.shields.io/github/v/release/SergiioB/b70-launcher?color=00f0ff" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-00f0ff" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/platform-Linux-lightgrey" alt="Linux">
  <a href="https://github.com/SergiioB/b70-launcher/actions/workflows/test.yml"><img src="https://github.com/SergiioB/b70-launcher/actions/workflows/test.yml/badge.svg" alt="Tests"></a>
</p>

# B70 Launcher 0.6.23 (Linux source)

Local desktop launcher for LLM inference on the Intel Arc Pro B70. Model library → recipe pick (vLLM XPU / llama.cpp SYCL / OpenVINO / EXL3) → inspect the exact command → launch & test. Pure Python stdlib — no pip install, no bundled binaries.

```sh
curl -fsSL https://xecores.com/downloads/get.sh | sh
```

## How it looks

<table>
  <tr>
    <td><img src=".github/screenshots/welcome.png" alt="Welcome — recipes come from the B70 Inference Cookbook by SergiioB"></td>
    <td><img src=".github/screenshots/downloading.png" alt="Download in progress — percent, size, speed and time left"></td>
  </tr>
  <tr>
    <td><img src=".github/screenshots/multi-card.png" alt="Multi-card recipe — each card's PCIe link and a warning when one is slower"></td>
    <td><img src=".github/screenshots/agent-deepseek.png" alt="DeepSeek opened by the launcher on the selected model"></td>
  </tr>
  <tr>
    <td><img src=".github/screenshots/library.png" alt="Library — detected artifacts, recipe pick, launch summary"></td>
    <td><img src=".github/screenshots/dry-run.png" alt="Dry-run command preview — nothing is hidden"></td>
  </tr>
  <tr>
    <td><img src=".github/screenshots/session.png" alt="Running session — speed, tokens, VRAM, watts and a row per agent"></td>
    <td><img src=".github/screenshots/usage.png" alt="Usage — requests and tokens per agent, today and all time"></td>
  </tr>
  <tr>
    <td><img src=".github/screenshots/agent-codex.png" alt="Codex opened by the launcher on the local Qwen3.8-27B"></td>
    <td><img src=".github/screenshots/agent-omp.png" alt="OMP opened by the launcher on the local Qwen3.8-27B"></td>
  </tr>
</table>

**How it works:** pick a model → pick an engine recipe (vLLM XPU / llama.cpp SYCL / OpenVINO / EXL3) → inspect the exact command (dry-run preview) → launch. Running servers survive restarts and are re-adopted; recipe updates arrive over the release channel and apply as state overlays — your install is never rewritten.

## Run it

```sh
b70-launcher                 # open the app
b70 list                     # models and engines on this machine
b70 launch qwen38-27b        # start a model and wait until it answers
b70 agent pi                 # open an agent on it: pi, omp, droid, codex or deepseek
b70 usage                    # tokens per agent, today and all time
b70 stop                     # stop the model
```

## Requirements

- Linux, an Intel Arc Pro B70 (PCI ID `8086:e223`, any board partner) and the
  `xe` kernel driver; your user in the `render` and `video` groups.
- Python 3.9+ for the launcher itself (standard library only, nothing to pip
  install).
- **Docker** for every container engine (vLLM XPU, llama.cpp SYCL, OpenVINO,
  EXL3). **Docker 20.10 or newer**: every container the launcher starts is run
  with `--pull=never`, so an image that is missing at run time fails the run
  instead of being downloaded behind your back (`docker run --pull` exists
  since 20.10). Each recipe pins one engine image and pulls that exact digest,
  never a
  floating tag. The image is never downloaded without a yes, and the question
  states the registry's compressed size, the space it takes unpacked (an
  estimate, about four times the download: 4.0 GiB → 16.1 GiB for the llama.cpp
  image, 7.2 GiB → 31.8 GiB for EXL3) and the free space of the Docker store
  that will receive it. A copy out of the main store is not an estimate: it is
  costed by the unpacked layers Docker itself reports, because with the
  containerd image store (Docker 29's default) `docker image inspect`'s `Size`
  is only the compressed content — 7.2 GiB of an image whose copy writes 22.4 GiB.
  A pull or copy that would leave that store under 10 GiB or under 10% of the
  disk free is refused with the shortfall named; `--pull-anyway` overrides it. EXL3 keeps its images in a second Docker daemon under
  `exl3_data_root`, and an image the main Docker store already holds is copied
  there instead of downloaded again — verified layer by layer, and tagged
  `b70-local/<image>:<digest prefix>` on that daemon, because a copy keeps no
  digest and `docker run` on the pinned reference would download it again. A
  tag alone proves nothing (anyone can `docker tag` anything into that
  namespace): before a launch runs one, the copy's layers and config are
  checked again — against the pinned image while the main store still has it,
  otherwise against the identity the launcher recorded when it proved the copy.
- **Passwordless sudo** for the EXL3 daemon commands (`sudo -n`), only if you
  launch EXL3 recipes.

## What is new in 0.6.38

- **The xe-serve Standard recipe (XeBit4.9) shows measured speeds with their version and shape.** It cites the xe-serve v0.10.0 receipts for one Arc Pro B70 (11,850.5 tok/s prefill at 8K, 125.1 tok/s serial decode at 8K, 403.7 to 414.8 tok/s with DFlash-2 k=7) and the v0.11.0 receipt for two B70s (13,109.5 tok/s prefill at 8,820 tokens), and says plainly that the launcher's own default launch was not re-measured and that other tiers and cards are not claimed.
- **Update notice for xe-serve v0.11.1.** Installed launchers see that v0.11.1 is the current xe-serve and how to update it (`git pull --ff-only && ./install.sh --install-bin`, or `docker pull ghcr.io/sergiiob/xe-serve:v0.11.1`).
- **The xe-serve engine work is included.** The native xe-serve engine, the four Qwen4-35B-A3B tiers, vision and the coding-harness wiring that were on a feature branch now ship in a release.

## What is new in 0.6.37

- **An engine image that is already on this computer is copied, not downloaded again — and the copy is proved before it runs.** An EXL3 recipe runs on its own Docker daemon with a store of its own, which cannot see an image the main store holds: the launch now says where it is, copies it (`docker save | docker load`) under the same yes, and proves the copy by its layers and image config, because `save | load` keeps neither the digest nor the image id. The copy gets a launcher-local tag (`b70-local/<image>:<digest prefix>`) that later launches run, so Docker cannot quietly download the image again; the tag is checked again on every launch (its layers and config against the pinned image, or against what the launcher recorded when it proved the copy), a copy that does not match is removed, and a reference that pins no digest is refused instead of copied. What a copy writes is its unpacked layers, which on a containerd-store source is *not* the size that store advertises: the store type comes from `docker info`'s `DriverStatus` (`io.containerd.snapshotter.v1`), and on the containerd store the unpacked size is read from the Engine API's `GET /images/<ref>/json?manifests=1` over that daemon's unix socket (`Manifests[].ImageData.Size.Unpacked`: on the reference EXL3 image, 7.78 GB compressed but 22.3 GiB unpacked). `docker image inspect` cannot answer it — the CLI never prints `Manifests` — and when the figure cannot be read (no socket, a remote `DOCKER_HOST`, an API that will not answer) the disk check falls back to the four-times estimate, said out loud: one store's compressed size is never passed off as the space a copy takes. No `docker run` the launcher builds relies on Docker's default pull: every one of them carries `--pull=never`, so a missing image fails the run instead of downloading (Docker 20.10+). A copy that fails never becomes a download: the launch stops and offers `--pull` as the download it is, and a main store that cannot export the image is reported with save's own error, not as a network problem. The question says "size unknown" when the registry cannot be asked, and a hung registry probe is remembered instead of making every request wait again.
- **A card that drives the desktop is no longer the default launch card (F4).** The default for a single-card recipe is the first free B70 that does not drive the display; the desktop card is used only when it is the only free one. One choice in `hardware.default_launch_gpus` feeds the CLI default, the interactive picker, `/api/build` when no `gpus` are sent, and the app's preselected card — the two copies of the rule (in `cli.py` and `builders/common.py`) are now one. Found on a 2× B70 desktop: GPU 0 drove the desktop (5,213 MiB), `b70 launch inkling2-mini -e vllm -g 0` capped the budget at 0.81 but kept the 90,112-token context, and vLLM refused after 54 s (7.5 GiB KV needed, 4.07 GiB available); the same recipe on the free card loaded in 99 s.
- **A launch on a display card says so before it starts.** When the desktop reserve leaves less VRAM than the recipe's own `gmu` budget, the plan warning, `b70` and the app name the desktop VRAM in use, say the recipe's context may not fit, and name the free card to use instead (`-g 1`). The step-down itself is unchanged, and an explicit `--ctx` is never lowered. Multi-card recipes are untouched.

## What is new in 0.6.37

- **A context that does not fit says so (#39).** When vLLM cannot fit the context in GPU memory, the launch names the cause: the KV cache the context needs, what is left on the card, and the largest context vLLM estimates will fit. The next steps are ready to paste: a smaller `--ctx`, a free card that does not drive the desktop, or `--kv fp8` when the recipe offers it. The log excerpt shows the worker's own error, not the parent's frames.
- **Launches avoid the card that drives your screen (#37).** With no `--gpus`, a launch picks a free B70 that does not drive the desktop. A launch on that card says before it starts how much memory the desktop holds and what it leaves for the context.
- **Reasoning stays out of the answer (#36).** Qwen and Nemotron recipes pass vLLM's reasoning parser, so agents receive the reasoning separately instead of `<think>` text inside the reply.
- **Stop and status tell the truth (#35, #41, #44).** `b70 stop` waits until the engine and its child processes are gone and only then says `stopped`; an engine that will not stop keeps its port and card blocked and says so. `b70 status` answers in well under a second even when a Docker daemon hangs. A native engine's worker processes are no longer listed as an outside program on the card.
- **Engine images are never downloaded or copied without a yes (#38, #40, #42, #45).** Every container starts with `--pull=never`, so a missing image stops the launch instead of downloading. For the EXL3 daemon, an image already in your main Docker store is copied, checked layer by layer, and never downloaded. The question shows what the copy writes on disk (the unpacked size, read from Docker) and is refused when it would leave less free space than the launcher keeps; `--pull-anyway` overrides. A launch's load time no longer counts the download.
- **llama.cpp containers report healthy (#43).** The server listens where the image's own health check looks, so `docker ps` no longer shows `(unhealthy)` for a server that answers.

## What is new in 0.6.36

- **Every launch failure says what happened and what to do (#34).** Docker not installed, not running or refusing your user; a port already taken (with the program using it and a free port to use instead); a busy, missing or inaccessible GPU; an engine that stops while loading (the last useful log lines, and the cause only when the log or exit status states it: out of memory, killed, a rejected option, a missing file); a load that takes longer than usual. The CLI and the app show the same title, sentence and next steps.
- **Engine images are never downloaded without a yes.** A missing image stops the launch before anything starts and names it. `b70 launch … --pull`, a yes to the CLI's question, or the app's confirm downloads the pinned version with visible progress; Stop cancels it.
- **A cleaner model picker in the terminal (#32).** `b70 launch` with no model lists models by family with a status and one line on who should pick each, asks for the engine only when there is a choice, then launches after one summary line (`Enter` = launch, `o` = options, `q` = quit). `b70 list` is grouped by family; engines on disk read `✓`, held ones `(held)`. `--json` output only gained a `status` field.
- **The test suite gives the same result on any computer (#33).** It runs on a fake two-B70 machine instead of reading this computer's GPUs, `/proc` and user folders. `b70 doctor` and `b70 serve` name the token file of the daemon actually in use.

## What is new in 0.6.35

- **Downloads show their source before anything is saved (#28).** `b70 download` and the app list the Hugging Face link pinned to one commit, the publisher, license, access, file count, destination and free disk before and after, then ask "Download from this link?". `--yes` skips only the question. The transfer fetches exactly the commit you confirmed; if a newer upload lands in between, the launcher asks again.
- **Every downloaded file is hash-checked.** A file is kept only when it matches the SHA-256 (or git blob hash) Hugging Face lists for it; a bad copy is deleted. Verified on a 2× B70 desktop: Caveling 2 Mini, 19 of 19 files.
- **Clear download errors.** No internet, timeouts, dropped connections, a full disk, no write permission, 404, rate limits and server errors each print a title, one sentence and the command to try again. Running `b70 download` again re-attaches to a running download, `--cancel` stops it, and partial files resume.
- **Half-downloaded models no longer look launchable.** A folder counts as a model only when its weights are complete (no `.part`, every indexed shard present). A Hugging Face cache with only config files used to show "On disk" with Launch enabled.
- **A cleaner model screen (#29).** Context and GPUs up front; port, target app, KV cache, prefix cache, speculative decoding and vision fold under "More options" with a one-line summary. Settings appear once the model is on disk, there is one Download button, and a recipe that still needs a setting shows "Finish setup" instead of a Launch that would fail.
- **Where each engine runs (#30).** The app and CLI say "Runs in a container" or "Runs on this PC · no container" (Inkling 2, Caveling 2, XeStrata, llama.cpp with `llama_bin`). Containers separate Python and the GPU runtime; the kernel and GPU driver are always your system's.
- **Model families and a plain "why" per recipe (#31).** The library groups variants by family, and each recipe carries one plain line on who should pick it. Qwen3.8-Flash-Next on XeStrata now starts at its native 262,144-token context; 350K stays available as the maximum.

## What is new in 0.6.34

- **Caveling 2 Mini verified Inkling 2 drop-in recipe (#27):** adds `caveman-so/caveling-2-mini@682ec7d2` (concise-reasoning fine-tune; 168 BF16 attention tensors updated, NVFP4/MXFP8 experts and DSpark `mtp.safetensors` byte-identical to Inkling 2 Mini) to `recipes.json` and `HF_APPROVED_REPOS`, and generalizes `_is_inkling2_recipe()` so Inkling derivatives auto-arm `INK2_HYBRID_PREFIX_SDPA=1`, `INK2_ESIMD_DECODE_ATTN=1`, and single-slot ring prefix cache without leaking to non-Inkling recipes. Verified live on 1× B70 (`230 W`, display-sharing card, `mbt=1024`, FP8 KV, CUTLASS Xe2 + ESIMD + Hybrid SDPA + DSpark `k=7`): `92.7 / 86.0 / 67.2 / 71.2 tok/s` across `0 / 8K / 32K / 64K` at `effort=0.9` (`10/12` finished answers in 2,048 cap), `97.8 / 102.1 tok/s` at `effort=0.2` (`TTFA 16.5 / 23.2 s`), `8/8` quality/tool/32K+64K needle/Vision OCR PASS.

## What is new in 0.6.33

- **Inkling 2 Mini exact-tail single-slot ring prefix cache (#26):** auto-arms `INK2_RING_PREFIX_CACHE=1` on Inkling 2 `vllm-native` launches when prefix caching is explicitly enabled (`--cache on`), `slots == 1`, and one `site-packages` dir carries both `vllm_inkling2_xpu/ring_prefix_worker.py` and the patched `vllm/v1/core/kv_cache_manager.py` hook (zero leakage to non-Inkling native recipes, clean `=0` opt-out, split-install & editable warnings, and default remains `--no-enable-prefix-caching`). Updated Cookbook `v1.22.0` perf notes (`5.35→0.05 s` @ 18K, `25.4→0.14 s` @ 75K, `49.6→0.21 s` @ 128K resends; `0.35–0.38 s` 5-turn `75K` warm TTFT).

## What is new in 0.6.32

- **Inkling 2 Mini ESIMD XMX decode + chunked oneDNN prefix SDPA (#25):** auto-arms `INK2_HYBRID_PREFIX_SDPA=1` and `INK2_ESIMD_DECODE_ATTN=1` (`SWA_SPLITS=16`, `FULL_SPLITS=128`) on Inkling 2 `vllm-native` launches when the patched `vllm_inkling2_xpu` plugin and `_inkling_esimd_attn_xe2*.so` extension are detected in `vllm_venv` (with clean `=0` disable semantics, editable-install warning, and zero leakage to non-Inkling native recipes), plus Cookbook `v1.21.0` perf metrics (`68.0/76.1/56.6 tok/s` decode, `3,048/2,575/2,023 tok/s` cold prefill @ `64K/128K/245K`, `-22%..-34%` J/tok).

## What is new in 0.6.31

- **Hy4-Flash dual-B70 Strata SYCL recipe (#24):** adds `hy4-flash` (`kind: strata-hy4`, 2x 32 GB Arc Pro B70) for patched `Niko1221/Strata@v0.2.20` (`strata-hy4-b70-opt.patch`), supporting asymmetric primary/peer expert budgets (`17/15/14 GiB` primary + `25 GiB` peer), all-VRAM KV up to `256K` (`--kv-host-above 262144`), lossless `--draft dfly2` (`drafted == serial` 3/3 SHA-256 w/ `HY4S_VRAM_STATIC=1`), mandatory Engram-Q8 sidecar downloads, and display-card peer capping.

## What is new in 0.6.30

- **Ko-fi strip, flow fixes, bundled Inter (#24):** quiet "Buy me a coffee" chip pinned to the library footer plus a welcome-dialog line; three workspace flow fixes (dead-end empty state, scroll-to-workspace on model pick in stacked layout, GPU-busy hint pointing at the header cards); bundled Inter variable font replaces system-ui for identical rendering on any distro (CSP `font-src 'self'`); engine switch chips become two-line (name+quant over status) for aligned text.

## What is new in 0.6.29


- **UI de-clutter & multi-card grid polish (#23):** borderless ghost engine chips (cyan outline on active only), recessed borderless segmented tracks, flattened inline GPU card stats (`Status`, `Power`, `Cap`, `Link`), inline field hints, and `auto-fit` 1/2/4-card hardware grid with no empty track on single-GPU hosts.

## What is new in 0.6.28

- **Modernized UI/UX (#21):** dark-studio palette with Xe cyan accent, segmented pill controls (Context, KV cache, Prefix cache, Speculative decoding, Vision), compact stat pills + collapsible `<details>` notes, and per-GPU panels with Display/Dedicated badges, live VRAM bars, and inline Stop→Confirm controls.
- **Display-GPU VRAM adaptation & Stop GPU client API (#22):** detects connected displays (`is_display`), desktop VRAM (`desktop_vram_mib`), and usable VRAM; adapts default `gmu`/`ctx` safely on display cards; adds `POST /api/gpu/stop-client` (refusing desktop shells, foreign UIDs, and non-GPU PIDs).
- **Inkling 2 Mini Vision + FP8 KV & full recipe context audit (#22):** adds `kv_options: ["auto", "fp8"]` (up to `512K` KV) and `vision` toggle (`--limit-mm-per-prompt {"image":4}`) to `inkling2-mini`, and ensures every recipe in `recipes.json` carries validated `ctx`/`ctx_safe`/`ctx_max`/`kv` defaults.

## What is new in 0.6.27

- **Inkling 2 Mini (vllm-native).** Thinking Machines' 26.4B looped-MoE model on one 32 GB B70: native NVFP4/MXFP8 through a host vLLM XPU venv (the new `vllm-native` recipe kind, `vllm_venv` in `settings-override.json`) with DSpark k=7 up to 106K context out of the box and 200K-256K no-spec with `--no-mtp`.
- **Board-partner B70s are recognised.** An Arc Pro B70 is now identified by its PCI ID `8086:e223` alone — the subsystem ID only names the board vendor, so ASRock (`1849:6025`), Sparkle, Gunnir and other AIB cards no longer hit "not a B70" (issue #8). The 32 GB VRAM fallback applies to every `8086:e223` card.
- **KDE and desktop apps no longer block a card.** `plasmashell`, `kwin`, `kded`, `krunner`, `ksmserver`, `kactivitymanage`, `kdeconnect`, `konsole`, `dolphin`, `spectacle`, `xdg-*`, `zen`, `librewolf`, `telegram`, `claude` and friends join the desktop-client list, and any render-node client holding under ~512 MiB of VRAM counts as a desktop shell rather than a workload — while real engines holding multi-GiB VRAM still mark the card busy (issue #8).
- **The Hugging Face cache is scanned.** Models already in the local hub cache (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `~/.cache/huggingface/hub`) are detected as `models--<org>--<repo>/snapshots/<rev>` — `refs/main` preferred — so a repo fetched with `hf download` or vLLM is launchable without a second copy under `~/models` (issue #18). File links must resolve inside their repo, and container engines mount the whole repo dir so `../../blobs` links stay alive.

## What is new in 0.6.26

- **The Storage section is titled "Storage manager: free disk space".** Searching the docs for "storage manager" now finds it first.

## What is new in 0.6.25

- **The README keeps its Storage, speed and Uninstall sections.** They had only ever been described inside the rolling "What is new" notes, so the next release removed them. They are now standing sections, and a test fails if they disappear. The 0.6.24 installer fix (the PATH warning no longer claims a menu entry when none was written) ships in this release too.

## What is new in 0.6.24

- **The installer's PATH warning tells the truth about the menu entry.** When the install path is one a menu entry cannot hold (a quote, backtick, dollar sign or backslash), the warning no longer says the menu entry works; it says none was written and prints the command that starts the launcher.

## What is new in 0.6.23

- **"Setup needed" before you launch.** A recipe that needs a setting this machine has not provided (`xestrata_root`, `strata_root`, or `model_path` when the model cannot be downloaded and is not on disk) now says so in the model card, on the engine button, in `b70 list` (`⚙ setup`) and in `b70 show` — with the exact setting to fill in. The card's "Open settings" dialog shows a paste-ready `settings-override.json` snippet, a copy button and an "Open settings folder" button.
- **Storage manager, round 2.** Items are grouped by disk with per-disk free space and a "free after delete" line for your selection, with sort (size, name, last launched, kind) and a search box. "Select suggested" first explains exactly what it will select (list + total). Deletions run in the background: the dialog stays usable, a progress line names the current item, and results land in a banner. Models move to your desktop trash by default (freedesktop home trash, same disk only — an item on another disk is deleted permanently and says so); permanent delete is an explicit choice. Per item: Copy path and Open folder. Keyboard: arrows walk rows, Space toggles, Shift+Space or shift-click selects a range, Esc closes the confirm before the dialog, focus returns to the Storage button, and the selection total is announced to screen readers.
- **`b70 rm --trash / --permanent`.** The CLI matches the dialog: trash is the default for models, `--permanent` skips it, and the output names the method per item. `b70 storage` adapts to narrow terminals (bars, mounts and columns shrink), gains `--sort` and a positional filter, and `--json` is a documented, tested shape. Shell completion covers the new commands and flags.
- **Long deletes no longer block the API.** `POST /api/storage/delete` with `"async": true` starts a background job polled at `GET /api/storage/jobs` — what the UI uses, so a 50 GB tree or a slow `docker image rm` never freezes other calls.
- **Install-path hardening.** The `b70` and `b70-launcher` wrappers single-quote the install path, so a `$(…)` or quote in `HOME` can no longer run when you start the launcher; a newline in `HOME` is refused up front; a `%` in the menu entry is written `%%`, and a path a menu entry cannot hold (a quote, backtick, dollar sign or backslash) skips the menu entry with a warning. The recipe update channel accepts plain `http` only for the exact hosts `127.0.0.1`, `localhost` and `::1` (it used to accept `http://127.0.0.1.attacker.tld`), and a published recipe field with the wrong type is dropped instead of crashing the launch builder.
- **Windows/headless hardening.** The storage snapshot and the request log no longer depend on `/proc/mounts`, Docker or `/sys/class/hwmon` being present — regression-tested with all three missing.

## What is new in 0.6.22

- **Storage manager.** Click Storage in the header (or run `b70 storage`) to see free space on every disk, then every model, unfinished download and pinned engine image with its exact size, the recipes that use it and when you last launched it. `b70 rm` and the dialog delete by id, never by path, and refuse anything a running server or container uses, anything outside your model folders, and Docker images no recipe pins. Models are deleted, not moved to a trash.
- **Speed and energy per request.** Every request an agent sends through the launcher is recorded with its time to first token, decode tokens per second after the first token, prefill rate and the energy the card drew. Usage and `b70 usage` show the medians per model. The Test prompt speed is now labelled end to end, because it included the wait for the first token.
- **Reviewed first run.** The catalog carries `first_run` (Qwen3.8-27B on EXL3). `b70 doctor` suggests it, and the old "best default" badge is gone from Qwen3.6-35B.
- **Portable XeStrata recipes.** The catalog no longer contains the author's machine paths. Set `xestrata_root` in settings (and `model_path` for the pack you downloaded); a launch preview names whatever is missing.
- **Installer prints the next steps.** After the install it shows `b70 doctor`, `b70 list` and the first-run launch command.
- **Honest first-load estimate.** The session card shows the last measured load time for a recipe, or says that a first load compiles kernels and usually takes several minutes. The Context box follows the running session.
- **Fixes.** An idle card no longer reads 100% busy. Scan folders can no longer be a system folder or your home's parent. The update notice opens `xecores.com/start#install-launcher`. Launch errors name the field and range that is wrong.

## What is new in 0.6.21

- **Desktop apps no longer block a card.** A window that holds a render node (Electron or Chromium apps such as T3 Code, VS Code or a browser, and the Citrix client) was counted as a GPU workload, so `b70 launch` refused the card with "GPU 1 is in use". Chromium and Electron helper processes and these apps are now treated as desktop clients. Real workloads, including a low-memory compute process, still block their card.
- **Warning before the EXL3 image lands on a small disk.** Previews warn when the image store (`<exl3_data_root>-docker`) has under 40 GiB free; the pinned image is about 32 GiB and the default store is in your home directory.

## What is new in 0.6.20

- **EXL3 honors `--no-mtp`.** The flag now passes `vllm.speculative_config=null` to the EXL3 server. Versions up to 0.6.19 accepted the flag but left the MTP3 drafter on. EXL3 MTP3 can change the greedy answer; use `--no-mtp` when you need the model's own greedy output. Route evidence: [cookbook EXL3 page](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/qwen38-27b/EXL3-XPU.md).
- **Prefix-cache wording.** `--cache off` is described as a correctness tool, not only a benchmark setting. A cold prompt or a passing smoke does not qualify the cache-hit path on a changed speculative stack.
- **Docs:** running Strata natively on Windows with two B70s (contributed in #7).

## What is new in 0.6.19

- **Separate IQ3_S Flash-Next recipe.** `b70 launch qwen38-flashnext-iq3s -e xestrata` uses its own GGUF, native pack and server config. IQ3_XXS remains available for comparison. Setup and measured results: [cookbook quant comparison](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook/blob/master/docs/qwen38-flash-next/QWEN38-FLASH-NEXT-XESTRATA.md).
- **Launch overrides leave source configs intact.** XeStrata context, vision and default reasoning are applied to a temporary launch config. Dry runs no longer change the user's vision settings. `--effort` sets the server config default rather than passing an unsupported flag to the upstream server; per-request effort still wins.
- **Native context by default for IQ3_S.** 262,144 tokens; optional 350,000-token YaRN configuration is experimental. Allocation and short-prompt replies do not establish long-context accuracy.

## What is new in 0.6.18

- **XeStrata dual-B70 recipe for Qwen3.8-Flash-Next.** Added the native XeStrata serving route with MTP4 (`b70 launch qwen38-flashnext -e xestrata`). The earlier 122.2 tok/s figure belongs to a submitter's LocalMaxxing run, not a reproduced workstation result. Use the cookbook's matched quant comparison for local measurements.
- **Direct artifact resolution for multi-shard GGUF routes.** `recipes.json` now supports exact `model_path` pointers for multi-shard models so detection resolves immediately without relying on fuzzy disk scanning.

## What is new in 0.6.17

- **Interactive CLI GPU, context, and port selection + `--headless` flag.** Interactive CLI launches (`b70-launcher --headless` / `b70 launch`, with `--no-open` and `--cli` kept as aliases) now prompt for target GPU(s) (`0`, `1`, or `0,1`), context size (`8K..256K` presets or `64K` shorthand), and port (auto-picking the first free port starting at `8000`). Single-card launches automatically default to the first free B70 card (e.g. GPU 1 when GPU 0 is busy), and choosing a busy GPU offers to stop the blocking workload before launching. `-g`/`--gpus` and `K`-suffixed `--ctx` (e.g. `-c 64K`) work on CLI invocations too.
- **Fixed EXL3 isolated `dockerd` startup when `/etc/docker/daemon.json` defines `data-root`.** `exl3_stack.py` now passes an isolated `--config-file` to `dockerd` so host-level `/etc/docker/daemon.json` settings cannot conflict with the EXL3 `--data-root` flag.
- **Interactive CLI picker hides held recipes.** Models and engine routes on `operator_hold` (such as `qwen38-27b-fp8-tp2`) are hidden from the interactive CLI picker so only launchable routes appear. `b70 list` and `b70 show` explicitly mark held routes.
- **External GPU workloads shown in CLI status and stoppable via `b70 stop`.** GPU containers and processes started outside the launcher (e.g. `bolt-vllm-tp2`) are attributed from DRM render-node clients + Docker cgroups, displayed in `b70 status` / `b70 monitor` / the interactive picker header, and can be stopped directly via `b70 stop <name>` (`b70 stop --all` or `'s'` in the interactive picker).


## What is new in 0.6.16

- **Headless CLI recipe launcher from `b70-launcher`.** Running `b70-launcher` on a headless terminal (or with `--cli`) now automatically ensures the background daemon is running and opens the interactive CLI recipe picker (live GPU/server status + model and engine selector). `b70-launcher` also forwards all `b70` subcommands (`list`, `launch`, `status`, `monitor`, `stop`, `down`, etc.).
- **Fixed headless SSH display detection.** `appwindow.py` now requires an explicit `DISPLAY` or `WAYLAND_DISPLAY` in the environment instead of matching a bare `wayland-*` socket in `XDG_RUNTIME_DIR`, preventing remote/SSH sessions from opening a GTK window on a local seat and hanging the terminal.
- **Direct `--stop` / `--down` flag and port-collision hints.** `b70-launcher --stop` gracefully shuts down the active daemon on the target port, and non-interactive port collisions print the exact CLI commands to launch recipes, stop, restart, or inspect status.

## What is new in 0.6.15

- **Bolt sampling matches the model card.** Both Nemotron 3.5 Bolt 74B routes now default to temperature 1.0 and top_p 0.95. vLLM uses `--override-generation-config '{"temperature":1.0,"top_p":0.95}'`; llama.cpp uses `--temp 1.0 --top-p 0.95 --top-k 0 --min-p 0` so its extra truncation filters do not change that policy. Explicit client sampling values can still override the server defaults.
- **Existing benchmark results are unchanged.** The published timing results describe their original run settings, not new measurements with these sampling defaults.

## What is new in 0.6.14

- **New route: Nemotron 3.5 Bolt 74B-A9B on two B70s with vLLM.** Our AutoRound int4 build runs tensor parallel on two cards, both capped at 180 W. Decode is 60.5 tok/s on an 886-token prompt and 23.0 tok/s on a 64,000-token prompt; prefill is 2,925 and 486 tok/s. Median of 5 runs on one host. The one-card llama.cpp recipe stays the default.
- **64K context by default, 262K if you ask.** The full 262,144 tokens load, and the model found a fact hidden in a 249K-token prompt, but reading a 250K prompt takes about 35 min.
- **Recipes can run an entry script.** A two-card vLLM recipe can name a start script and the patches it needs. The launcher mounts them and refuses to start if one is missing.

## What is new in 0.6.13

- **New model: Nemotron 3.5 Bolt 74B-A9B.** NVIDIA's 24 GB GGUF runs fully on one B70 with image input, from a patched llama.cpp SYCL image. Prefill is about 850 tok/s on a short prompt and 1,281 tok/s on a 32K prompt; decode is 26.3 tok/s. The full 262,144-token context fits in 26.5 GiB, and the model found a fact hidden in a 250K-token prompt. No draft model: Bolt has no MTP head, and NVIDIA's DFlash drafter is slower on this card.
- **Recipe settings for llama.cpp.** A recipe can set `GGML_SYCL_*` engine settings. Only the installed recipe file can set them; recipe updates from the web cannot.

## What is new in 0.6.12

- **Prompt cache on for Nemotron DFlash too.** Its second check on this host gave the same answers with the cache on and off, so every recipe now starts with the cache on.
- **One agent per card.** EXL3 Qwen3.8-27B recipes now say how to run several agents. On real agent work, 4 agents on one card gave only 16 % more total tokens, and the slowest replies took 4x longer to start. Run one agent on each card instead.
- **Corrected speed text.** The Qwen3.8-27B EXL3 recipe states its token rate (63.6 tok/s at a 512-token prompt) instead of an old per-chunk figure. The SC5 recipe now names its test cells correctly (512- and 8,192-token prompts).

## What is new in 0.6.11

- **Prompt cache on by default.** Recipes now reuse already-processed prompt prefixes, including the vLLM MTP and AutoRound recipes, which used to start with it off. Agents that resend a long conversation each turn get their reply much sooner: on 43 real agent sessions, about 97 % of every prompt was a resent prefix. Exception: Nemotron DFlash stays off for now, because its check on this host did not pass all its answer tests. The vLLM MTP and AutoRound recipes were not checked on this host.
- **Prefix cache setting.** Advanced has a Prefix cache option (`b70 launch ... --cache off` on the CLI). Turn it off only for testing and cold-prompt benchmarks.

## What is new in 0.6.10

- **Max-quality prompt reading for EXL3.** EXL3 recipes have a Prefill setting next to KV cache precision (`b70 launch ... --prefill fp16` on the CLI). The default, int8, reads prompts fastest. fp16 keeps the served output closer to the model: on SC5 int8 prefill shifts the chat token distribution by about as much as 70 % of SC5's own quantization error. fp16 reads cold prompts about 1.5x slower up to 32K and 1.3x slower at 128K and above; generation speed is the same.
- **Custom environment variables reach EXL3 engines.** Entries in Environment (`--env NAME=value`) now override the engine's own serve config, which used to win silently.

## What is new in 0.6.9

- **A welcome on first start.** It explains where the recipes come from (the Intel Arc Pro B70 Inference Cookbook by SergiioB, linked on GitHub), the three steps to a running model, and how to request a new recipe with the issue form or add one with a pull request. The library footer keeps the link; About opens the welcome again.
- **Multi-card recipes are checked against your cards.** A recipe that needs 2 cards says "Needs 2 GPUs" in the library and blocks launch when fewer B70 cards are usable. The GPU list offers every valid card combination on hosts with more than two cards, and the CLI accepts any card number (`--gpus 2,3`).
- **PCIe link per card.** Each card shows the link it trained at (for example PCIe 4.0 x8, about 15.8 GB/s) and the card's own maximum. When a multi-card launch would use a narrower or uneven link, the app and the command preview say so. If the reading is wrong, set it in the Hardware dialog (click any GPU chip).
- **Telemetry fits any number of cards.** With more than two cards the header chips shorten to card number, VRAM bar and watts; the Hardware dialog lists every card with status, VRAM, power, temperature and link.
- **Downloads you can follow.** The model card shows percent, size done, speed averaged over 5 seconds, time left and the file in progress. Cancelling keeps the partial files, and Resume continues from them, also on a nearly full disk. When the files land, the button turns into Launch recipe.
- **Gated models explained.** A license-gated Hugging Face model is caught before anything downloads, with a link to accept its terms and the sign-in step (`hf auth login` or `HF_TOKEN`). A token is used when present and is sent only to huggingface.co.
- **Agents open on the selected model.** Checked for every agent: Codex starts with the session's model selected, DeepSeek's web UI has it as the default, and Pi, OMP and Droid are set to it.

## What is new in 0.6.8

- **Token use per agent.** Pi, OMP, Droid, Codex and DeepSeek opened from the launcher reach the model through a local gateway that counts requests and tokens per agent. The session panel shows a row per agent, the new Usage dialog and `b70 usage` show today and all time, and the totals are saved in `client-usage.json`.
- **Codex and DeepSeek.** Codex opens with command-line overrides only, so `~/.codex` is not changed. DeepSeek (`dsh`) gets its own home folder and opens its web UI; `~/.dsh` is not changed. Both were checked on Qwen3.8-27B with llama.cpp, including a Codex shell tool call.
- **Agents open cleanly.** Each agent opens in a terminal titled with the agent and model, starts in your home folder, and keeps the terminal open after it exits. Its config is written just before it starts, a missing agent is named, and headless sessions get the exact command to run. Pi and OMP keep their tools when the engine can call tools, and the Qwen3.6-35B vLLM recipe now starts with a tool parser.
- **Model loads show progress.** A loading model shows the time so far and a bar against the median of its last 5 loads. A failed load shows the last 3 log lines.
- **Update with release notes.** The update button shows what is new, each install step, and errors in plain text, then restarts with the window open. Running models keep running.
- **CLI fixes.** `b70 list` and `b70 launch` use the validated context like the app; `b70 agent` and `b70 usage` are new; `stop`, `status`, `download --dry-run` and `recipes-update --check` were fixed or added. See `docs/cli.md`.
- **The app stays up for your agents.** Closing the window quits at once when no model runs. While a model runs, the background service stays up so open agents keep working, and quits a minute after the last model stops.
- **Clean model names.** llama.cpp recipes start with `--alias`, so agents see `Qwen3.8-27B-UD-Q4_K_M` instead of the file path.

## What is new in 0.6.7

- **SC5 190K+ context tested with profile-validated dispatch.** Single-request inference context for Qwen3.8-27B SC5 is configured to 196,608 tokens (tested to 196,438 occupied tokens on exact retrieval and multi-turn @ gmu 0.94 with 1,069 MiB free VRAM; observation class, single-client capacity scope). The 131K alternate (131,072 @ gmu 0.90) provides the safe high-reserve operating cell with 2,327 MiB free VRAM (>=2 GiB recommendation margin). Profile-validated dispatch automatically selects gmu 0.90 when context is <= 131,072 and gmu 0.94 for >131,072, suppressing low-headroom warnings only when running in the high-reserve cell.

## What is new in 0.6.6
- **The app window stays open.** Opening the launcher while it was already running closed the new window about 3 seconds later. The window helper stopped waiting for the window after 3 seconds, so the parent process exited and took the window with it. It now waits until you close the window. Closing the window of a fresh start now also stops the daemon as intended; running engines keep running.
- **Models grouped by company, then family.** The library lists each model once under its company (Qwen · Alibaba, NVIDIA, Meta, Community) and family (Qwen3.8, Qwen3.6, Nemotron 3.5…). Company groups collapse and remember their state. Each row shows one status: Running, On disk, Download or Held.
- **Engine switch in the workspace.** The engines for a model (EXL3, llama.cpp, vLLM, OpenVINO) sit in one row of buttons with their quant and status; arrow keys move between them. Picking a model opens the engine you used last, then a running one, then the recommended one if it is on disk.
- **Download instead of a dead end.** A recipe with a pinned download no longer shows "Incompatible" just because a related file in another format is on disk. It offers the download and names the file it found.
- **Less repeated text.** Context values appear once, as preset buttons; the current one is highlighted, and a note appears only above the validated value. Dropdowns and number fields use the dark theme in the native window.
- **SC5 190K+ tested context.** `qwen38-27b-sc5` features a tested 190K+ inference profile (196,438 occupied tokens verified on exact retrieval and multi-turn; 196,608 configured context @ gmu 0.94, 1,069 MiB free VRAM) alongside the 131K safe high-reserve alternate (2,327 MiB free @ gmu 0.90) and a 206,000 engine pool budget ceiling. Profile-validated builder dispatch selects the appropriate memory utilization without silent clamps.
## What is new in 0.6.5

- **SC5 131K validated context safe default.** `qwen38-27b-sc5` default context is now 131,072 tokens (safe default verified with 130,872 occupied tokens and 2,327 MiB free VRAM at gmu 0.90). Engine pool budget ceiling is set to 168,000 with clear unverified budget labeling.
- **EXL3 builder memory retention.** `build_exl3` retains `gmu 0.90` for the 20.09 GiB SC5 footprint even at long context to protect the $\ge 2\text{ GiB}$ free VRAM margin, while plain 4bpw continues to use `0.94` at $\ge 128\text{K}$.

## What is new in 0.6.4

- **Quieter, uniform interface.** Switched to a restrained neutral dark palette with a single action accent, eliminating rainbow engine colors and multi-colored tag pills.
- **Provider grouping.** Models in the library and search are grouped by upstream creator (`Qwen / Alibaba`, `NVIDIA`, `Meta`, `Community`), with provider icons and indexed search terms.
- **Reduced visible prose.** Long descriptions and documentation prose are organized inside the collapsible Recipe details, keeping the visible workspace focused on exact, accessible technical values.
- **Native window reopen.** Reopening an existing daemon now uses the native WebKit window without falling back to a browser or interrupting running engines.
## What is new in 0.6.3

- **SC5 image moved to its own repo.** `qwen38-27b-sc5` pins `ghcr.io/sergiiob/exl3xpu-mixedk:20261014`: the same layers as `20261013`, with labels that link the new source repo [SergiioB/exl3xpu-mixedk](https://github.com/SergiioB/exl3xpu-mixedk).
## What is new in 0.6.2

- **Custom EXL3 folders pick the right image.** `b70 launch --path <folder> -e exl3` reads the bit widths in `quantization_config.json`. Folders with 2, 3, 5 or 7-bit tensors (turboderp's SC quants) now use the mixed-K image; before, they got the stock image and failed to load.

## What is new in 0.6.1

- **Install update in one click.** The update banner has an **Install update** button. The launcher downloads the archive listed in `version.json`, checks its SHA256, runs the rootless installer, then offers **Restart now**. Running servers keep running. A launcher started from a source checkout refuses and shows the `get.sh` command instead.
- **Links open in your browser.** In the app window, links to other sites (xecores.com, model cards, dossiers) open in the default browser. Before, links that open a new tab did nothing.
- **SC5 recipe uses the image built from public source.** `qwen38-27b-sc5` now pins `ghcr.io/sergiiob/exl3xpu-mixedk:20261013`, built from `SergiioB/exllamav3` branch `b70` at `244f57e` (now [SergiioB/exl3xpu-mixedk](https://github.com/SergiioB/exl3xpu-mixedk)). It passed the same 46 kernel checks, 6 exact-answer prompts and 3 long prompts, and decodes at the same speed as `20261012c`.
- **Moved builds still start.** Native llama.cpp builds load the libraries next to the binary even when the build folder has moved.
- **Desktop apps do not block a card.** ZCode, Antigravity, VS Code, Slack and other Electron apps that open the GPU are treated as desktop, not as a workload.
- **EXL3 daemon keeps its images.** It starts with the overlay2 store it already has, so images survive a moved data folder.

## What is new in 0.6.0

- **Package split.** The backend moved from the single `launcher.py` file into `b70launcher/`: `paths`, `locks`, `catalog`, `scan`, `hardware`, `downloads`, `builders/` (`common`, `ovms`, `vllm`, `llamacpp`, `exl3`), `runtime`, `telemetry`, `harness`, `exl3_stack`, and `http_api`. `launcher.py` and `cli.py` are entry points that call into the package.
- **Cards in use are named.** The preflight reads which processes hold each render node instead of guessing from VRAM use alone, so a card shows `In use` with the process that holds it; a card running a launcher-owned server also counts as busy, and the fallback VRAM check stays as a last resort.
- **One engine per card, and only that card.** A launch is refused when another tracked server already holds one of the cards it asks for. Containers now receive only the selected card's device nodes and by-path links, so an engine on GPU 1 no longer opens GPU 0. Recipes sized for two cards refuse a single-card selection.
- **EXL3 recipes answer under the advertised name.** The served model name matches what the launcher gives clients, and the qwen3 reasoning and tool-call parsers are on, so thinking text lands in `reasoning` instead of the answer.
- **No surprise image pulls.** A launch whose engine image is missing stops with the `docker pull` command instead of starting a multi-GB download.
- **Context defaults to the tested value.** The recipe's checked context is the default; a larger limit in the model's `config.json` no longer raises it.
- **Stops, logs, and errors.** Stop runs `docker stop` and then `docker rm` instead of one forced removal; log following asks for new bytes from a byte offset instead of re-reading the tail; an engine that answers the test prompt with an HTTP error is read and closed instead of left hanging.
- **No unverified downloads.** A download cannot start when the remote file size is unknown, and free space is checked on every destination disk; the UI is opened through a one-time nonce link instead of a `?token=` URL.
- **Clearer status.** The test prompt reports the answer and the reasoning text separately and fails when the model returned reasoning only; a recipe blocked from launching shows "Launch blocked"; hardware chips carry one short line and the detail sits inside Advanced.

## What is new in 0.5.3

- **EXL3 servers no longer show as exited.** Container status is now read from the docker daemon that started the container. EXL3 recipes run on an isolated daemon, so 0.5.2 and earlier reported `exited (0)` while the engine was serving.
- Checked live on one B70: the SC5 recipe launched from the published image, answered 6/6 exact-answer canaries and 3/3 long prompts (~8.2K tokens), and passed a 4-turn prefix-cache check up to 15.6K tokens.

## What is new in 0.5.2

- **Qwen3.8-27B SC5 recipe (quality pick).** turboderp's mixed-bit `SC_5.00bpw_H6` EXL3 branch (K 4-7) served on one B70 by `ghcr.io/sergiiob/exl3xpu-mixedk` (0xSero's exl3xpu 0.1.0 plus the mixed-K patches in [SergiioB/exl3xpu-mixedk](https://github.com/SergiioB/exl3xpu-mixedk)). Matched A/B against plain 4.00bpw (n=5 per arm, recipe sampling, MTP3, C1, 230 W): 0.88-0.89x decode speed for lower KL divergence. Prompts up to 8,162 tokens were checked; `ctx_safe` is 16,384.
- **Sibling branches stay apart.** `download.dest` names the snapshot directory and `download.exclude` keeps a recipe from detecting a sibling branch of the same repo, so the plain 4.00bpw and SC5 downloads never share a folder and the stock image is never pointed at mixed-bit weights.
- The SC5 recipe needs launcher 0.5.2: earlier versions cannot take its image over the update channel.

## What is new in 0.5.1

- **Runtime refresh.** All engine images moved to current upstream pins, digest-verified against their registries: `vllm/vllm-openai-xpu:v0.31.0` (DFlash is now a native speculative method), `openvino/model_server:2026.4.1-gpu`, `llama.cpp server-intel-b11429`, `intel/llm-scaler-vllm:0.26.0-b2`, `exl3xpu:0.1.0` (unchanged — already latest).
- **Nemotron DFlash recipe.** New `vllm-dflash` engine path: mounts the grouped-topk router patch and the SSU B8/W4 tuning profiles, auto-detects the DFlash draft directory under scan roots, and falls back to plain serving with a warning when the draft is absent. `--no-mtp` disables speculation everywhere now.
- **Launch correctness.** Single-GPU overrides no longer emit dual-card tensor splits or draft devices on `SYCL1`; invalid `--kv` values warn instead of silently switching to `q8_0`; duplicated `--language-model-only` flags are gone; out-of-range `--port`/`--slots`/`--ctx` fail fast.
- **Dry runs are pure.** `--dry-run` no longer creates running entries or log files, and it warns when the requested port is already occupied.
- **CLI polish.** JSON mode emits machine-readable error envelopes; `--no-color` and piped output stay ANSI-free; `open` validates ports and reports `opened` honestly in `--json`; `-V/--version` and `--json` work in any position; the spinner animates on its own thread and wraps blocking API calls.

## What is new in 0.5.0

- **Headless CLI (`b70`).** Every recipe the windowed app can launch now also launches from `b70`, a stdlib-only companion command installed beside `b70-launcher` (`~/.local/bin/b70`). It drives the same localhost daemon — identical recipe builders, identical safety rails — so headless hosts and SSH sessions get the full catalog without a display or WebKitGTK. `b70 list`/`show`/`scan`/`doctor` cover discovery and preflight; `b70 launch` waits on the same `/v1/models` readiness probe the UI uses and prints the endpoint, export line, and follow-up commands; `status`/`monitor`/`logs -f`/`test`/`env`/`stop`/`open`/`download`/`serve`/`down` cover the rest of the lifecycle. Global flags (`--json`, `--api`, `--token`, `--no-color`, `-q`, `--no-autostart`) work before or after the subcommand; exit codes are `0`/`1`/`2`/`3`/`130`. Full reference: [`docs/cli.md`](docs/cli.md).
- **Dual-GPU recipes from the CLI.** `--gpus 0,1` (or `both`) flows through to tensor-parallel and dual-device recipes; recipes that declare `gpus`/`tp` get both cards by default instead of a phantom single-device tensor split.
- **Piped-safe output.** `b70 monitor` prints one snapshot when stdout is not a TTY (`-f` keeps streaming), followed logs flush per line, and `b70 ... | head` exits cleanly instead of stalling.
- **Clean shutdown polling.** `b70 down` treats a daemon closing its socket mid-shutdown as "gone" instead of dumping a traceback.

## What is new in 0.4.8

- **Security hardening.** The session token is no longer embedded in an unauthenticated `GET /` response: it ships in `~/.local/state/b70-launcher/token` (mode 0600), reaches the window once via a `?token=` URL that is immediately swapped for a session cookie, and every GET endpoint now requires it (POSTs still require the `X-Launcher-Token` header). Remote recipe updates can no longer overwrite executable fields (`image`, `llama_bin`, `docker_sock`, `fixed_flags`, paths): overlays are allow-listed to metadata/tuning fields, model IDs and engine names are validated, and manifest URLs are restricted to HTTPS or loopback. Harness commands and generated YAML now quote/validate model names, recipe-supplied environment variables cannot set `LD_*`, `PATH`, `HOME`, `PYTHON*` and similar startup hooks, and state files are written atomically with tighter permissions.
- **Health checks off the lock.** Engine `/v1/models` probes no longer run while holding the global state lock, so a stalled engine cannot freeze Stop, logs, or state polling.
- **Lower idle overhead.** Telemetry polling uses lightweight `/api/power` and `/api/servers` endpoints; `docker stats` only runs while a server is genuinely live, VRAM reads are cached, and the UI reschedules its timers instead of queuing requests. HTTP/1.1 keep-alive removes per-poll reconnects.
- **Accessibility pass.** Real buttons and radio groups for model/engine cards, roving tabindex with arrow-key navigation, modal dialogs with `aria-modal`, focus trapping and restore, live regions for toasts/status/output, and `prefers-reduced-motion` support.
- **GPU selector.** Advanced settings can target card 0, card 1, or both on dual-B70 systems (the backend `gpus` field is now actually sent).
- **Fixed `vllm-arext` on fresh installs.** The 0.4.7 archive omitted `patches/patch_champion_stack_overlay.py`; it is included now. llama.cpp container recipes moved to the published `server-intel` image (`server-sycl` no longer exists upstream).
- **Installer improvements.** Rootless, idempotent installer with prerequisite checks, PATH warning, hicolor icons, a matching `StartupWMClass`, an `uninstall.sh` (`--purge` also removes state), and deterministic release archives with a `--verify` mode.
- **Engine-aware KV cache options.** llama.cpp recipes offer the host-validated `q5_0/q4_1` asymmetric KV pair, plus `q8_0`, `q8_0/q4_1`, and `f16`.

## What is new in 0.4.7

- **Recipe update channel.** The launcher now checks `xecores.com/downloads/recipes-manifest.json` alongside the release check. When a published recipe revision is newer than your local one, the model card gets a badge and the launch step shows a one-click "Get updated recipe" notice — applied to your state directory, never to the installed `recipes.json`, and your own recipe overrides always win. Brand-new catalog models appear under "New in the catalog" with an Add action.
- **Custom artifacts work.** "Browse… / Set Custom Path" now actually drives the launch: the picked file or directory is sniffed (GGUF, OpenVINO IR, HF/exl3 tree), confined to your configured scan roots, matched to a compatible engine, and launched from a generic engine template — with a clear refusal if you pick the wrong engine.
- **Portable defaults.** Shipped settings use `~/models`, `~/Downloads`, and `~/.local/share/b70-exl3`. Machine-specific paths (scan roots, `llama_bin`, per-recipe binaries, EXL3 data root) live in `settings-override.json` under your state directory, so the same archive installs cleanly for any user.
- **Native llama.cpp improvements.** `llama_bin` supports `~`, Intel oneAPI runtime libraries are added to `LD_LIBRARY_PATH` automatically when a `llama-server` binary needs them, and every llama.cpp launch (native or container) gets `--flash-attn on`.
- **Native engines survive restarts.** A running `llama-server` is re-adopted on launcher start (shown as "running (adopted)") and Stop kills it by PID — closing the app no longer orphans a native engine from the UI.
- **Better failure visibility.** Endpoint health-check failures are logged once per server instead of being silently retried forever, and the update check reports why it failed.
- **Reasoning-model test output.** The quick inference test now shows `reasoning_content` when a model thinks without producing visible `content`, uses 512 max tokens, and notes when generation hit the cap.

## What is new in 0.4.4 - 0.4.6

- **EXL3 XPU engine.** A fourth recipe kind runs trellis-compressed EXL3 weights on an isolated dockerd (`/run/b70-exl3-docker.sock`, data root `~/.local/share/b70-exl3`, auto-started on launch — needs passwordless sudo). It is the only single-card route to the full 262K context.
- **Verified download help.** Recipes pinned to an approved repository show copyable `curl` / `hf download` commands plus sidecar files (`extra_files`, e.g. `mmproj`); broken hub exports are never offered.
- **Honest artifact status.** The model-file field now reports the real detected size (GiB) or "Not found on disk" — it no longer claims "Found on disk (180 GB)" unconditionally, and the launch summary matches.
- **Draft sidecars never satisfy a recipe.** DFlash/MTP draft GGUFs are excluded from same-family matching, so a 1 GB draft can no longer be detected as a 20 GB model.
- **Real sizes in model chips.** Placeholder artifact sizes were replaced with measured values, and catalog-questionable throughput claims were aligned to the published benchmark catalog.
- **Recommendation tracks the recipe.** The engine DEFAULT pill, "Recommended for" hint, and launch summary now follow each model's `recommended_engine`, and single-GPU systems stop seeing dual-card copy.
- **Empty states.** First run with zero detected artifacts and an empty model search both render guidance instead of blank lists.
- **Narrow layouts.** Below ~1100 px the three steps stack vertically and the telemetry row wraps; Escape closes every modal.

Inspect local Arc Pro B70 hardware, find cookbook model artifacts, review the exact engine command, and optionally launch an inference server. This is a local desktop UI backed by Python stdlib; it does **not** bundle an engine, model weights, Docker, drivers, or a browser.

B70 Launcher is open source under the [MIT License](LICENSE); the repository lives at [github.com/SergiioB/b70-launcher](https://github.com/SergiioB/b70-launcher). Third-party engine and vendor names/logos shown in the UI remain trademarks of their respective owners. At startup the launcher contacts xecores.com once for the release check and the recipe manifest; the UI itself makes no other network requests until the user selects a model download, applies a recipe update, or a launched engine pulls its configured image/model. Verify the release manifest and checksum before sharing.

## Start a server

1. Choose a model. One is preselected once the scan lands; type in **Search models** (matches name, architecture, blurb, and chips) and tick **On disk** to keep only detected artifacts. **Model folders** edits the scan roots and the download folder (`Save folders` writes them through `POST /api/settings`), and **Browse detected files** lists what the scan found under those roots.
2. Check the engine and the run facts (model on disk or not, context tokens, selected GPU). Open **Advanced** only for recipe defaults: context tokens, server port, KV cache precision, prefix cache (`b70 launch ... --cache off` disables reuse; correctness must be checked on the selected recipe, including cache hits), GPUs (free, accessible B70s only), default client, and client-config sync. **Recipe details** holds the recipe note, the throughput note, the image or native binary in use, and the plan warnings.
3. Press the primary button; its label says what it will do — **Review download** (confirm destination and free space, or change the folder), **Choose model file**, **Review setup**, **Launch held** (operator hold), **Launch blocked** (plan error), **No free GPU**, **Launch on GPU 0**, or **Downloading files** / **Loading model** while work is in flight. Once the engine answers, the button becomes **Open in Pi** (or **Copy endpoint** when no client is selected); **Stop** (or **Cancel launch** while starting), **Test**, and **Logs** sit on the server row, and the log dialog follows byte offsets as the engine writes.

**Preview command** and **Apply recipe update** live under **Recipe details**. The preview prints the resolved command and its warnings without starting anything. Configured scan roots are not listed in the run panel — edit them through **Model folders** or `settings-override.json` (below).

## Headless CLI (`b70`)

Every recipe the windowed app can launch also launches from `b70`, a stdlib-only CLI installed beside it (`~/.local/bin/b70`). It drives the same localhost daemon — no display, no WebKit, fully scriptable on headless hosts and over SSH:

```sh
b70 list                          # models by family: status, context, engines (✓ = on disk), why
b70 launch qwen36-35b -e vllm     # launch + wait for the endpoint (or --dry-run / --no-wait)
b70 launch ./model.gguf           # any artifact under a scan root
b70 status · b70 monitor          # GPUs, engines, tok/s
b70 test · b70 logs -f · b70 stop # prompt, tail, teardown
b70 open                          # UI URL (+ SSH tunnel hint when headless)
```

`--json` on every command, fuzzy model/server selectors, an interactive picker on a TTY (`b70 launch` bare), daemon auto-start, clean exit codes, and flag-for-flag coverage of the recipe API (`--ctx --port --slots --kv --gpus --power --mtp --native --docker --extra -E`). Full reference: [`docs/cli.md`](docs/cli.md).

## Strata: Qwen3.8-Flash-Next IQ3_XXS on two cards

The `qwen38-flashnext-strata` recipe runs [Strata](https://github.com/Niko1221/Strata)'s server and SYCL engine on two B70s with expert parallel: every expert of ISTA-DASLab's GSQ-RCO IQ3_XXS in the two cards' VRAM, MTP drafting, two 200K-context slots. The launcher does not build or ship Strata; it starts your build, in your image, with the files Strata's setup wrote. Once:

1. Clone the branch that has expert parallel (upstream Strata plus the unmerged PRs #1798 and #2205, extra code behind default-off `STRATA_*` settings):
   `git clone -b b70-night-20261016 https://github.com/hotschmoe/Strata ~/Strata && cd ~/Strata`
2. Build the image and the engine as Strata's `docs/INTEL.md` ("How to build it") says: `docker build -t strata-sycl-dev sycl/tools`, then the `AOT=bmg-g31` build into `build-sycl-aot/strata`.
3. Give the server (which runs in the image) its Python packages, with the image's Python:
   `docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/strata" strata-sycl-dev "cd /strata && python3 -m venv .venv-sycl && .venv-sycl/bin/pip install --no-cache-dir jinja2==3.1.6 markupsafe==3.0.3 regex==2026.9.10"`
4. Get the two GGUF shards (~76 GB) into `~/Strata-data/models/IQ3_XXS/`: set the launcher's download folder (**Model folders**) to `~/Strata-data/models` and download the recipe, or let Strata's setup download them and add that folder to the model folders.
5. Run Strata's setup once (host Python 3.10+) for the pack and the MTP draft layer (it fetches ~5 GB of the original checkpoint's MTP tensors): `./setup.sh --backend sycl --model IQ3_XXS --draft-vocab en --vision no --yes --no-start`. It writes `~/Strata-data/packs/iq3_xxs` and `~/Strata-data/mtp/rt`.
6. Tell the launcher where the checkout is, in `settings-override.json`: `{"strata_root": "/home/<you>/Strata"}` (add `"strata_data"` when the data folder is not `Strata-data` next to the checkout).

A dry run (`b70 launch qwen38-flashnext-strata --dry-run`) lists anything still missing; a real launch is refused until it is all there. The recipe's speed numbers are the submitter's, measured on one box (see Recipe notes).

On Windows the launcher can't run Strata, but the engine itself can run natively: [docs/strata-windows.md](docs/strata-windows.md) has patches for this branch, a tuned IQ3_S config (~99 tok/s on two B70s) and the pitfalls (int8 KV needs a JIT build with oneAPI 2026.0; `--ple-io mmap` instead of `direct`).

## XeStrata: engine location setting

The XeStrata recipes (`qwen38-flashnext`, `qwen38-flashnext-iq3s`, engine `xestrata`) run a native
XeStrata server from your own checkout. The recipes are portable — no machine
paths ship in the catalog. Point the launcher at your checkout in
`settings-override.json`:

```json
{"xestrata_root": "/home/<you>/xestrata"}
```

It expects the checkout's `.venv/bin/python`, `serve/server.py` (recipe fields
`py_exe` / `server_script` override these, relative to the root), and the user
config under `~/.config/xestrata/` (recipe field `config_file`). The GGUF is
found through the model folders like every recipe — a host that keeps it
outside them pins `model_path` with `recipe_overrides`. A dry run
(`b70 launch qwen38-flashnext -e xestrata --dry-run`) names anything missing.

## What is new in 0.4.0

- **Native app window.** The UI opens in a standalone WebKitGTK window (`webwindow.py`, spawned with the system `python3`) instead of a Chromium tab. Closing the window quits the app cleanly: downloads are cancelled and per-session token usage is stored. `--browser` and `--no-open` keep the old behavior; without `python3-gi` the launcher falls back to a browser app window automatically.
- **Instant first paint.** The server binds and the window opens before any filesystem scan; the model scan runs in the background (depth-limited, time-budgeted `os.scandir` walk) and detection chips update when it lands. Scan roots are portable defaults from `settings.json`, overridable per machine via `settings-override.json` in the state directory or `POST /api/settings` — never written back to the install.
- **Real token accounting.** While an engine runs, the launcher polls the engine's own Prometheus `/metrics` on its API port (`vllm:prompt_tokens_total` / `vllm:generation_tokens_total`, `llamacpp:prompt_tokens_total` / `llamacpp:tokens_predicted_total` — llama.cpp is now launched with `--metrics`), with engine-log parsing as a fallback. The running panel shows prompt tokens, completion tokens, output tok/s, engine cpu/mem, per-card live watts (xe hwmon energy counters) and VRAM.
- **Usage stored on exit.** Session records (model, engine, port, started/ended, prompt/completion tokens, requests, peak tok/s) are appended to `~/.local/state/b70-launcher/usage-history.json` when a server stops and when the app exits. `GET /api/usage` returns lifetime totals plus the last 50 sessions; the current UI does not render them.
- **Engines survive app restarts.** Tracked containers are re-adopted on startup (`servers-state.json` + `docker inspect`), so closing the launcher no longer orphans a running engine from the UI. Container status comes from Docker itself, not the short-lived `docker run -d` client process.
- **Hardware-aware default.** The preflight builds a profile (B70 count, per-card VRAM, power cap) and pre-selects the best default model + engine for the detected hardware, with the reason shown in the UI.

## Storage manager: free disk space

Click **Storage** in the header, or run `b70 storage`, to see free space on every disk and then every model, unfinished download and pinned engine image with its exact size, the recipes that use it and when you last launched it. Items are grouped by disk; sort by size, name, last launch or kind, or type in the search box. **Select suggested** first lists exactly what it would select and the total, so nothing is chosen silently.

- **Delete by id, never by path.** `b70 rm <id>` and the dialog refuse an item a running server, a running download or a container uses, anything outside your scan roots, symlinks, and Docker images no recipe pins. Images are removed without `--force`.
- **Trash by default.** Models go to your desktop trash (same disk only; an item on another disk is deleted permanently and says so). `b70 rm --permanent` skips the trash. Long deletes run in the background, so the dialog and the API stay usable.
- **Scripting.** `b70 storage --json` has a documented shape; `b70 storage --sort size <filter>` narrows the table. Endpoints: `GET /api/storage`, `POST /api/storage/delete`, `POST /api/storage/refresh` and `GET /api/storage/jobs` (see `docs/api.md`).

## Speed and energy per request

Every request an agent sends through the launcher gateway is recorded with its time to first token, decode tokens per second after the first token, prefill rate and the energy the card drew (from the xe hwmon energy counter). The Usage dialog and `b70 usage` show the medians per model. The record is a ring of the newest 2000 requests in `request-log.jsonl` in the state directory. Energy is the whole card, so a second job on the same card inflates it.

## Uninstall

Run `sh ~/.local/share/b70-launcher/uninstall.sh`. It removes the app, the `b70` and `b70-launcher` commands, the menu entry and the icons. Your state (usage history, logs, settings overrides) is kept; add `--purge` to remove it too. Downloaded models in `~/models` are never touched; free them first with **Storage** or `b70 rm`.

## Install (current user only)

One command (downloads, verifies SHA256, extracts, installs):

```sh
curl -fsSL https://xecores.com/downloads/get.sh | sh
```

Or inspect-first, manually:

1. Verify the archive with the separately supplied SHA256 checksum: `sha256sum -c b70-launcher-0.6.38-linux-source.tar.gz.sha256`.
2. Extract it: `tar -xzf b70-launcher-0.6.38-linux-source.tar.gz`.
3. Inspect `launcher.py`, `cli.py`, `b70launcher/`, `webwindow.py`, `recipes.json`, `settings.json`, and `packaging/install.sh`; run `sh b70-launcher-0.6.29-linux-source/packaging/install.sh` if satisfied. Installer copies the inspectable source to `~/.local/share/b70-launcher`, adds `~/.local/bin/b70-launcher` and `~/.local/bin/b70`, and a desktop entry in `~/.local/share/applications` (XDG_DATA_HOME is honored for the app and entry). No root access or global system changes. Start from your application menu or run `~/.local/bin/b70-launcher`; headless use starts with `b70 list`.

Python 3.9+ is required for the UI; `python3-gi` with a WebKitGTK typelib (`gir1.2-webkit2-4.1`, `gir1.2-webkit2-4.0`, or GTK4 `webkit-6.0`) enables the native app window; without it the UI opens in your default browser. To actually launch a GPU engine, install a compatible Linux Intel GPU driver, accessible DRM render nodes, Docker daemon/CLI with Intel GPU support and permission to use it, adequate disk/VRAM, and a valid model artifact. Docker access is effectively root-equivalent; do not grant it to untrusted users. Docker is required by the launch preflight even for the native `llama_bin` path — no Docker CLI and accessible local socket, no launch. The UI shows render-node identification, per-card VRAM/power and basic blockers before launch. A preflight success does **not** certify an engine, quantization, context size, power budget, or card topology. No engine starts at installation or first opening. A missing engine image is never downloaded unasked: the launch stops and names the image; `b70 launch … --pull`, a yes to the CLI's question, or the app's confirm downloads the pinned digest (never another), shown as a `pulling image` state with Docker's progress and the free space on Docker's disk, and Stop / `b70 stop` cancels it; a failed download ends in one message with the fix. A locally built image (Strata) is not pulled: the launch stops with the `docker build` command instead. Every other way a launch can fail — Docker missing, not running or refusing the user, a port taken, a busy or missing card, an engine that stops while loading, a load that outlives the wait — ends the same way: a title, one plain sentence, and the next steps, identical in the CLI and the app. Containers see only the selected card(s). Some recipe images use mutable tags.

The installer does not overwrite system files but does replace an existing user-level B70 Launcher installation. Model downloads write into `~/models` or `~/models/ovms-repo`; inspect repository and model license before requesting them. Automatic download is limited to a fixed allow-list of recipe-pinned Hugging Face repositories (`HF_APPROVED_REPOS` in `b70launcher/downloads.py`) after an explicit in-app confirmation; other recipes require manual artifact acquisition. A pinned repository is **not** a content signature: upstream `main` may change, and equal-sized existing files are reused without cryptographic verification; mismatched/unknown existing artifacts are never overwritten automatically. Do not treat model weights as trusted code; some engines may execute model-defined custom code. No automatic power cap is applied and no generic power-cap command is supplied; identify a board-safe cap and exact GPU node yourself if needed.

## Support boundary

- **B70:** The UI and command templates target Arc Pro B70 on Linux. Recipes are model- and engine-specific; the listed Qwen3.8-27B INT4-OV (GDN8) OpenVINO IR has a validated single-card OVMS recipe. Do not infer support for other OpenVINO exports.
- **B50/B60/B65 and other Intel GPUs:** Not validated by this launcher. The preflight deliberately blocks real launches when it cannot identify accessible B70 render nodes; use dry-run to inspect commands. Do not infer compatibility from shared Intel branding.
- **Card count:** Recipes with an explicit multi-card topology run on that many identified, accessible B70 cards; the app blocks them when fewer are usable. On hosts with more than two cards any card combination can be chosen (up to 8 cards), but only one- and two-card recipes are shipped and only two-card setups have been run. Other recipes follow their own engine/device configuration; a dry run previews the exact command without launching it.
- **Windows:** Python source may open the UI, but GPU launch is intentionally blocked. WSL2/Docker passthrough is not validated; the Linux desktop archive/installer is not a Windows installer.

`settings.json` lists portable defaults; per-machine values live in `${XDG_STATE_HOME:-~/.local/state}/b70-launcher/settings-override.json` — `scan_dirs`, `models_dir`, `ovms_repo`, `llama_bin`, `exl3_data_root`, `strata_root`, `strata_data`, `xestrata_root`, `open_with`, `sync_clients`, `meter_clients`, `pcie_links`, `agent_dir`, and `recipe_overrides` (`{"<model_id>": {"<engine>": {field: value}}}`, re-applied over every recipe update). `POST /api/settings` writes `scan_dirs`, `models_dir`, `open_with`, `sync_clients`, `meter_clients`, and `pcie_links` (applied on the next scan, no restart); edit the file for the rest. The same state directory holds `servers-state.json` (engine re-adoption), `usage-history.json`, `client-usage.json` (tokens per agent), `recipes-remote.json` (applied recipe updates), `logs/` (newest 20 kept, plus `daemon.log` for CLI-started daemons), and the per-port API token `token-<port>` (mode 0600).

The launcher API binds `127.0.0.1:7570` (override with `--port`); launched engines publish on `127.0.0.1` only (default port 8000). Every request needs the per-port token — `POST /api/window` mints a one-time nonce URL that swaps itself for an `HttpOnly` cookie, and same-box scripts read `token-<port>` from the state directory; POSTs additionally need the `X-Launcher-Token` header plus Host/Origin checks. The one exception is the agent gateway under `/gw/` (see `docs/api.md`): it needs no token, refuses requests from web pages (any `Origin` header), and only forwards to a running engine — the same access the engine port already gives local processes. Do not expose the port through a proxy, and do not share a desktop session with untrusted users. Quit the UI by closing the window (or Ctrl-C when started in a terminal): usage is stored on exit and running engines stay alive and are re-adopted on the next start — use the app's Stop button to remove them. While an engine runs, closing the window leaves the background service up for the agents.

Launcher flags: `--port`, `--headless` (`--no-open` / `--cli`), `--browser` (also `B70_LAUNCHER_WINDOW=browser`), `--version`, `--stop`/`--down` to stop an active launcher on the UI port, and `--kill`/`--force` to replace an authenticated launcher on the UI port (a second instance otherwise opens the existing UI and prints stop/replace/status CLI hints). For scripted and headless operation prefer the `b70` CLI (`docs/cli.md`), which wraps this API including `serve`/`down` lifecycle. `B70_UPDATE_URL` overrides the update-check URL for testing — point it at a local `version.json` to exercise the release and recipe-update channel end to end. Endpoint and recipe references for contributors live in `docs/api.md` and `docs/recipe-format.md`.

## Repackage from checked-out sources

Run `python3 packaging/release.py` only when cutting a new version; it overwrites the archive and checksum for its configured version. The source bundle excludes the old PyInstaller `dist/` binary: that ELF uses glibc and bundled Python shared libraries and has no demonstrated portable runtime/ABI support. Its presence in the working tree is not a release. The release is inspectable source, not self-contained executable; Python and runtime dependencies above remain prerequisites.
