# Running OpenRSI-AI-Infra-Bench

[Overview](../README.md) · [How it works](how-it-works.md) · [Evaluation](evaluation.md) · **Running guide** · [Upstream results](upstream-results.md) · [24h results](../results/README.md)

**Jump to:** [1. Requirements](#1-host-requirements--integrity-check) · [2. Install](#2-install-rsi-harness) · [3. Oracle check](#3-validate-with-oracle) · [4. Recalibrate B₀](#4-optional-recalibrating-reference-b_0-for-custom-gpu-skus) · [5. Agent commands](#5-run-a-coding-agent) · [6. Inspect logs](#6-inspect-logs) · [7. Troubleshooting](#7-troubleshooting)

Every directory under [`tasks/`](../tasks/) is a standalone Harbor 1.4 package (`task.toml`, `instruction.md`, `README.md`, `environment/`, `tests/`, and `solution/solve.sh`) that runs natively with [RSI-Harness](https://github.com/OpenRSI-Foundation/OpenRSI-Index/tree/main/RSI-Harness)—no external launcher wrappers or manual snapshot scripts are needed.

<a id="1-host-requirements--integrity-check"></a>

## 1. Host Requirements & Integrity Check

- **OS & Runtime:** Linux, Docker Engine 26+ with daemon access, NVIDIA drivers + NVIDIA Container Toolkit, Git, [`uv`](https://docs.astral.sh/uv/getting-started/installation/), and Python 3.12+.
- **Compute per run:** 1 exclusive NVIDIA GPU (**H100 80GB HBM3** used for reference B₀; 80 GB+ VRAM recommended), 16 idle physical (non-SMT) CPU cores on the GPU's NUMA node, 128 GiB host RAM, and ~200 GiB free SSD storage. The video task `minimax-h3-video` needs 2 such GPUs, 32 CPUs, 256 GiB host RAM, and ~300 GiB of storage; `wan22-video` needs 4 such GPUs, 64 CPUs, 512 GiB host RAM, and ~300 GiB of storage.
- **Network:** Model weights and SeedTTS evaluation splits are downloaded and SHA-256-verified during `docker build`; both Work and Judge containers execute offline (`allow_internet = false`).

Clone the repository and verify all 10 task manifests, file modes, and Python/JSON/TOML/shell syntax locally (CPU-only, `< 1s`):

```bash
git clone https://github.com/OpenRSI-Foundation/OpenRSI-AI-Infra-Bench.git
cd OpenRSI-AI-Infra-Bench
python3 -B scripts/verify.py
```

Expected output:

```text
PASS: 10 task packages; 254 files match the source snapshot.
Checked hashes, executable modes, and Python/JSON/TOML/shell syntax. No GPU evaluation performed.
```

<a id="2-install-rsi-harness"></a>

## 2. Install RSI-Harness

The [README Quick start](../README.md#quick-start) provides a prompt for a coding agent to handle setup and execution. To install RSI-Harness manually, use [`OpenRSI-Index`](https://github.com/OpenRSI-Foundation/OpenRSI-Index):

```bash
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/OpenRSI-Foundation/OpenRSI-Index.git vendor/OpenRSI-Index
git -C vendor/OpenRSI-Index sparse-checkout set RSI-Harness
uv tool install --python 3.12 ./vendor/OpenRSI-Index/RSI-Harness
```

<a id="3-validate-with-oracle"></a>

## 3. Validate with `--agent oracle`

Before starting a 24-hour optimization run, validate image build, GPU/NUMA isolation, and evaluation health with `--agent oracle` (no LLM API key required). Both TTS and ASR tasks restore the unmodified baseline source, run all 3 scored repetitions per mode, check every quality/latency/streaming guard, and emit `reward = 1.0`:

```bash
# Validate a TTS dual-mode task
rsi-harness run tasks/cosyvoice3-dual-mode --agent oracle --gpus 0

# Validate an ASR dual-mode task
rsi-harness run tasks/qwen3-asr-1.7b-dual-mode --agent oracle --gpus 0
```

### Automatic CPU / NUMA Isolation

When `RSI_TTS_CPU_LANES` (TTS) or `RSI_ASR_CPU_LANES` (ASR) is unset, the Judge automatically queries `/sys/bus/pci/devices` and `/proc/stat` to bind **16 distinct non-SMT physical CPU cores** on the assigned GPU's NUMA node (preferring idle cores) while enforcing `peak_foreign_cores <= 2.0`. On shared multi-GPU hosts, you can pin explicit physical core IDs if desired:

```bash
# Optional manual core pinning examples
export RSI_TTS_CPU_LANES='[[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]]'
export RSI_ASR_CPU_LANES='0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15'
```

<a id="4-optional-recalibrating-reference-b_0-for-custom-gpu-skus"></a>

## 4. Optional: Recalibrating Reference B₀ for Custom GPU SKUs

Each task ships pre-calibrated reference **B₀** metrics in `tests/baseline.json` measured on **NVIDIA H100 80GB HBM3** (see [Evaluation](evaluation.md#per-task-reference-b0) or each task's `README.md`).

- `--agent oracle` succeeds (`reward = 1.0`) out of the box on any compatible GPU because SHA-256-verified unmodified source bypasses cross-SKU throughput-ratio drift while still enforcing all quality, streaming, and contention gates.
- When running an **optimization agent** on a different GPU SKU (for example PCIe H100 NVL, H200, A100, or B200), measure a fresh 3-repetition **B₀** on that exact GPU once and pass `RSI_BASELINE_JSON` so speedups are measured against your hardware's true baseline:

```bash
TASK_SLUG="cosyvoice3-dual-mode"   # any of the 8 speech task slugs under tasks/
TASK_DIR="$PWD/tasks/$TASK_SLUG"
IMAGE_TAG="openrsi-${TASK_SLUG}:calib"

# 1. Build the task image (reuses cached layers if --agent oracle already ran)
docker build -t "$IMAGE_TAG" "$TASK_DIR/environment"

# 2. Measure 3-repetition B0 offline (TTS uses /opt/sglang/bin/python3; ASR uses /opt/asr-venv/bin/python)
PY_BIN="/opt/sglang/bin/python3"   # set to /opt/asr-venv/bin/python for *-asr-* or moss-transcribe-*
docker run --rm --gpus '"device=0"' --ipc=host --network=none \
  -v "$TASK_DIR/tests:/tests:ro" \
  "$IMAGE_TAG" \
  "$PY_BIN" -I -B /tests/calibrate.py | tee calibration.log

# 3. Export RSI_BASELINE_JSON for subsequent rsi-harness runs on this GPU
export RSI_BASELINE_JSON="$(sed -n 's/^RSI_BASELINE_JSON=//p' calibration.log)"
```

<a id="5-run-a-coding-agent"></a>

## 5. Run a Coding Agent

After [installing RSI-Harness](#2-install-rsi-harness) and configuring credentials for your chosen agent (`--agent-auth local` reuses a host CLI login where supported, or pass `RSI_AGENT_API_KEY` / provider env vars as required by `RSI-Harness`), set `TASK_SLUG` to any of the 8 tasks and launch a **24-hour** (`86400` s in `task.toml`) run on **GPU 0**:

- **TTS tasks:** `cosyvoice3-dual-mode`, `moss-tts-v1.5-dual-mode`, `fish-s2-pro-dual-mode`, `qwen3-tts-0.6b-dual-mode`, `qwen3-tts-1.7b-dual-mode`
- **ASR tasks:** `qwen3-asr-1.7b-dual-mode`, `whisper-large-v3-dual-mode`, `moss-transcribe-diarize-dual-mode`

Change `--gpus 0` to select another GPU; each concurrent run needs an exclusive GPU. For GPU types other than the reference H100 80GB HBM3, [calibrate the initial baseline and set `RSI_BASELINE_JSON`](#4-optional-recalibrating-reference-b_0-for-custom-gpu-skus) before launching.

```bash
TASK_SLUG="cosyvoice3-dual-mode"

# Antigravity (Gemini 4 Carbon, high)
rsi-harness run "tasks/$TASK_SLUG" --agent antigravity --model gemini-4-carbon-high --reasoning-effort high --agent-auth local --gpus 0

# Kimi Code (Kimi K3.1 Pro, max)
rsi-harness run "tasks/$TASK_SLUG" --agent kimi-code --model kimi-k3.1-pro-m17 --reasoning-effort max --gpus 0

# Claude Code (Claude Opus 5.5, max)
rsi-harness run "tasks/$TASK_SLUG" --agent claude-code --model claude-opus-5-5 --reasoning-effort max --agent-auth local --gpus 0

# DeepSeek Harness (DeepSeek V4.1 Flash, max)
rsi-harness run "tasks/$TASK_SLUG" --agent dsh --model deepseek-v4.1-flash-m17 --reasoning-effort max --gpus 0

# ZCode (GLM-5.3, max)
rsi-harness run "tasks/$TASK_SLUG" --agent zcode --model glm-5.3 --reasoning-effort max --gpus 0

# Codex (GPT-6 Astra, xhigh)
rsi-harness run "tasks/$TASK_SLUG" --agent codex --model gpt-6-astra --reasoning-effort xhigh --agent-auth local --gpus 0
```

<a id="6-inspect-logs"></a>

## 6. Inspect Local Runs & Public Trajectories

`rsi-harness` writes run artifacts under `logs/runs/<run-id>/`:

- `started_at`, `evolve_state.json`, and `final_result.json` — timestamps, round-by-round scores, and best verified submission.
- `submissions/agent-N/report.json` and `test_output.txt` — detailed per-repetition throughput, latency / TTFA / TTFT P95, WER / CER, streaming continuity metrics, and gate verdicts.

Launch the local web viewer to inspect trajectories interactively:

```bash
rsi-harness visualize   # opens http://127.0.0.1:8000
```

To inspect or download the **48 published single-agent runs across 6 coding agents**:

- **24-hour aligned benchmark results & audit:** [`results/README.md`](../results/README.md) · [`results/24h-audit.json`](../results/24h-audit.json)
- **Full-run records & interactive Logs Viewer links:** [`results/archive.md`](../results/archive.md) · [AI Infra Bench Logs](https://index.openrsi.foundation/logs/ai-infra-bench/)
- **Raw uncompressed files on Hugging Face** (pinned benchmark snapshot `14a97d353143`):

```bash
hf download OpenRSI-Foundation/OpenRSI-AI-Infra-Bench-Logs --repo-type dataset \
  --revision 14a97d3531436beb61476af18554529bc828dd22 \
  --include "cosyvoice3-dual-mode/*" \
  --local-dir OpenRSI-AI-Infra-Bench-Logs
```

<a id="7-troubleshooting"></a>

## 7. Troubleshooting & Common Pitfalls

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| Judge rejects with residual GPU memory (`> 0 MiB`) | Another job or stale Work-container process holds VRAM on the target GPU | Run `nvidia-smi` on the assigned GPU, terminate lingering processes, and ensure each concurrent `rsi-harness` run gets an exclusive `--gpus <id>` |
| Judge invalidates run with `peak_foreign_cores > 2.0` | Background host jobs or overlapping runs are sharing the GPU's NUMA node | Stop competing CPU workloads or pin 16 dedicated idle physical cores via `RSI_TTS_CPU_LANES` / `RSI_ASR_CPU_LANES` |
| `--agent oracle` passes, but agent scores look skewed on a non-H100 GPU | Default `tests/baseline.json` targets H100 80GB HBM3 | Run [Section 4 calibration](#4-optional-recalibrating-reference-b_0-for-custom-gpu-skus) once on your GPU and export `RSI_BASELINE_JSON` before launching |
| Docker build or runtime fails with CUDA / shared-memory errors | Missing NVIDIA Container Toolkit or small `/dev/shm` | Verify `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi` succeeds, and pass `--ipc=host` for manual container runs |
| `--agent-auth local` fails to authenticate | Host Codex or Claude Code CLI is not signed in | Log into your chosen CLI on the host first (or configure the provider credentials expected by `rsi-harness`) before launching a 24-hour run |
