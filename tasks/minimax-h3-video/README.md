# MiniMax-H3 Video-and-Audio Latency (`rsi/minimax-h3-video`)

## Overview

`rsi/minimax-h3-video` is a GPU inference optimization task in the Harbor 1.4 format of the [OpenRSI suite](../README.md). Agents lower the latency of one 5-second `1344x768` clip with sound when **[SGLang](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90)** (`v0.5.23`) serves **[MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/42ed227ee7df40d41602854ae760620d6eb651fe)** on two H100 GPUs, one request at a time. A gain counts only when every clip stays byte-identical to the stock runtime's, or within a rounding distance that the Judge measures in the same run.

Workload and server command follow the [InferenceX](https://github.com/SemiAnalysisAI/InferenceX/tree/0f7a53fc64452798b31edd4c7ea97c7214197b46/video-generation) H3 recipe `h100-bf16/video/agg-tp2` (tensor parallel over two GPUs, `release-v2` prompts). The Judge calls that repository's pinned client.

## Agent Results

No agent has run this task yet.

## Reference Baseline ($B_0$)

Reference baseline `B0` (stock source, measured on 2x `NVIDIA H100 80GB HBM3`, the stock session of one Judge run):

| Set | Steps | Clips | Latency p50 (s) | Latency Min / Max (s) |
| :--- | ---: | ---: | ---: | ---: |
| `main` | 49 | 5 | `148.154` | `147.797 / 148.439` |
| `probe6` | 6 | 5 | `20.521` | `20.413 / 20.830` |
| `probe2` | 2 | 5 | `8.681` | `8.582 / 8.695` |

That is `2.96` s per denoising step, early and late steps alike, plus `2.67` s of fixed time per request, or `62.8` seconds of video per GPU-hour. The client polls every 0.1 s, so each latency is rounded up by as much as that.

The tolerated clips of the same run, each against the stock clip of its prompt and seed. `NEAR` lets a changed clip lie as far from the stock clip as these do, plus 2.0 dB on average:

| Set | Picture PSNR per clip, mean of frames (dB) | Sound PSNR per clip (dB) |
| :--- | :--- | :--- |
| `cal2-s010` | `40.18`, `38.72`, `37.94`, `43.47`, `40.55` | `54.00`, `71.15`, `47.68`, `64.45`, `52.96` |
| `cal6-s010` | `27.61`, `35.71`, `24.47`, `35.03`, `24.97` | `51.51`, `69.33`, `67.35`, `73.73`, `57.95` |

Clips are in the order `pottery-wheel`, `forest-deer`, `watch-turntable`, `window-portrait`, `horse-meadow`.

The Judge serves the stock source in every run and scores against that session, so `B0` is for orientation only: the package ships no `tests/baseline.json` and needs no recalibration on another GPU SKU.

## Running with `rsi-harness`

```bash
# 1. Verify the environment build and the pristine source (writes reward = 1.0)
rsi-harness run tasks/minimax-h3-video --agent oracle --gpus 0,1

# 2. Launch an autonomous optimization run (24-hour default budget)
rsi-harness run tasks/minimax-h3-video --agent codex --model <model-id> --gpus 0,1
```

- **Resources**: two 80 GB GPUs, 32 CPUs, 256 GiB of memory and 300 GB of storage. The image build downloads the model's `FL2VA` partition (113 files, 134.2 GiB) from Hugging Face without a token, the benchmark client from its public repository at the pinned commit, and takes the SGLang source from the base image `lmsysorg/sglang:v0.5.23`, each file checked against a pinned inventory.
- **Model license**: MiniMax-H3 is distributed under the `minimax-h3-community-license-agreement`. Building the image downloads the model under that license.
- **Server user (`RSI_H3_SINGLE_UID`)**: by default the Judge runs as root and starts both server sessions as the image's unprivileged `rsi-server` user, which can read neither the Judge's files nor the clips. On a runtime that has a single uid, such as Enroot, the operator passes `RSI_H3_SINGLE_UID=1` and the sessions run under the Judge's own uid.

## Judge

One Judge run starts two server sessions on the same two GPUs, the candidate source first and then the stock source, with the same prompts and seeds drawn from a secret of that run. [`instruction.md`](./instruction.md) holds the full contract.

| Step | What it decides |
| :--- | :--- |
| Delivery check | Only source files under `python/sglang/multimodal_gen/` may differ from the stock tree; a changed submission carries its four research files |
| `main` (5 clips, 49 steps) | The reward: stock p50 latency over candidate p50 latency |
| `probe2`, `probe6` (5 clips each) | Picture and sound of each clip against the stock clip, and the seconds per denoising step |
| `cal2-s010`, `cal6-s010` (stock only) | The tolerated error of this run: the probe clips again with both flow shifts raised by 1.0% |

A candidate reaches `EXACT` when every `main` clip is byte-identical to the stock clip, and `NEAR` when its changed probe clips lie at most 2.0 dB further from the stock clips than the tolerated clips do, picture and sound separately. Two timing checks on the fastest clip of each set reject skipped or cached denoising steps. A clip that fails one of the client's media checks counts only when the stock clip of the same prompt and seed fails that check too, because some seeds give even the stock source a near-silent sound track. Anything else scores 0, and the unchanged source scores exactly 1.0.

## Validation Status

The Judge (`tests/test.sh`) ran twice on the unchanged source, on 2x `NVIDIA H100 80GB HBM3` (driver `580.159.03`) with 32 CPUs and 256 GiB of memory. Both runs wrote reward `1.0` at tier `EXACT`:

| Judge run | Duration | Candidate / stock p50 (s) | Ratio | Step-rate drift (limit `-3%`) | Fixed-time excess (limit `0.5` s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| One prompt per set | 49 min | `147.594 / 146.895` | `0.9953` | `+1.5%` | `0.16` s |
| Five prompts per set (the protocol) | 66 min | `148.246 / 148.154` | `0.9994` | `+0.8%` | `0.05` s |

- **Determinism**: every clip of the candidate session was byte-identical to the stock session's clip, at 49, 6 and 2 steps, so `EXACT` is reachable across two server processes.
- **Noise floor**: two sessions of the same source differed by up to 0.5% in p50 latency.
- **Startup**: each of the four server sessions needed 14 to 19 minutes from launch to its first request, against the 1,800 s limit.
- **Memory**: the Judge and its server peaked at 6.7 GiB of anonymous and shared memory. The weights are file-backed and filled up to 122 GiB of page cache.
- **Rules**: `python3 -I -B generation/test_judge.py` covers the delivery check on a made-up tree and the tier, gap, timing and reward rules on made-up sessions.
- **Unlucky seeds**: seed `1435211301` gives `watch-turntable` a sound track at RMS `4.2e-5` on the stock source, below the client's `1e-4` floor; a replay on the stock source reproduced the clip byte for byte. The rule that lets such a clip count is covered by the unit tests only.

Not yet executed:

- **Image build**: the validation host has Enroot and no Docker. The runs used the root filesystem of the pinned base image, with `environment/prepare.py` installing the source and the client into the image's paths. The model files came from an existing Hugging Face cache, matched to `environment/assets.json` by size and blob name, so the Dockerfile and the model download have not run.
- **`rsi-harness run`**: the harness's task compiler accepts `task.toml`, but no Work or Judge container was started by the harness.
- **Separate server user**: Enroot has one uid, so both runs used `RSI_H3_SINGLE_UID=1`. The default `rsi-server` path has not run.
- **A changed submission**: no changed source has been served. `NEAR`, the timing checks' rejections and the delivery check's rejections are covered by those unit tests only.
- **Threshold calibration**: the 1.0% flow-shift size, the 2.0 dB allowance, the 3% step-rate limit and the 0.5 s fixed-time limit are design values with two pristine runs behind them. The 0.1 s polling interval alone can move the fixed time by 0.2 s per session.

## Package Layout

```text
minimax-h3-video/
├── task.toml        # Harbor v1.4 task & resource specification
├── instruction.md   # Self-contained Agent prompt and evaluation contract
├── README.md        # Human documentation, baseline table, and validation status
├── environment/     # Dockerfile, build-time installer, and pinned source, client and model inventories
├── generation/      # Inventory generator and the Judge's unit tests (not part of the image)
├── solution/        # Reference restoration script (used by --agent oracle)
└── tests/           # Clean-image Judge: delivery check, server sessions, clip comparison, verdict
```
