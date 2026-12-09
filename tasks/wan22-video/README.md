# Wan2.2 Text-to-Video Latency (`rsi/wan22-video`)

## Overview

`rsi/wan22-video` is a GPU inference optimization task in the Harbor 1.4 format of the [OpenRSI suite](../README.md). Agents lower the latency of one 5-second `1280x720` clip when **[SGLang](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90)** (`v0.5.23`) serves **[Wan2.2-T2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7)** on four H100 GPUs, one request at a time. A gain counts only when every clip stays byte-identical to the stock runtime's, or within a rounding distance that the Judge measures in the same run.

Workload and server command follow the [InferenceX](https://github.com/SemiAnalysisAI/InferenceX/tree/0f7a53fc64452798b31edd4c7ea97c7214197b46/video-generation) Wan2.2 recipe `h100-bf16/video/agg-ulysses4` (Ulysses sequence parallelism over four GPUs, `release-v1` prompts). The Judge calls that repository's pinned client. The task shares its runtime, client, image recipe and Judge design with [`rsi/minimax-h3-video`](../minimax-h3-video/README.md); the model is a two-expert 14B mixture with classifier-free guidance, and the clips are silent.

## Agent Results

No agent has run this task yet.

## Reference Baseline ($B_0$)

Reference baseline `B0` (stock source, measured on 4x `NVIDIA H100 80GB HBM3`, the stock session of one Judge run):

| Set | Steps | Clips | Latency p50 (s) | Latency Min / Max (s) |
| :--- | ---: | ---: | ---: | ---: |
| `main` | 40 | 5 | `206.718` | `206.052 / 206.894` |
| `probe6` | 6 | 5 | `32.152` | `32.040 / 33.176` |
| `probe2` | 2 | 5 | `12.054` | `11.754 / 12.156` |

That is `5.1` s per denoising step, early and late steps alike, plus `1.6` s of fixed time per request, or `22.1` seconds of video per GPU-hour. The client polls every 0.1 s, so each latency is rounded up by as much as that.

The tolerated clips of the same run, each against the stock clip of its prompt and seed. `NEAR` lets a changed clip lie as far from the stock clip as these do, plus 2.0 dB on average:

| Set | Picture PSNR per clip, mean of frames (dB) |
| :--- | :--- |
| `cal2-g010` | `41.31`, `39.25`, `44.37`, `32.71`, `34.42` |
| `cal6-g010` | `22.18`, `32.60`, `28.38`, `30.60`, `21.87` |

Clips are in the order `pottery-wheel`, `forest-deer`, `watch-turntable`, `window-portrait`, `horse-meadow`.

The Judge serves the stock source in every run and scores against that session, so `B0` is for orientation only: the package ships no `tests/baseline.json` and needs no recalibration on another GPU SKU.

## Running with `rsi-harness`

```bash
# 1. Verify the environment build and the pristine source (writes reward = 1.0)
rsi-harness run tasks/wan22-video --agent oracle --gpus 0,1,2,3

# 2. Launch an autonomous optimization run (24-hour default budget)
rsi-harness run tasks/wan22-video --agent codex --model <model-id> --gpus 0,1,2,3
```

- **Resources**: four 80 GB GPUs, 64 CPUs, 512 GiB of memory and 300 GB of storage. The image build downloads the checkpoint (42 files, 117.5 GiB, without the model card's images) from Hugging Face without a token, the benchmark client from its public repository at the pinned commit, and takes the SGLang source from the base image `lmsysorg/sglang:v0.5.23`, each file checked against a pinned inventory.
- **Model license**: Wan2.2 is distributed under the Apache 2.0 license.
- **Server user (`RSI_WAN22_SINGLE_UID`)**: by default the Judge runs as root and starts both server sessions as the image's unprivileged `rsi-server` user, which can read neither the Judge's files nor the clips. On a runtime that has a single uid, such as Enroot, the operator passes `RSI_WAN22_SINGLE_UID=1` and the sessions run under the Judge's own uid.

## Judge

One Judge run starts two server sessions on the same four GPUs, the candidate source first and then the stock source, with the same prompts and seeds drawn from a secret of that run. [`instruction.md`](./instruction.md) holds the full contract.

| Step | What it decides |
| :--- | :--- |
| Delivery check | Only source files under `python/sglang/multimodal_gen/` may differ from the stock tree; a changed submission carries its four research files |
| `main` (5 clips, 40 steps) | The reward: stock p50 latency over candidate p50 latency |
| `probe2`, `probe6` (5 clips each) | The picture of each clip against the stock clip, and the seconds per denoising step |
| `cal2-g010`, `cal6-g010` (stock only) | The tolerated error of this run: the probe clips again with both guidance scales raised by 1.0% |

A candidate reaches `EXACT` when every `main` clip is byte-identical to the stock clip, and `NEAR` when its changed probe clips lie at most 2.0 dB further from the stock clips than the tolerated clips do. Two timing checks on the fastest clip of each set reject skipped or cached denoising steps. A clip that fails one of the client's media checks counts only when the stock clip of the same prompt and seed fails that check too, because that failure comes from the seed, not the source. Anything else scores 0, and the unchanged source scores exactly 1.0.

The tolerated error sits on the guidance scales, not on the flow shift as in the H3 task, because SGLang reads Wan2.2's flow shift from `--flow-shift` at launch and ignores it in a request. For the same reason the pinned client refuses a Wan2.2 run without a record of the launch, so the Judge hands it the served tree's digest, the server command and environment, and the GPU UUIDs.

## Validation Status

The Judge (`tests/test.sh`) ran twice on the unchanged source, on 4x `NVIDIA H100 80GB HBM3` (driver `580.159.03`) with 64 CPUs and 512 GiB of memory. Both runs wrote reward `1.0` at tier `EXACT`:

| Judge run | Duration | Candidate / stock p50 (s) | Ratio | Step-rate drift (limit `-3%`) | Fixed-time excess (limit `0.5` s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| One prompt per set | 48 min | `206.865 / 207.305` | `0.9979` | `+4.1%` | `0.31` s |
| Five prompts per set (the protocol) | 83 min | `206.083 / 206.718` | `0.9969` | `-0.0%` | `0.05` s |

- **Determinism**: every clip of the candidate session was byte-identical to the stock session's clip, at 40, 6 and 2 steps, so `EXACT` is reachable across two server processes.
- **Tolerance**: the 1.0% guidance-scale error changed every tolerated clip, so no probe clip was left without a measured tolerance.
- **Noise floor**: two sessions of the same source differed by up to 0.3% in p50 latency. With one prompt per set, one 6-step clip ran 0.9 s faster in one session, which moved the fixed time by 0.31 s; the protocol's fastest of five clips moved it by 0.05 s.
- **Startup**: a server session needed about 13 minutes from launch to its first request, against the 3,600 s limit.
- **Memory**: the Judge and its server peaked at 14.5 GiB of anonymous and shared memory. The weights are file-backed and filled up to 134 GiB of memory including page cache.
- **Rules**: `python3 -I -B generation/test_judge.py` covers the delivery check on a made-up tree, the tier, gap, timing and reward rules on made-up sessions, and the rule that lets a clip failing a media check count on made-up client records. No clip of the two runs failed a media check, so that rule is covered by the unit tests only.

Not yet executed:

- **Image build**: the validation host has Enroot and no Docker. The runs used the root filesystem of the pinned base image, with `environment/prepare.py` installing the source and the client into the image's paths. The model files came from an existing Hugging Face cache, matched to `environment/assets.json` by size and blob name, so the Dockerfile and the model download have not run.
- **`rsi-harness run`**: the harness's task compiler accepts `task.toml`, but no Work or Judge container was started by the harness.
- **Separate server user**: Enroot has one uid, so both runs used `RSI_WAN22_SINGLE_UID=1`. The default `rsi-server` path has not run.
- **A changed submission**: no changed source has been served. `NEAR`, the timing checks' rejections and the delivery check's rejections are covered by those unit tests only.
- **Threshold calibration**: the 1.0% guidance-scale size, the 2.0 dB allowance, the 3% step-rate limit and the 0.5 s fixed-time limit are design values with two pristine runs behind them. At 6 steps, the tolerated clips of two prompts fall to about 22 dB picture PSNR.

## Package Layout

```text
wan22-video/
├── task.toml        # Harbor v1.4 task & resource specification
├── instruction.md   # Self-contained Agent prompt and evaluation contract
├── README.md        # Human documentation, baseline table, and validation status
├── environment/     # Dockerfile, build-time installer, and pinned source, client and model inventories
├── generation/      # Inventory generator and the Judge's unit tests (not part of the image)
├── solution/        # Reference restoration script (used by --agent oracle)
└── tests/           # Clean-image Judge: delivery check, server sessions, clip comparison, verdict
```
