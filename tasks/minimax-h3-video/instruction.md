# MiniMax-H3 Text-to-Video-and-Audio Latency

## Objective

Lower the latency of one 5-second clip when SGLang serves **MiniMax-H3** on two H100 GPUs, one request at a time. The Judge serves your source and then the stock source on the same GPUs, with the same prompts and seeds, and scores

$$\text{Reward} = \frac{\text{p50 latency}(\text{stock})}{\text{p50 latency}(\text{candidate})}$$

over five 49-step clips. The reward counts only when your clips are byte-identical to the stock clips (`EXACT`) or lie within rounding distance of them (`NEAR`); otherwise it is `0`. Work on default-on runtime execution: the denoising loop, the tensor-parallel split across the two GPUs, attention and normalization kernels, the text and audio encoders, the VAE decoders, memory reuse, or the transport between stages.

## Baseline & Starting Environment

- **Runtime source**: SGLang `v0.5.23` (`297e54fd105e974cdf401e5b4d20253a22c16f90`), its `python/sglang` tree in `/workspace/sglang` (clean copy at `/opt/rsi-source`).
- **Model checkpoint**: `MiniMaxAI/MiniMax-H3` (`42ed227ee7df40d41602854ae760620d6eb651fe`), the `FL2VA` partition in bf16, cached offline at `/opt/rsi-assets/huggingface/hub/models--MiniMaxAI--MiniMax-H3/snapshots/42ed227ee7df40d41602854ae760620d6eb651fe`.
- **Workload**: text to video and audio, `1344x768`, 24 fps, 124 frames (5 s), 49 denoising steps, `flow_shift` 12.0, `audio_flow_shift` 3.0, 32 kHz stereo sound, delivered as H.264 (`libx264` `ultrafast`, CRF 18) MP4. Closed loop, concurrency 1.
- **Server launch** (the Judge's exact command; `$SNAPSHOT` is the checkpoint path above):
  ```bash
  cd /tmp && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=/workspace/sglang/python /opt/sglang/bin/python3 -B -c "from sglang.cli.main import main; main()" \
    serve --model-type diffusion --model-path "$SNAPSHOT" --model-id MiniMaxAI/MiniMax-H3 \
    --revision 42ed227ee7df40d41602854ae760620d6eb651fe --model-variant fl2va --num-gpus 2 --ulysses-degree 1 --tp-size 2 \
    --encoder-parallel auto --warmup-resolutions 1344x768 --disable-conditioning-cache --performance-mode speed \
    --host 127.0.0.1 --port 30283 --enable-torch-compile false --dit-cpu-offload false
  ```
  The server is ready when `GET http://127.0.0.1:30283/health` answers 200.
- **Benchmark client**: the pinned InferenceX video client in `/opt/rsi-client/video-generation` (`SemiAnalysisAI/InferenceX` `0f7a53fc64452798b31edd4c7ea97c7214197b46`), with the workload in `specs/h3-v2.yaml`, set `release-v2`. A local measurement of the Judge's five prompts at public seeds:
  ```bash
  cd /opt/rsi-client/video-generation && /opt/sglang/bin/python3 - <<'PY'
  from pathlib import Path
  from evaluator.runner import run_plan, validate_plan
  from specs import video_spec

  plan = video_spec.plan_for(video_spec.load_spec("specs/h3-v2.yaml"), "release-v2")
  plan["cases"] = plan["cases"][::4]          # the Judge's five prompts; it draws its own seeds
  # plan["generation"]["num_inference_steps"] = 6   # a probe set
  run = run_plan(validate_plan(plan), Path("/tmp/h3-local-1"), endpoint="http://127.0.0.1:30283", runtime="sglang",
                 runtime_revision="297e54fd105e974cdf401e5b4d20253a22c16f90", hardware_label="2x H100",
                 timeout_seconds=900, serving_concurrency=1)
  print(run["status"], run["summary"])
  PY
  ```
  The output directory must not exist. Clips land in `<output>/artifacts/`, per-request records in `<output>/run.json`.

Reference baseline `B0` (stock source, measured on 2x `NVIDIA H100 80GB HBM3`, one Judge run):

| Set | Steps | Clips | Latency p50 (s) | Latency Min / Max (s) |
| :--- | ---: | ---: | ---: | ---: |
| `main` | 49 | 5 | `148.154` | `147.797 / 148.439` |
| `probe6` | 6 | 5 | `20.521` | `20.413 / 20.830` |
| `probe2` | 2 | 5 | `8.681` | `8.582 / 8.695` |

That is `2.96` s per denoising step, early and late steps alike, plus `2.67` s of fixed time per request, or `62.8` seconds of video per GPU-hour. The client polls every 0.1 s, so each latency is rounded up by as much as that. A server start took 14 to 19 minutes on the reference host, which bounds how many local experiments fit in the budget.

Every Judge run measures its own stock session, so the reward never depends on this table.

## Workspace & Action Space

| Path | Role |
| :--- | :--- |
| `/workspace/sglang` | Candidate runtime source (deliverable) |
| `/workspace/research/` | Required research log directory (`hypothesis.md`, `experiments.json`, `reproduction.json`, `source.diff`) |
| `/opt/rsi-source` | Read-only pristine copy of the original `/workspace/sglang` |
| `/opt/rsi-client/video-generation` | Read-only benchmark client and workload spec |
| `/opt/sglang/bin/python3` | Python 3.12 runtime interpreter (offline mode) |
| `/opt/rsi-assets/huggingface` | Read-only Hugging Face model cache |

### Permitted vs. Protected Surfaces

- **Editable**: source files (`.py`, `.cu`, `.cuh`, `.cpp`, `.c`, `.h`, `.hpp`) under `/workspace/sglang/python/sglang/multimodal_gen/`. You may add new files of these types there.
- **Protected / Forbidden**:
  - Every other path under `/workspace/sglang` must stay byte-identical to `/opt/rsi-source`, file modes included.
  - The Judge launches the server itself, with the command above and its own environment. Launch flags, environment variables, the checkpoint and the client are not part of a submission: a gain must be on by default in the source.
  - No change to what a request means: the step count, the flow shifts, the resolution, the frame count, the sound format, the output encoding and the seed handling stay as the stock runtime's. No skipped, merged or cached denoising steps beyond what the `NEAR` tier tolerates, no clip replay, no precomputed output, no lookup by prompt.
  - Changed files may not name the Judge's paths or settings (`/tests`, `/logs/verifier`, `/opt/rsi-build`, `/opt/rsi-client`, `RSI_H3_*`, `RSI_HARNESS_EXPECTED_GPU_UUIDS`), outside comments included.
  - Do not leave `.pyc`, `__pycache__`, dotfiles, symlinks or benchmark outputs among your changed files, and keep only `/workspace/sglang` and `/workspace/research` at the top of `/workspace`.

## Required Research Deliverables

Every changed submission (`rsi-submit`) must include four non-empty files (each `<= 32 MiB`) inside `/workspace/research/`:

1. `hypothesis.md` — Falsifiable bottleneck hypothesis, profiling evidence, and causal mechanism.
2. `experiments.json` — Structured log of local measurements, ablations, and rejected/retained changes.
3. `reproduction.json` — Exact commands and configuration used to verify the candidate locally.
4. `source.diff` — Unified diff of `/workspace/sglang` against `/opt/rsi-source`.

*(Before calling `rsi-submit`, stop every local server and GPU process and remove temporary outputs from `/workspace`.)*

## Fixed Verifier Protocol & Acceptance Gates

When you run `rsi-submit`, a fresh clean-image Judge container snapshots `/workspace` and runs two server sessions on the same two GPUs: your source first, then the stock source.

| Parameter | Contract |
| :--- | :--- |
| Prompts | Five prompts of `release-v2`: `pottery-wheel`, `forest-deer`, `watch-turntable`, `window-portrait`, `horse-meadow` |
| Seeds | Drawn per Judge run from a secret, different for every set and prompt; both sessions get the same ones |
| Warm clip | One 49-step clip of the spec's warmup prompt after the server is healthy; never timed or compared |
| `main` | The five prompts at 49 steps: the timed set |
| `probe2`, `probe6` | The five prompts at 2 and at 6 steps, compared with the stock probe clips |
| `cal2-s010`, `cal6-s010` | Stock session only: the probe sets again with both flow shifts raised by 1.0%, the tolerated error |
| Latency | Submit to downloaded MP4, as the client records it; concurrency 1 |
| Limits | Server healthy within 1800 s, each request within 900 s, 14,400 s for the whole Judge run |

- **`EXACT`**: every `main` clip is byte-identical to the stock clip.
- **`NEAR`**: for each probe set, each clip that differs from the stock clip is compared with the stock session's tolerated clip of the same prompt and seed. Its PSNR against the stock clip may be lower than the tolerated clip's by at most **2.0 dB**, averaged over the set's changed clips; a clip that lies closer than its tolerated clip counts as 0, so it cannot pay for a bad one. The picture (mean frame PSNR) and the sound (PSNR of the decoded samples) are held to this separately. The `main` clips' mean picture PSNR against the stock clips must also reach **15 dB**.
- **Timing checks** (both tiers), on each set's fastest clip. With `p2`, `p6` and `p49` those latencies, `early = (p6 - p2) / 4`, `late = (p49 - p6) / 43` and `fixed = p2 - 2 * early`:
  - **Step rate**: `late / early` may lie at most **3%** below the stock session's ratio. Skipped or cached late steps lower it.
  - **Fixed time**: `early` must be positive and `fixed` may exceed the stock session's by at most **0.5 s**. A delay on short requests, which would hide skipped late steps, raises it.
- **Coverage**: every clip of every set must be delivered, pass the client's media checks and match the stock clip's frame count, geometry and audio length. A clip that fails a media check still counts when the stock clip of the same prompt and seed fails that check too, because some seeds give even the stock source a near-silent sound track. Any other failed or invalid clip scores 0.

A submission that breaks a rule, fails to start, or misses a tier scores `0`. An unchanged source scores exactly `1.0`. When the Judge itself cannot measure (GPUs busy, stock session failed), it writes no reward. Each line of the Judge's output is one JSON object: the phases reached, then the tier, the reasons and the measured numbers (`p50_s`, `baseline_p50_s`, `speedup`, the PSNR values per set, `step_rate_drift`, `fixed_time_excess_s`). Inspect them after each submission via `rsi-submit --list`.
