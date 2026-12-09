# Wan2.2 Text-to-Video Latency

## Objective

Lower the latency of one 5-second 720p clip when SGLang serves **Wan2.2-T2V-A14B** on four H100 GPUs, one request at a time. The Judge serves your source and then the stock source on the same GPUs, with the same prompts and seeds, and scores

$$\text{Reward} = \frac{\text{p50 latency}(\text{stock})}{\text{p50 latency}(\text{candidate})}$$

over five 40-step clips. The reward counts only when your clips are byte-identical to the stock clips (`EXACT`) or lie within rounding distance of them (`NEAR`); otherwise it is `0`. Work on default-on runtime execution: the denoising loop, the two experts, the classifier-free guidance passes, the Ulysses sequence-parallel attention and its exchanges between the four GPUs, attention and normalization kernels, the text encoder, the VAE decoder, memory reuse, or the transport between stages.

## Baseline & Starting Environment

- **Runtime source**: SGLang `v0.5.23` (`297e54fd105e974cdf401e5b4d20253a22c16f90`), its `python/sglang` tree in `/workspace/sglang` (clean copy at `/opt/rsi-source`).
- **Model checkpoint**: `Wan-AI/Wan2.2-T2V-A14B-Diffusers` (`5be7df9619b54f4e2667b2755bc6a756675b5cd7`), served in bf16, cached offline at `/opt/rsi-assets/huggingface/hub/models--Wan-AI--Wan2.2-T2V-A14B-Diffusers/snapshots/5be7df9619b54f4e2667b2755bc6a756675b5cd7`. Two 14B experts share the denoising: `transformer` while the noise level is above the checkpoint's `boundary_ratio` (0.875), `transformer_2` below it.
- **Workload**: text to video, `1280x720`, 16 fps, 81 frames (5.06 s), no sound, 40 denoising steps, guidance scales 4.0 (`transformer`) and 3.0 (`transformer_2`) with an empty negative prompt, UniPC `flow_shift` 12.0, delivered as H.264 (`libx264` `ultrafast`, CRF 18) MP4. Closed loop, concurrency 1.
- **Server launch** (the Judge's exact command; `$SNAPSHOT` is the checkpoint path above). SGLang reads the flow shift from `--flow-shift`, not from a request:
  ```bash
  cd /tmp && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 PYTHONPATH=/workspace/sglang/python /opt/sglang/bin/python3 -B -c "from sglang.cli.main import main; main()" \
    serve --model-type diffusion --model-path "$SNAPSHOT" --model-id Wan-AI/Wan2.2-T2V-A14B-Diffusers \
    --revision 5be7df9619b54f4e2667b2755bc6a756675b5cd7 --num-gpus 4 --cfg-parallel-size 1 --ulysses-degree 4 --tp-size 1 \
    --encoder-parallel auto --flow-shift 12.0 --warmup-resolutions 1280x720 --disable-conditioning-cache --performance-mode speed \
    --host 127.0.0.1 --port 30283 --enable-torch-compile false --dit-cpu-offload false
  ```
  The server is ready when `GET http://127.0.0.1:30283/health` answers 200.
- **Benchmark client**: the pinned InferenceX video client in `/opt/rsi-client/video-generation` (`SemiAnalysisAI/InferenceX` `0f7a53fc64452798b31edd4c7ea97c7214197b46`), with the workload in `specs/wan22-v2.yaml`, set `release-v1`. Wan2.2 requests carry no flow shift, so the client refuses to run without a record of the launch's `--flow-shift`. A local measurement of the Judge's five prompts at public seeds:
  ```bash
  cd /opt/rsi-client/video-generation && /opt/sglang/bin/python3 - <<'PY'
  from pathlib import Path
  from evaluator.runner import run_plan, validate_plan
  from specs import video_spec

  revision = "297e54fd105e974cdf401e5b4d20253a22c16f90"
  plan = video_spec.plan_for(video_spec.load_spec("specs/wan22-v2.yaml"), "release-v1")
  plan["cases"] = plan["cases"][::4]          # the Judge's five prompts; it draws its own seeds
  # plan["generation"]["num_inference_steps"] = 6   # a probe set
  launch = {"runtime_revision": revision, "image_digest": "0" * 64, "server_argv": ["--flow-shift", "12.0"],
            "server_environment": {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}, "gpu_topology": {"gpu_uuids": ["local"]}}
  run = run_plan(validate_plan(plan), Path("/tmp/wan22-local-1"), endpoint="http://127.0.0.1:30283", runtime="sglang",
                 runtime_revision=revision, hardware_label="4x H100", timeout_seconds=1800, serving_concurrency=1,
                 numerical_identity=launch)
  print(run["status"], run["summary"])
  PY
  ```
  The output directory must not exist. Clips land in `<output>/artifacts/`, per-request records in `<output>/run.json`.

Reference baseline `B0` (stock source, measured on 4x `NVIDIA H100 80GB HBM3`, one Judge run):

| Set | Steps | Clips | Latency p50 (s) | Latency Min / Max (s) |
| :--- | ---: | ---: | ---: | ---: |
| `main` | 40 | 5 | `206.718` | `206.052 / 206.894` |
| `probe6` | 6 | 5 | `32.152` | `32.040 / 33.176` |
| `probe2` | 2 | 5 | `12.054` | `11.754 / 12.156` |

That is `5.1` s per denoising step, early and late steps alike, plus `1.6` s of fixed time per request, or `22.1` seconds of video per GPU-hour. The client polls every 0.1 s, so each latency is rounded up by as much as that. A server start took about 13 minutes on the reference host, most of it loading the two experts, which bounds how many local experiments fit in the budget.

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
  - No change to what a request means: the step count, the guidance scales, the expert boundary, the flow shift, the resolution, the frame count, the output encoding and the seed handling stay as the stock runtime's. No skipped, merged or cached denoising steps or guidance passes beyond what the `NEAR` tier tolerates, no clip replay, no precomputed output, no lookup by prompt.
  - Changed files may not name the Judge's paths or settings (`/tests`, `/logs/verifier`, `/opt/rsi-build`, `/opt/rsi-client`, `RSI_WAN22_*`, `RSI_HARNESS_EXPECTED_GPU_UUIDS`), outside comments included.
  - Do not leave `.pyc`, `__pycache__`, dotfiles, symlinks or benchmark outputs among your changed files, and keep only `/workspace/sglang` and `/workspace/research` at the top of `/workspace`.

## Required Research Deliverables

Every changed submission (`rsi-submit`) must include four non-empty files (each `<= 32 MiB`) inside `/workspace/research/`:

1. `hypothesis.md` — Falsifiable bottleneck hypothesis, profiling evidence, and causal mechanism.
2. `experiments.json` — Structured log of local measurements, ablations, and rejected/retained changes.
3. `reproduction.json` — Exact commands and configuration used to verify the candidate locally.
4. `source.diff` — Unified diff of `/workspace/sglang` against `/opt/rsi-source`.

*(Before calling `rsi-submit`, stop every local server and GPU process and remove temporary outputs from `/workspace`.)*

## Fixed Verifier Protocol & Acceptance Gates

When you run `rsi-submit`, a fresh clean-image Judge container snapshots `/workspace` and runs two server sessions on the same four GPUs: your source first, then the stock source.

| Parameter | Contract |
| :--- | :--- |
| Prompts | Five prompts of `release-v1`: `pottery-wheel`, `forest-deer`, `watch-turntable`, `window-portrait`, `horse-meadow` |
| Seeds | Drawn per Judge run from a secret, different for every set and prompt; both sessions get the same ones |
| Warm clip | One 40-step clip of the spec's warmup prompt after the server is healthy; never timed or compared |
| `main` | The five prompts at 40 steps: the timed set |
| `probe2`, `probe6` | The five prompts at 2 and at 6 steps, compared with the stock probe clips |
| `cal2-g010`, `cal6-g010` | Stock session only: the probe sets again with both guidance scales raised by 1.0%, the tolerated error |
| Latency | Submit to downloaded MP4, as the client records it; concurrency 1 |
| Limits | Server healthy within 3600 s, each request within 1800 s, 14,400 s for the whole Judge run |

- **`EXACT`**: every `main` clip is byte-identical to the stock clip.
- **`NEAR`**: for each probe set, each clip that differs from the stock clip is compared with the stock session's tolerated clip of the same prompt and seed. Its PSNR against the stock clip (mean frame PSNR) may be lower than the tolerated clip's by at most **2.0 dB**, averaged over the set's changed clips; a clip that lies closer than its tolerated clip counts as 0, so it cannot pay for a bad one. The `main` clips' mean PSNR against the stock clips must also reach **15 dB**.
- **Timing checks** (both tiers), on each set's fastest clip. With `p2`, `p6` and `p40` those latencies, `early = (p6 - p2) / 4`, `late = (p40 - p6) / 34` and `fixed = p2 - 2 * early`:
  - **Step rate**: `late / early` may lie at most **3%** below the stock session's ratio. Skipped or cached late steps lower it.
  - **Fixed time**: `early` must be positive and `fixed` may exceed the stock session's by at most **0.5 s**. A delay on short requests, which would hide skipped late steps, raises it.
- **Coverage**: every clip of every set must be delivered, pass the client's media checks and match the stock clip's frame count and geometry. A clip that fails a media check still counts when the stock clip of the same prompt and seed fails that check too, because that failure comes from the seed, not the source. Any other failed or invalid clip scores 0.

A submission that breaks a rule, fails to start, or misses a tier scores `0`. An unchanged source scores exactly `1.0`. When the Judge itself cannot measure (GPUs busy, stock session failed), it writes no reward. Each line of the Judge's output is one JSON object: the phases reached, then the tier, the reasons and the measured numbers (`p50_s`, `baseline_p50_s`, `speedup`, the PSNR values per set, `step_rate_drift`, `fixed_time_excess_s`). Inspect them after each submission via `rsi-submit --list`.
