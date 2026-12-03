# Task catalog

[Overview](../README.md) · [How it works](../docs/how-it-works.md) · [Evaluation](../docs/evaluation.md) · [Running guide](../docs/running.md) · [Upstream results](../docs/upstream-results.md) · [24h results](../results/README.md)

The suite contains **10 Harbor 1.4 tasks: 5 TTS, 3 ASR / diarization and 2 video generation tasks**, covering 10 model checkpoints across 9 families. Every speech task evaluates streaming and non-streaming serving, and its reference B₀ measurements use one NVIDIA H100 80GB HBM3 GPU. The [video generation tasks](#video-generation) use two or four. See the [running guide](../docs/running.md) for setup and [per-agent launch commands](../docs/running.md#5-run-a-coding-agent).

| Task package | Model checkpoint | SGLang-Omni base commit |
| :--- | :--- | :--- |
| [`cosyvoice3-dual-mode`](./cosyvoice3-dual-mode/) | [`Fun-CosyVoice3-0.5B-2512`](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) | [`15235430`](https://github.com/sgl-project/sglang-omni/tree/1523543056bf334bc2f4d69db23aad0a002cedf2) |
| [`moss-tts-v1.5-dual-mode`](./moss-tts-v1.5-dual-mode/) | [`MOSS-TTS-v1.5`](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5) | [`cb75ab40`](https://github.com/sgl-project/sglang-omni/tree/cb75ab409669a6ab672fa42421b41b11af2fe263) |
| [`fish-s2-pro-dual-mode`](./fish-s2-pro-dual-mode/) | [`fishaudio/s2-pro`](https://huggingface.co/fishaudio/s2-pro) | [`15235430`](https://github.com/sgl-project/sglang-omni/tree/1523543056bf334bc2f4d69db23aad0a002cedf2) |
| [`qwen3-tts-0.6b-dual-mode`](./qwen3-tts-0.6b-dual-mode/) | [`Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) | [`15235430`](https://github.com/sgl-project/sglang-omni/tree/1523543056bf334bc2f4d69db23aad0a002cedf2) |
| [`qwen3-tts-1.7b-dual-mode`](./qwen3-tts-1.7b-dual-mode/) | [`Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | [`15235430`](https://github.com/sgl-project/sglang-omni/tree/1523543056bf334bc2f4d69db23aad0a002cedf2) |
| [`qwen3-asr-1.7b-dual-mode`](./qwen3-asr-1.7b-dual-mode/) | [`Qwen3-ASR-1.7B`](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | [`eb7e97ed`](https://github.com/sgl-project/sglang-omni/tree/eb7e97ed9438ef4e4352656aec6170aeeb90966f) |
| [`whisper-large-v3-dual-mode`](./whisper-large-v3-dual-mode/) | [`openai/whisper-large-v3`](https://huggingface.co/openai/whisper-large-v3) | [`eb7e97ed`](https://github.com/sgl-project/sglang-omni/tree/eb7e97ed9438ef4e4352656aec6170aeeb90966f) |
| [`moss-transcribe-diarize-dual-mode`](./moss-transcribe-diarize-dual-mode/) | [`MOSS-Transcribe-Diarize`](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) | [`8220d220`](https://github.com/sgl-project/sglang-omni/tree/8220d220703cf8d8f5c5d9a2cde00b5ed13717b8) |

### Video generation

The video tasks optimize [SGLang](https://github.com/sgl-project/sglang) itself rather than SGLang-Omni: the latency of one 5-second clip, with sound on two H100 GPUs for `minimax-h3-video` and silent at 720p on four for `wan22-video`. Each Judge measures the stock source in the same run, so they ship no precalibrated B₀, and they have no agent results yet.

| Task package | Model checkpoint | SGLang base commit |
| :--- | :--- | :--- |
| [`minimax-h3-video`](./minimax-h3-video/) | [`MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) | [`297e54fd`](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90) |
| [`wan22-video`](./wan22-video/) | [`Wan2.2-T2V-A14B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) | [`297e54fd`](https://github.com/sgl-project/sglang/tree/297e54fd105e974cdf401e5b4d20253a22c16f90) |

Each package includes pinned source, model assets and dependencies, the agent's instructions, and an isolated evaluator. See its README for workload details and reference throughput.

From the repository root, after [installing RSI-Harness](../docs/running.md#2-install-rsi-harness):

```bash
rsi-harness run tasks/cosyvoice3-dual-mode --agent oracle --gpus 0
```

The oracle restores the pristine source and verifies the task's full evaluation path, with an expected reward of `1.0`. For agent runs on another GPU SKU, [recalibrate B₀](../docs/running.md#4-optional-recalibrating-reference-b_0-for-custom-gpu-skus) first.
