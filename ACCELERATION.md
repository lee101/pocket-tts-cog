# Acceleration notes

pocket-tts is a ~100M-param continuous-latent LM (CALM) with a Mimi decoder.
Kyutai ship it CPU-first (~6x realtime on two M4 cores) and report no GPU
speedup at batch 1 — on server hardware we measure otherwise.

Real-time factor = seconds of audio generated per wall-clock second
(`bench.py`, best of 3, ~7s utterance).

| setup | RTF |
|---|---|
| RTX 5090 (sm_120, torch 2.11 cu128), torch.compile reduce-overhead | **3.45x** |
| RTX 5090, eager `model.to("cuda")` | 3.28-3.45x |
| EPYC server CPU, int8 dynamic quant, 1 thread | 1.98x |
| EPYC server CPU, fp32, 8 threads | 2.64x |
| EPYC server CPU, fp32, 1 thread (library default) | 0.82x |
| Ryzen dev box CPU, int8, 1 thread | 4.08x |
| Ryzen dev box CPU, fp32, 1 thread | 2.57x |

Notes: the server was under load-average ~18 while measured; a quiet box does
better. Desktop cores beat server cores per-thread, which is why Kyutai's
laptop numbers look so good.

## What this image does

- CPU build (default, `ghcr.io/lee101/pocket-tts-cog:latest`, ~3.3GB): int8
  dynamic quantization on by default (`POCKET_TTS_QUANTIZE=0` for fp32) —
  ~1.6x over fp32 on the same core.
- On a CUDA torch build the predictor moves the model and voice states to GPU
  automatically (`POCKET_TTS_DEVICE=cpu` opts out). `TTSModel` is a plain
  `nn.Module`; `.to("cuda")` plus moving the voice-state tensors is all it
  takes despite the CPU-only docs.
- First-chunk latency stays ~120-170ms via `generate_audio_stream`.

## What is NOT worth doing

- **GPU opus/mp3 encode**: 24 kHz mono libopus runs at several-hundred-x
  realtime on one CPU core; a "GPU opus" would lose to the PCIe copy. We pipe
  f32 PCM straight into ffmpeg.
- int8 quantization on GPU: unsupported (fbgemm is a CPU path).

## Roadmap: custom kernels

The flow-matching head does many small fixed-shape matmuls per 80ms audio
frame — skinny GEMMs where cuBLAS launch overhead dominates on sm_120. The
plan: fuse the flow-head MLP steps with a CuTe DSL kernel + CUDA graphs and
batch concurrent streams. torch.compile(mode="reduce-overhead", dynamic=True)
measured only ~5% over eager (3.45x vs 3.28x) — the Python-driven generation
loop graph-breaks per frame, so the win has to come from capturing the
per-frame step as a CUDA graph / fused kernel, not from tracing the whole
model. Experiments land on a branch once they reproduce; contributions
welcome.
