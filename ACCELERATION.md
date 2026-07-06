# Acceleration notes

pocket-tts is a ~100M-param continuous-latent LM (CALM) with a Mimi decoder.
Kyutai ship it CPU-first and report ~6x realtime on two M4 cores; they saw no
GPU speedup at batch 1, which matches our measurements — the model is small
enough that kernel-launch overhead dominates a naive CUDA run.

Numbers measured with `bench.py` (median of 5, ~9s utterance):

| setup | RTF | first chunk |
|---|---|---|
| CPU, 1 thread (library default) | see CI | — |
| CPU, 4 threads | — | — |
| RTX 5090 (sm_120), eager | — | — |
| RTX 5090, torch.compile + CUDA graphs | — | — |

(table filled by `bench.py` runs; regenerate with `python bench.py --runs 5`)

## What actually matters

- **Threads**: the library pins `torch.set_num_threads(1)`. `POCKET_TTS_THREADS=4`
  on a real server core-count is the cheapest win.
- **Batch throughput**: GPU wins appear when serving many concurrent streams,
  not single requests. The transformer is tiny; batching amortizes launches.
- **Opus/MP3 encode is not a bottleneck**: 24 kHz mono libopus encodes at
  several-hundred-x realtime on one CPU core; "GPU opus" would lose to the
  PCIe copy. We just pipe f32 PCM into ffmpeg.

## Custom kernels (roadmap)

The flow-matching sampler head does many small matmuls per audio frame — the
kind of shape (skinny GEMM, fixed sizes) where a fused CuTe DSL kernel plus
CUDA graphs can beat cuBLAS launch overhead on sm_120. Experiments live on a
branch until they reproduce cleanly; contributions welcome.
