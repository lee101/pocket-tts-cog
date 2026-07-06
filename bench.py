"""Benchmark pocket-tts: RTF (audio seconds per wall second) and first-chunk latency."""
import argparse
import statistics
import time

import torch
from pocket_tts import TTSModel

TEXT = (
    "Open source text to speech is getting fast enough to run anywhere. "
    "This sentence is long enough to give a stable real time factor measurement."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--voice", default="alba")
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()

    model = TTSModel.load_model(quantize=args.quantize)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    state = model.get_state_for_audio_prompt(args.voice)
    model.generate_audio(state, "Warm up.")

    rtfs, first_chunk = [], []
    for _ in range(args.runs):
        t0 = time.time()
        chunks, t_first = [], None
        for chunk in model.generate_audio_stream(state, TEXT):
            if t_first is None:
                t_first = time.time() - t0
            chunks.append(chunk)
        wall = time.time() - t0
        samples = sum(c.numel() for c in chunks)
        rtfs.append(samples / model.sample_rate / wall)
        first_chunk.append(t_first)

    print(f"threads={torch.get_num_threads()} quantize={args.quantize} runs={args.runs}")
    print(f"rtf: median {statistics.median(rtfs):.2f}x  min {min(rtfs):.2f}x  max {max(rtfs):.2f}x")
    print(f"first chunk: median {statistics.median(first_chunk) * 1000:.0f}ms")


if __name__ == "__main__":
    main()
