# pocket-tts-cog

[![Deploy to app.nz](https://app.nz/deploy-button.svg)](https://app.nz/deploy?image=ghcr.io/lee101/pocket-tts-cog:latest&name=pocket-tts&hardware=auto&minVramGb=8)

[Kyutai pocket-tts](https://github.com/kyutai-labs/pocket-tts) (~100M-param CALM
text-to-speech, 24 voices, en/fr/de/pt/it/es) packaged as a
[Cog](https://github.com/replicate/cog) container: HTTP `/predictions` in,
`wav`/`mp3`/`opus` out, with optional voice cloning from a reference clip.

pocket-tts is CPU-first — ~6x realtime on two laptop cores — so this image runs
happily on the smallest machines and scales to zero between requests.

## Run it anywhere

```bash
cog predict -i text="The quick brown fox jumps over the lazy dog." -i voice=alba
# or as a server
docker run -p 5000:5000 ghcr.io/lee101/pocket-tts-cog
curl -s http://localhost:5000/predictions -X POST \
  -H 'Content-Type: application/json' \
  -d '{"input": {"text": "Hello from pocket tts", "voice": "azelma", "format": "opus"}}'
```

### Inputs

| name | type | notes |
|---|---|---|
| `text` | string | text to speak |
| `voice` | enum | 26 named voices (`alba` default) |
| `voice_sample` | audio | optional wav/mp3 reference to clone instead of `voice` |
| `format` | enum | `mp3` (default), `opus`, `wav` — 24 kHz mono |

## One-click deploy on app.nz

Click the button above (or add one to your own cog repo):

```markdown
[![Deploy to app.nz](https://app.nz/deploy-button.svg)](https://app.nz/deploy?image=ghcr.io/you/your-cog:latest&name=your-cog&hardware=auto)
```

`/deploy` accepts `image`, `name`, `hardware` (`auto` routes to the cheapest
machine that fits `minVramGb`), `idleSeconds`, and optionally a URL-encoded
`schema` JSON. Schemas are optional — app.nz introspects the container's
`/openapi.json` on first boot. Deployed models scale to zero after the idle
window and wake on the next prediction.

## Speed

Two image tags:

- `:latest` — CPU torch, ~3.3GB, int8-quantized by default (~1.6x over fp32);
  runs anywhere including the cheapest scale-to-zero machines.
- `:cuda` — CUDA torch; the predictor auto-moves the model to GPU. Measured
  **3.45x realtime on an RTX 5090** vs 0.82x single-thread CPU on the same
  (busy) server — despite upstream docs calling the model CPU-only.

`bench.py` measures real-time-factor and first-chunk latency
(`python bench.py --runs 5 --quantize`). Full numbers and the custom-kernel
roadmap: [ACCELERATION.md](ACCELERATION.md).

## License

Code MIT. Model weights ([kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts))
are CC-BY-4.0 — the model card prohibits voice impersonation and deceptive use.
