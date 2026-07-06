import os
import subprocess
import tempfile
import time

import torch
from cog import BasePredictor, Input, Path

from pocket_tts import TTSModel

VOICES = [
    "alba", "anna", "azelma", "bill_boerst", "caro_davy", "charles", "cosette",
    "eponine", "eve", "fantine", "george", "jane", "jean", "javert", "marius",
    "mary", "michael", "paul", "peter_yearsley", "stuart_bell", "vera",
    "giovanni", "lola", "juergen", "rafael", "estelle",
]

FORMATS = {"wav", "mp3", "opus"}


class Predictor(BasePredictor):
    def setup(self):
        # pocket-tts is CPU-first (~100M params). Fastest configs measured (see
        # ACCELERATION.md): CUDA eager > int8 CPU > fp32 CPU. On a CUDA torch
        # build the model runs on GPU automatically (POCKET_TTS_DEVICE=cpu opts
        # out); on CPU, int8 dynamic quantization is ~1.6x faster than fp32
        # (POCKET_TTS_QUANTIZE=0 opts out). POCKET_TTS_THREADS overrides the
        # library's single-thread default.
        threads = int(os.environ.get("POCKET_TTS_THREADS", "0"))
        device = os.environ.get("POCKET_TTS_DEVICE", "")
        if not device:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if device == "cuda":
            self.model = TTSModel.load_model().to("cuda")
        else:
            quantize = os.environ.get("POCKET_TTS_QUANTIZE", "1") == "1"
            self.model = TTSModel.load_model(quantize=quantize)
        if threads > 0:
            torch.set_num_threads(threads)
        self.voice_states = {}
        self._voice_state("alba")
        # Warm the sampler so the first request doesn't pay compile/alloc cost.
        self.model.generate_audio(self.voice_states["alba"], "Warm up.")

    def _to_device(self, state):
        if self.device == "cuda":
            return {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in state.items()}
        return state

    def _voice_state(self, voice: str):
        if voice not in self.voice_states:
            self.voice_states[voice] = self._to_device(self.model.get_state_for_audio_prompt(voice))
        return self.voice_states[voice]

    def predict(
        self,
        text: str = Input(description="Text to speak"),
        voice: str = Input(description="Voice", default="alba", choices=VOICES),
        voice_sample: Path | None = Input(
            description="Optional reference audio (wav/mp3) to clone instead of a named voice",
            default=None,
        ),
        format: str = Input(description="Output audio format", default="mp3", choices=["mp3", "opus", "wav"]),
    ) -> Path:
        t0 = time.time()
        if voice_sample is not None:
            state = self._to_device(self.model.get_state_for_audio_prompt(str(voice_sample)))
        else:
            state = self._voice_state(voice)
        audio = self.model.generate_audio(state, text)
        pcm = audio.reshape(-1).to(torch.float32).cpu().numpy()
        gen_s = time.time() - t0
        dur_s = len(pcm) / self.model.sample_rate
        print(f"generated {dur_s:.2f}s audio in {gen_s:.2f}s (rtf {dur_s / max(gen_s, 1e-6):.2f}x)")

        out = tempfile.mktemp(suffix=f".{format}")
        codec = {"wav": ["pcm_s16le"], "mp3": ["libmp3lame", "-q:a", "2"], "opus": ["libopus", "-b:a", "64k"]}[format]
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le", "-ar", str(self.model.sample_rate),
             "-ac", "1", "-i", "-", "-acodec", *codec, out],
            input=pcm.tobytes(), check=True,
        )
        return Path(out)
