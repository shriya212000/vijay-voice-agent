"""LiveKit TTS adapter for Piper (open-source, runs locally on CPU, no API key).

Holds one Piper voice per language and switches with update_options(language=...).
"""

import asyncio
import pathlib
import re

from livekit.agents import tts, utils
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from piper_tts import PiperVoice

VOICES_DIR = pathlib.Path(__file__).parent / "voices"


def clean_for_speech(text: str) -> str:
    """Remove markdown and turn symbols into words so they are never read out oddly."""
    text = re.sub(r"[*_#`>|]+", " ", text)
    text = re.sub(r"₹\s*([\d,]+)", r"\1 rupees", text)
    text = text.replace("₹", " rupees ").replace("%", " percent").replace("&", " and ")
    text = re.sub(r"(\d),(?=\d)", r"\1", text)  # 1,000 -> 1000 so it is read as a number
    return re.sub(r"\s+", " ", text).strip()


class PiperTTS(tts.TTS):
    def __init__(self, voices: dict[str, str], language: str = "en") -> None:
        loaded = {lang: PiperVoice.load(str(VOICES_DIR / f"{name}.onnx")) for lang, name in voices.items()}
        rate = next(iter(loaded.values())).config.sample_rate
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=rate,
            num_channels=1,
        )
        self._voices = loaded
        self.language = language

    def update_options(self, *, language: str) -> None:
        if language in self._voices:
            self.language = language

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> "PiperStream":
        return PiperStream(tts=self, input_text=text, conn_options=conn_options)


class PiperStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        voice = self._tts._voices[self._tts.language]
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=voice.config.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
        )
        text = clean_for_speech(self._input_text)

        def render() -> list[bytes]:
            return [chunk.audio_int16_bytes for chunk in voice.synthesize(text)]

        for pcm in await asyncio.to_thread(render):
            output_emitter.push(pcm)
        output_emitter.flush()
