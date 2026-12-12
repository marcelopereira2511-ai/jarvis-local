"""
Text-to-speech via Kokoro ONNX (local, free).

speak()        — sintetiza texto completo e reproduz (usado para msgs curtas).
speak_stream() — pipeline paralelo:
                 thread de síntese (Kokoro) + playback no thread principal.
                 Enquanto o chunk N está a ser reproduzido,
                 Kokoro já está a sintetizar o chunk N+1.
"""
import queue
import threading
from typing import Iterator

import numpy as np
import sounddevice as sd
from kokoro_onnx import Kokoro

from jarvis.config.settings import cfg
from loguru import logger

# Kokoro language codes
_LANG_CODE = {
    "pt": "pt-br",   # closest supported variant
    "en": "en-us",
}

# Silence appended after each chunk to prevent last-syllable clipping
_TAIL_SILENCE_S = 0.3


class Speaker:
    def __init__(self):
        if not cfg.KOKORO_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Kokoro model not found: {cfg.KOKORO_MODEL_PATH}. Run setup.py"
            )
        if not cfg.KOKORO_VOICES_PATH.exists():
            raise FileNotFoundError(
                f"Kokoro voices not found: {cfg.KOKORO_VOICES_PATH}. Run setup.py"
            )

        logger.info("Loading Kokoro TTS model...")
        self.kokoro = Kokoro(
            str(cfg.KOKORO_MODEL_PATH),
            str(cfg.KOKORO_VOICES_PATH),
        )
        self._voice_map = {
            "pt": cfg.KOKORO_VOICE_PT,
            "en": cfg.KOKORO_VOICE_EN,
        }
        self.speed   = cfg.KOKORO_SPEED
        self._device = cfg.AUDIO_OUTPUT_DEVICE_INDEX if cfg.AUDIO_OUTPUT_DEVICE_INDEX >= 0 else None

    # ── Public API ────────────────────────────────────────────

    def speak(self, text: str, language: str = "en") -> None:
        """Sintetiza texto completo e reproduz (mensagens curtas / sistema)."""
        text = text.strip()
        if not text:
            return

        voice     = self._voice_map.get(language, cfg.KOKORO_VOICE_EN)
        lang_code = _LANG_CODE.get(language, "en-us")

        logger.info(f"Speaking [{language}]: {text[:80]}{'...' if len(text) > 80 else ''}")
        samples, sample_rate = self.kokoro.create(
            text, voice=voice, speed=self.speed, lang=lang_code
        )
        samples = self._pad(samples, sample_rate)
        sd.play(samples, sample_rate, device=self._device)
        sd.wait()

    def speak_stream(self, text_chunks: Iterator[str], language: str = "en") -> None:
        """
        Pipeline paralelo LLM → TTS → Áudio:

        Thread de síntese  — consome chunks de texto do gerador,
                             sintetiza cada frase com Kokoro,
                             coloca áudio numa fila.
        Thread principal   — reproduz áudio da fila com sounddevice.

        Resultado: o Kokoro sintetiza a frase N+1 enquanto a frase N toca.
        """
        voice     = self._voice_map.get(language, cfg.KOKORO_VOICE_EN)
        lang_code = _LANG_CODE.get(language, "en-us")

        # maxsize=2 → síntese pode ir 1 frase à frente do playback
        audio_queue: queue.Queue = queue.Queue(maxsize=2)
        exc_holder: list[BaseException] = []

        def _synthesize():
            try:
                for text in text_chunks:
                    text = text.strip()
                    if not text:
                        continue
                    logger.info(
                        f"Synth [{language}]: {text[:60]}{'...' if len(text) > 60 else ''}"
                    )
                    samples, rate = self.kokoro.create(
                        text, voice=voice, speed=self.speed, lang=lang_code
                    )
                    samples = self._pad(samples, rate)
                    audio_queue.put((samples, rate))
            except Exception as e:
                exc_holder.append(e)
            finally:
                audio_queue.put(None)   # sentinel — playback sabe que acabou

        synth_thread = threading.Thread(target=_synthesize, daemon=True)
        synth_thread.start()

        # Playback loop — corre no thread principal
        while True:
            item = audio_queue.get()
            if item is None:
                break
            samples, rate = item
            sd.play(samples, rate, device=self._device)
            sd.wait()

        synth_thread.join()

        if exc_holder:
            raise exc_holder[0]

    # ── Internal ──────────────────────────────────────────────

    def _pad(self, samples: np.ndarray, rate: int) -> np.ndarray:
        """Adiciona silêncio no final para evitar corte do último sílaba."""
        padding = np.zeros(int(rate * _TAIL_SILENCE_S), dtype=samples.dtype)
        return np.concatenate([samples, padding])
