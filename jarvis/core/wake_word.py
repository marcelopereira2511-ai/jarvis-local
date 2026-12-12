"""
Wake word detection using energy threshold + Whisper.
Monitors audio energy; when speech is detected records until silence,
then asks Whisper to verify the utterance contains the wake word.
Removes the Vosk dependency entirely.
"""
import io
import queue
import wave

import numpy as np
import sounddevice as sd

from jarvis.config.settings import cfg
from loguru import logger

CHUNK_MS = 0.1
# Descarta candidatos com mais de N segundos (ruído contínuo acima do threshold)
MAX_CANDIDATE_SECONDS = 8.0


class WakeWordDetector:
    def __init__(self, transcriber):
        self.wake_word = cfg.VOSK_WAKE_WORD.lower()
        self._transcriber = transcriber
        self.sample_rate = cfg.SAMPLE_RATE
        self.chunk_size = int(self.sample_rate * CHUNK_MS)
        self.silence_threshold = cfg.SILENCE_THRESHOLD
        self.silent_chunks_needed = int(cfg.SILENCE_TIMEOUT_SECONDS / CHUNK_MS)
        logger.info(
            f"Wake word detector ready (energy+Whisper) | "
            f"wake_word='{self.wake_word}' | "
            f"threshold={self.silence_threshold} | "
            f"silence={cfg.SILENCE_TIMEOUT_SECONDS}s"
        )

    def listen(self) -> None:
        """Blocks until the wake word is heard."""
        logger.info(f"Listening for wake word: '{self.wake_word}' ...")

        while True:
            wav = self._record_candidate()
            if not wav:
                continue

            text, _ = self._transcriber.transcribe(
                wav, prompt=cfg.VOSK_WAKE_WORD, wake_word=self.wake_word
            )

            if self.wake_word in text.lower():
                logger.info(f"[WAKE] Confirmed — proceeding with command")
                return

    def _record_candidate(self) -> bytes:
        """
        Aguarda energia acima do threshold, grava até silêncio.
        Devolve WAV bytes, ou b"" se não houve fala detectada.

        Tecto de MAX_CANDIDATE_SECONDS: descarta gravações demasiado longas
        (ruído contínuo acima do threshold que nunca gera silêncio suficiente).
        """
        max_chunks = int(MAX_CANDIDATE_SECONDS / CHUNK_MS)
        chunks: list[np.ndarray] = []
        silent_chunks = 0
        speech_started = False
        q: queue.Queue = queue.Queue()
        device = cfg.AUDIO_INPUT_DEVICE_INDEX if cfg.AUDIO_INPUT_DEVICE_INDEX >= 0 else None

        def callback(indata, frames, time, status):
            if status:
                logger.warning(f"Wake recorder status: {status}")
            q.put(indata.copy())

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_size,
            device=device,
            callback=callback,
        ):
            while True:
                chunk = q.get()
                rms = float(np.sqrt(np.mean(chunk ** 2)))

                if rms > self.silence_threshold:
                    if not speech_started:
                        logger.debug(f"[WAKE] speech start (rms={rms:.4f})")
                    speech_started = True
                    silent_chunks = 0
                    chunks.append(chunk)

                    # Tecto anti-ruído: demasiado tempo acima do threshold → descarta
                    if len(chunks) > max_chunks:
                        logger.debug(
                            f"[WAKE] candidate exceeded {MAX_CANDIDATE_SECONDS}s "
                            f"(continuous noise?) — discarding"
                        )
                        return b""

                elif speech_started:
                    chunks.append(chunk)
                    silent_chunks += 1
                    if silent_chunks >= self.silent_chunks_needed:
                        break

        if not speech_started:
            return b""

        duration = len(chunks) * CHUNK_MS
        logger.debug(f"[WAKE] recorded {duration:.1f}s — sending to Whisper")

        audio = np.concatenate(chunks, axis=0).flatten()
        audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())

        return buf.getvalue()
