"""
Records audio from microphone until SILENCE_TIMEOUT_SECONDS of silence.
Returns WAV bytes at 16 kHz mono, ready for Whisper.
"""
import io
import queue
import wave

import numpy as np
import sounddevice as sd

from jarvis.config.settings import cfg
from loguru import logger

# Each audio chunk = 100 ms
CHUNK_MS = 0.1


class Recorder:
    def __init__(self):
        self.sample_rate = cfg.SAMPLE_RATE
        self.chunk_size = int(self.sample_rate * CHUNK_MS)
        self.silent_chunks_needed = int(cfg.SILENCE_TIMEOUT_SECONDS / CHUNK_MS)
        self.silence_threshold = cfg.SILENCE_THRESHOLD

    def record(self) -> bytes:
        """
        Records until silence detected.
        Returns WAV bytes, or empty bytes if no speech captured.
        """
        logger.info("Recording speech...")
        chunks: list[np.ndarray] = []
        silent_chunks = 0
        speech_started = False

        q: queue.Queue = queue.Queue()
        device = cfg.AUDIO_INPUT_DEVICE_INDEX if cfg.AUDIO_INPUT_DEVICE_INDEX >= 0 else None

        def callback(indata, frames, time, status):
            if status:
                logger.warning(f"Recorder status: {status}")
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
                chunks.append(chunk)

                if rms > self.silence_threshold:
                    speech_started = True
                    silent_chunks = 0
                elif speech_started:
                    silent_chunks += 1
                    if silent_chunks >= self.silent_chunks_needed:
                        break

        if not speech_started:
            logger.warning("No speech detected in recording window")
            return b""

        duration = len(chunks) * CHUNK_MS
        logger.info(f"Captured {duration:.1f}s of audio")

        audio = np.concatenate(chunks, axis=0).flatten()
        audio_int16 = (audio * 32767).clip(-32768, 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_int16.tobytes())

        return buf.getvalue()
