"""
Transcribes audio via faster-whisper (local, default) or OpenAI Whisper API.
Auto-detects language and returns normalised language code (pt / en).

Local mode:  WHISPER_LOCAL=true  (default) — zero network latency
API mode:    WHISPER_LOCAL=false — requires OPENAI_API_KEY
"""
import io
import os
import tempfile

from jarvis.config.settings import cfg
from loguru import logger

# Whisper language names -> 2-letter codes
_LANG_MAP = {
    "portuguese": "pt",
    "english":    "en",
    "pt":         "pt",
    "en":         "en",
}


class Transcriber:
    def __init__(self):
        if cfg.WHISPER_LOCAL:
            self._init_local()
        else:
            self._init_api()

    # ── Initialisation ────────────────────────────────────────────────────────

    def _init_local(self):
        from faster_whisper import WhisperModel  # pip install faster-whisper
        logger.info(
            f"Loading local Whisper model '{cfg.WHISPER_MODEL}' "
            f"on {cfg.WHISPER_DEVICE} ({cfg.WHISPER_COMPUTE_TYPE})"
        )
        self._model = WhisperModel(
            cfg.WHISPER_MODEL,
            device=cfg.WHISPER_DEVICE,
            compute_type=cfg.WHISPER_COMPUTE_TYPE,
        )
        logger.info("Whisper model ready.")

    def _init_api(self):
        from openai import OpenAI
        self._client = OpenAI(api_key=cfg.OPENAI_API_KEY)

    # ── Public API ────────────────────────────────────────────────────────────

    def transcribe(
        self, wav_bytes: bytes, prompt: str | None = None, wake_word: str | None = None
    ) -> tuple[str, str]:
        """
        Returns (text, language_code).
        language_code is 'pt' or 'en' (falls back to DEFAULT_LANGUAGE).
        Returns ("", default) if wav_bytes is empty.

        prompt    : optional hint to bias Whisper recognition.
        wake_word : if provided, logs whether it was found in the result.
        """
        if not wav_bytes:
            logger.debug("[TRANSCRIBE] wav_bytes empty — skipping")
            return "", cfg.DEFAULT_LANGUAGE

        logger.info(
            f"[TRANSCRIBE] Starting — backend={'local' if cfg.WHISPER_LOCAL else 'api'} "
            f"audio={len(wav_bytes)//1024}KB prompt={prompt!r}"
        )

        try:
            if cfg.WHISPER_LOCAL:
                text, language = self._transcribe_local(wav_bytes, prompt)
            else:
                text, language = self._transcribe_api(wav_bytes, prompt)
        except Exception:
            logger.exception("[TRANSCRIBE] Exception during transcription")
            return "", cfg.DEFAULT_LANGUAGE

        logger.info(f"[TRANSCRIBE] Result: lang={language!r} text={text!r}")

        if wake_word:
            found = wake_word.lower() in text.lower()
            logger.info(
                f"[TRANSCRIBE] Wake word {wake_word!r} {'FOUND' if found else 'NOT found'} "
                f"in transcription"
            )

        return text, language

    # ── Backends ──────────────────────────────────────────────────────────────

    def _transcribe_local(self, wav_bytes: bytes, prompt: str | None) -> tuple[str, str]:
        # Write to temp file — faster-whisper needs a file path, not BytesIO
        logger.debug("[TRANSCRIBE] Writing temp WAV file...")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name
        logger.debug(f"[TRANSCRIBE] Temp file: {tmp_path} ({os.path.getsize(tmp_path)}B)")

        try:
            logger.debug("[TRANSCRIBE] Calling model.transcribe() — language detection pass...")
            segments, info = self._model.transcribe(
                tmp_path,
                beam_size=1,           # greedy — fastest path
                initial_prompt=prompt,
            )
            logger.debug(
                f"[TRANSCRIBE] Language detected: {info.language!r} "
                f"(probability={info.language_probability:.2f})"
            )

            logger.debug("[TRANSCRIBE] Consuming segments generator...")
            collected: list[str] = []
            for i, seg in enumerate(segments):
                logger.debug(
                    f"[TRANSCRIBE] Segment {i}: [{seg.start:.1f}s→{seg.end:.1f}s] {seg.text!r}"
                )
                collected.append(seg.text)
            text = " ".join(collected).strip()
            logger.debug(f"[TRANSCRIBE] All segments consumed ({len(collected)} total)")

        except Exception:
            logger.exception("[TRANSCRIBE] Exception inside faster-whisper")
            raise
        finally:
            try:
                os.unlink(tmp_path)
                logger.debug("[TRANSCRIBE] Temp file deleted")
            except OSError as e:
                logger.warning(f"[TRANSCRIBE] Could not delete temp file {tmp_path}: {e}")

        raw_lang = (info.language or cfg.DEFAULT_LANGUAGE).lower()
        language = _LANG_MAP.get(raw_lang, raw_lang[:2])
        return text, language

    def _transcribe_api(self, wav_bytes: bytes, prompt: str | None) -> tuple[str, str]:
        logger.debug("[TRANSCRIBE] Uploading to OpenAI Whisper API...")
        audio_file = io.BytesIO(wav_bytes)
        audio_file.name = "audio.wav"

        kwargs: dict = {
            "model": "whisper-1",
            "file": audio_file,
            "response_format": "verbose_json",
        }
        if prompt:
            kwargs["prompt"] = prompt

        response = self._client.audio.transcriptions.create(**kwargs)
        logger.debug("[TRANSCRIBE] API response received")

        text = (response.text or "").strip()
        raw_lang = (response.language or cfg.DEFAULT_LANGUAGE).lower()
        language = _LANG_MAP.get(raw_lang, raw_lang[:2])
        return text, language
