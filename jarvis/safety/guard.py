"""
Safety guard.
- Checks actions against the blacklist (hard block, no override).
- Asks for voice confirmation before risky actions.
"""
import json
import queue

import sounddevice as sd
from vosk import Model, KaldiRecognizer

from jarvis.config.settings import cfg
from loguru import logger

# These actions always require explicit voice confirmation
REQUIRES_CONFIRMATION: frozenset[str] = frozenset({
    "delete_file",
    "run_command",
    "create_file",
})

_YES = frozenset({"sim", "yes", "yeah", "yep", "claro", "confirmo", "ok", "okay", "sure"})
_NO  = frozenset({"nao", "no", "nope", "cancela", "cancel", "cancelar"})

# Description templates for spoken confirmation prompts
_TEMPLATES = {
    "pt": {
        "delete_file":  "apagar o ficheiro {path}",
        "run_command":  "executar o comando: {command}",
        "create_file":  "criar o ficheiro {path}",
        "open_url":     "abrir {url} no browser",
        "open_app":     "abrir a aplicacao {app_name}",
    },
    "en": {
        "delete_file":  "delete the file {path}",
        "run_command":  "run the command: {command}",
        "create_file":  "create the file {path}",
        "open_url":     "open {url} in the browser",
        "open_app":     "open the application {app_name}",
    },
}


class SafetyGuard:
    def __init__(self):
        self.blacklist = cfg.BLACKLIST
        self._model: Model | None = None   # lazy-load Vosk

    # ── Blacklist ─────────────────────────────────────────────

    def is_blacklisted(self, action: str, args: dict) -> tuple[bool, str]:
        """Returns (blocked, reason). Blocked actions are refused without confirmation."""

        # Forbidden shell patterns
        if action == "run_command":
            cmd = args.get("command", "").lower()
            for pattern in self.blacklist.get("commands", {}).get("forbidden_patterns", []):
                if pattern.lower() in cmd:
                    return True, f"Forbidden command pattern: '{pattern}'"

        # Protected filesystem paths
        if action in ("delete_file", "create_file", "read_file"):
            path = args.get("path", "").replace("/", "\\")
            for protected in self.blacklist.get("filesystem", {}).get("protected_paths", []):
                if path.lower().startswith(protected.lower()):
                    return True, f"Protected path: {protected}"

        # Protected file extensions (delete only)
        if action == "delete_file":
            path = args.get("path", "")
            for ext in self.blacklist.get("filesystem", {}).get("protected_extensions", []):
                if path.lower().endswith(ext.lower()):
                    return True, f"Protected extension: {ext}"

        # Killing protected processes
        if action == "run_command":
            cmd_lower = args.get("command", "").lower()
            if "kill" in cmd_lower or "taskkill" in cmd_lower:
                for proc in self.blacklist.get("process", {}).get("protected_processes", []):
                    if proc.lower() in cmd_lower:
                        return True, f"Protected process: {proc}"

        return False, ""

    # ── Confirmation prompt text ──────────────────────────────

    def confirmation_prompt(self, action: str, args: dict, language: str) -> str:
        """Returns the sentence Jarvis should speak to ask for confirmation."""
        lang = language if language in _TEMPLATES else "en"
        template = _TEMPLATES[lang].get(action)
        if template:
            try:
                description = template.format(**args)
            except KeyError:
                description = f"{action}"
        else:
            description = f"{action}"

        if language == "pt":
            return f"Confirmas que queres {description}? Diz sim ou nao."
        return f"Shall I {description}? Say yes or no."

    # ── Voice confirmation listener ───────────────────────────

    def listen_for_confirmation(self, timeout_seconds: float = 6.0) -> bool:
        """
        Listens for a yes/no answer.
        Returns True (confirmed) or False (denied/timeout).
        """
        model = self._get_vosk()
        rec = KaldiRecognizer(model, cfg.SAMPLE_RATE)

        q: queue.Queue = queue.Queue()
        device = cfg.AUDIO_INPUT_DEVICE_INDEX if cfg.AUDIO_INPUT_DEVICE_INDEX >= 0 else None
        max_chunks = int(timeout_seconds / 0.5)

        def callback(indata, frames, time, status):
            q.put(bytes(indata))

        with sd.RawInputStream(
            samplerate=cfg.SAMPLE_RATE,
            blocksize=int(cfg.SAMPLE_RATE * 0.5),
            device=device,
            dtype="int16",
            channels=1,
            callback=callback,
        ):
            for _ in range(max_chunks):
                data = q.get()
                if rec.AcceptWaveform(data):
                    text = json.loads(rec.Result()).get("text", "").lower()
                else:
                    text = json.loads(rec.PartialResult()).get("partial", "").lower()

                if not text:
                    continue

                logger.info(f"Confirmation heard: '{text}'")
                words = set(text.split())

                if words & _YES:
                    return True
                if words & _NO:
                    return False

        logger.info("Confirmation timeout — defaulting to NO")
        return False

    # ── Internal ──────────────────────────────────────────────

    def _get_vosk(self) -> Model:
        if self._model is None:
            self._model = Model(str(cfg.VOSK_MODEL_PATH))
        return self._model
