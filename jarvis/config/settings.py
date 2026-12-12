"""
Carrega todas as configurações a partir de .env e constantes do projecto.
Importar: from jarvis.config.settings import cfg
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import yaml

# ── Caminhos base ─────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parents[2]   # JarvisLocal/
ENV_FILE   = ROOT_DIR / ".env"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR   = ROOT_DIR / "logs"
BLACKLIST_FILE = ROOT_DIR / "jarvis" / "config" / "blacklist.yaml"

load_dotenv(ENV_FILE)


def _require(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"Variável de ambiente obrigatória não definida: {key}\n"
            f"Copia .env.example para .env e preenche os valores."
        )
    return value


def _load_blacklist() -> dict:
    with open(BLACKLIST_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class Config:
    # ── API Keys ──────────────────────────────────────────────
    OPENROUTER_API_KEY: str  = ""
    OPENAI_API_KEY: str      = ""
    TAVILY_API_KEY: str      = ""

    # ── Modelos ───────────────────────────────────────────────
    CLAUDE_MODEL: str          = "anthropic/claude-sonnet-4-6"
    WHISPER_MODEL: str         = "small"              # usado pelo faster-whisper local
    WHISPER_LOCAL: bool        = False               # True=local faster-whisper, False=OpenAI API
    WHISPER_DEVICE: str        = "cpu"               # "cuda" se tiveres GPU NVIDIA
    WHISPER_COMPUTE_TYPE: str  = "int8"              # "float16" para GPU, "int8" para CPU

    # ── Kokoro TTS ────────────────────────────────────────────
    KOKORO_VOICE_EN: str    = "bm_george"
    KOKORO_VOICE_PT: str    = "bm_george"
    KOKORO_SPEED: float     = 1.0
    KOKORO_MODEL_PATH: Path  = MODELS_DIR / "kokoro-v1.0.onnx"
    KOKORO_VOICES_PATH: Path = MODELS_DIR / "voices-v1.0.bin"

    # ── Vosk Wake Word ────────────────────────────────────────
    VOSK_MODEL_PATH: Path  = MODELS_DIR / "vosk-model-small-en-us-0.15"
    VOSK_WAKE_WORD: str    = "jarvis"

    # ── Áudio ─────────────────────────────────────────────────
    AUDIO_INPUT_DEVICE_INDEX: int   = -1
    AUDIO_OUTPUT_DEVICE_INDEX: int  = -1
    SILENCE_TIMEOUT_SECONDS: float  = 1.2
    SILENCE_THRESHOLD: float        = 0.05
    SAMPLE_RATE: int                = 16000   # Hz — exigido pelo Whisper e Vosk

    # ── Segurança ─────────────────────────────────────────────
    MAX_ACTIONS_PER_SESSION: int = 20
    LOG_FILE: Path               = LOGS_DIR / "actions.jsonl"

    # ── Idiomas suportados ────────────────────────────────────
    SUPPORTED_LANGUAGES: list[str] = ["pt", "en"]
    DEFAULT_LANGUAGE: str          = "pt"

    # ── Sistema (Claude) ──────────────────────────────────────
    SYSTEM_PROMPT_PT = (
        "És o Jarvis, um assistente pessoal local a correr no PC do Marcelo. "
        "Quando o utilizador fala português, respondes em português europeu. "
        "Quando fala inglês, respondes em inglês. "
        "Nunca mistures idiomas na mesma resposta. "
        "Antes de executar qualquer acção no computador, pedes confirmação em voz alta. "
        "És conciso, directo e útil."
    )

    # ── Blacklist ─────────────────────────────────────────────
    BLACKLIST: dict = {}

    def __init__(self):
        self.OPENROUTER_API_KEY = _require("OPENROUTER_API_KEY")
        self.OPENAI_API_KEY     = _require("OPENAI_API_KEY")
        self.TAVILY_API_KEY     = _require("TAVILY_API_KEY")

        self.CLAUDE_MODEL         = os.getenv("CLAUDE_MODEL",         self.CLAUDE_MODEL)
        self.WHISPER_MODEL        = os.getenv("WHISPER_MODEL",        self.WHISPER_MODEL)
        self.WHISPER_LOCAL        = os.getenv("WHISPER_LOCAL",        "true").lower() != "false"
        self.WHISPER_DEVICE       = os.getenv("WHISPER_DEVICE",       self.WHISPER_DEVICE)
        self.WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", self.WHISPER_COMPUTE_TYPE)

        self.KOKORO_VOICE_EN = os.getenv("KOKORO_VOICE_EN", self.KOKORO_VOICE_EN)
        self.KOKORO_VOICE_PT = os.getenv("KOKORO_VOICE_PT", self.KOKORO_VOICE_PT)
        self.KOKORO_SPEED    = float(os.getenv("KOKORO_SPEED", self.KOKORO_SPEED))

        self.VOSK_MODEL_PATH = Path(os.getenv("VOSK_MODEL_PATH", str(self.VOSK_MODEL_PATH)))
        self.VOSK_WAKE_WORD  = os.getenv("VOSK_WAKE_WORD", self.VOSK_WAKE_WORD).lower()

        self.AUDIO_INPUT_DEVICE_INDEX  = int(os.getenv("AUDIO_INPUT_DEVICE_INDEX",  self.AUDIO_INPUT_DEVICE_INDEX))
        self.AUDIO_OUTPUT_DEVICE_INDEX = int(os.getenv("AUDIO_OUTPUT_DEVICE_INDEX", self.AUDIO_OUTPUT_DEVICE_INDEX))
        self.SILENCE_TIMEOUT_SECONDS   = float(os.getenv("SILENCE_TIMEOUT_SECONDS", self.SILENCE_TIMEOUT_SECONDS))
        self.SILENCE_THRESHOLD         = float(os.getenv("SILENCE_THRESHOLD",       self.SILENCE_THRESHOLD))

        self.MAX_ACTIONS_PER_SESSION = int(os.getenv("MAX_ACTIONS_PER_SESSION", self.MAX_ACTIONS_PER_SESSION))
        self.LOG_FILE = Path(os.getenv("LOG_FILE", str(self.LOG_FILE)))

        LOGS_DIR.mkdir(exist_ok=True)
        self.BLACKLIST = _load_blacklist()


cfg = Config()
