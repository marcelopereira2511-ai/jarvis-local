"""
Jarvis Setup - corre uma vez antes de arrancar o assistente.

    python setup.py

O script:
  1. Verifica a versao de Python (>= 3.10)
  2. Instala as dependencias do requirements.txt
  3. Cria as pastas necessarias (models/, logs/)
  4. Descarrega o modelo Vosk (wake word, ~40 MB)
  5. Descarrega os modelos Kokoro TTS (ONNX + vozes, ~330 MB)
  6. Verifica se o .env existe (copia .env.example se nao existir)
"""

import sys
import os
import subprocess
import zipfile
import shutil
from pathlib import Path
from urllib.request import urlretrieve
from urllib.error import URLError

# Forcar UTF-8 no stdout do Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ── Caminhos ──────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
MODELS_DIR  = ROOT / "models"
LOGS_DIR    = ROOT / "logs"
ENV_FILE    = ROOT / ".env"
ENV_EXAMPLE = ROOT / ".env.example"

# ── Ficheiros a descarregar ────────────────────────────────────
VOSK_URL      = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
VOSK_ZIP      = MODELS_DIR / "vosk-model-small-en-us-0.15.zip"
VOSK_MODEL    = MODELS_DIR / "vosk-model-small-en-us-0.15"

KOKORO_BASE   = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_ONNX   = MODELS_DIR / "kokoro-v1.0.onnx"
KOKORO_VOICES = MODELS_DIR / "voices-v1.0.bin"

# ── Helpers ───────────────────────────────────────────────────

def header(text: str):
    print(f"\n{'-' * 52}")
    print(f"  {text}")
    print('-' * 52)


def ok(text: str):
    print(f"  [OK]   {text}")


def skip(text: str):
    print(f"  [--]   {text} (ja existe, ignorado)")


def fail(text: str):
    print(f"  [ERRO] {text}", file=sys.stderr)


def progress_hook(block_num: int, block_size: int, total_size: int):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(downloaded * 100 / total_size, 100)
        bar = int(pct / 2)
        filled = "#" * bar
        empty  = "." * (50 - bar)
        print(f"\r    [{filled}{empty}] {pct:5.1f}%", end="", flush=True)
    else:
        mb = downloaded / 1_048_576
        print(f"\r    {mb:.1f} MB descarregados...", end="", flush=True)


def download(url: str, dest: Path, label: str):
    print(f"  Descarregar {label}...")
    try:
        urlretrieve(url, dest, reporthook=progress_hook)
        print()
        ok(f"{label} ({dest.stat().st_size / 1_048_576:.1f} MB)")
    except URLError as e:
        print()
        fail(f"Falha ao descarregar {label}: {e}")
        sys.exit(1)


# ── Passos ────────────────────────────────────────────────────

def check_python():
    header("1/6  Verificar versao de Python")
    v = sys.version_info
    if v < (3, 10):
        fail(f"Python >= 3.10 necessario. Versao actual: {v.major}.{v.minor}")
        sys.exit(1)
    ok(f"Python {v.major}.{v.minor}.{v.micro}")


def install_dependencies():
    header("2/6  Instalar dependencias")
    req = ROOT / "requirements.txt"
    if not req.exists():
        fail("requirements.txt nao encontrado.")
        sys.exit(1)
    print("  pip install -r requirements.txt")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(req), "--quiet"],
        capture_output=False,
    )
    if result.returncode != 0:
        fail("pip falhou. Corre manualmente: pip install -r requirements.txt")
        sys.exit(1)
    ok("Dependencias instaladas")

    print("  pip install misaki[en]")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "misaki[en]", "--quiet"],
        capture_output=False,
    )
    ok("misaki[en] instalado")


def create_dirs():
    header("3/6  Criar pastas")
    for d in [MODELS_DIR, LOGS_DIR]:
        d.mkdir(exist_ok=True)
        ok(str(d.relative_to(ROOT)))


def setup_vosk():
    header("4/6  Modelo Vosk (wake word)")
    if VOSK_MODEL.exists():
        skip(str(VOSK_MODEL.relative_to(ROOT)))
        return

    download(VOSK_URL, VOSK_ZIP, "vosk-model-small-en-us-0.15.zip")

    print("  A extrair...")
    with zipfile.ZipFile(VOSK_ZIP, "r") as z:
        z.extractall(MODELS_DIR)
    VOSK_ZIP.unlink()
    ok("Modelo Vosk extraido")


def setup_kokoro():
    header("5/6  Modelos Kokoro TTS")

    if not KOKORO_ONNX.exists():
        download(f"{KOKORO_BASE}/kokoro-v1.0.onnx", KOKORO_ONNX, "kokoro-v1.0.onnx")
    else:
        skip("kokoro-v1.0.onnx")

    if not KOKORO_VOICES.exists():
        download(f"{KOKORO_BASE}/voices-v1.0.bin", KOKORO_VOICES, "voices-v1.0.bin")
    else:
        skip("voices-v1.0.bin")


def check_env():
    header("6/6  Ficheiro .env")
    if ENV_FILE.exists():
        ok(".env encontrado")
    else:
        shutil.copy(ENV_EXAMPLE, ENV_FILE)
        print()
        print("  ATENCAO: .env criado a partir de .env.example")
        print("  Abre o ficheiro e preenche as tuas API keys:")
        print("    OPENROUTER_API_KEY=")
        print("    OPENAI_API_KEY=")
        print("    TAVILY_API_KEY=")


def summary():
    print(f"\n{'=' * 52}")
    print("  Setup concluido!")
    print()
    print("  Proximos passos:")
    print("    1. Preenche as API keys em .env  (se ainda nao fizeste)")
    print("    2. python -m jarvis.main          (arrancar o Jarvis)")
    print('=' * 52)


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  Jarvis - Setup inicial")
    check_python()
    install_dependencies()
    create_dirs()
    setup_vosk()
    setup_kokoro()
    check_env()
    summary()
