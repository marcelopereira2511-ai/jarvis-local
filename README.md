# Jarvis (local voice assistant)

An offline-first desktop voice assistant in Python. It listens for a wake word,
transcribes speech, answers with an LLM, speaks back with a local TTS voice, and
can perform a small set of safe actions on the computer.

> Portfolio copy of a personal project. Bring your own API keys (see
> `.env.example`); run `python setup.py` once to fetch the local models.

## How it works

- **Wake word** — Vosk, fully offline, listens for “jarvis”.
- **Speech-to-text** — OpenAI Whisper API.
- **Reasoning** — an LLM via OpenRouter.
- **Text-to-speech** — Kokoro (local ONNX voices, EN/PT).
- **Web search** — Tavily.
- **Actions** — limited PC control (e.g. screenshots), with a safety layer and
  a configurable action limit per session.

## Project layout

```
jarvis/
  core/     # audio loop, STT, LLM, TTS
  skills/   # actions the assistant can take
  safety/   # guardrails and blacklist
  config/
tests/
setup.py    # checks Python, installs deps, downloads Vosk + Kokoro models
```

## Getting started

```bash
python setup.py              # Python >= 3.10; downloads models into models/
cp .env.example .env         # add your OpenRouter / OpenAI / Tavily keys
python -m jarvis.main
```

## Notes

Cleaned, standalone copy for public viewing — the downloaded models (`models/`),
runtime logs and environment file are not included; `setup.py` recreates the
models locally.
