"""
Claude via OpenRouter — streaming.

think_stream()      → generator de chunks de texto (por frase);
                      após exaustão, self.pending_tool_call está disponível.
add_tool_result()   → generator de chunks de texto com a resposta final.
"""
import json
import re
from typing import Any, Generator

import httpx

from jarvis.config.settings import cfg
from loguru import logger

_API_URL = "https://openrouter.ai/api/v1/chat/completions"
_HEADERS = {
    "Authorization": f"Bearer {cfg.OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://github.com/jarvis-local",
    "X-Title": "Jarvis Local",
}

# Divide o stream em frases completas para o TTS
# Divide após  .  !  ?  …  seguidos de espaço
_SENTENCE_RE = re.compile(r"(?<=[.!?…])\s+")

# ── Tool definitions (OpenAI format) ─────────────────────────
TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for up-to-date information.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_app",
            "description": "Open an application on the Windows PC.",
            "parameters": {
                "type": "object",
                "properties": {"app_name": {"type": "string"}},
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_url",
            "description": "Open a URL in the default browser.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the text contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": "Create or overwrite a file with given text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path":    {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_file",
            "description": "Delete a file or folder. Always requires user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a Windows shell command via cmd. Always requires user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Type text into the currently focused window using the keyboard.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
]

_SYSTEM_BASE = (
    "You are Jarvis, a personal voice assistant running locally on Marcelo's Windows PC. "
    "Your responses will be spoken aloud via text-to-speech, so be concise and direct. "
    "Before calling any tool that modifies the system (create_file, delete_file, run_command), "
    "tell the user what you are about to do so the safety system can ask for confirmation."
)

_LANG_INSTRUCTION = {
    "pt": (
        "LANGUAGE RULE (mandatory): The user is speaking EUROPEAN PORTUGUESE. "
        "You MUST respond entirely in European Portuguese. "
        "Do NOT use any English words, phrases, or sentences in your reply. "
        "If you are uncertain about a term, use the Portuguese equivalent."
    ),
    "en": (
        "LANGUAGE RULE (mandatory): The user is speaking ENGLISH. "
        "You MUST respond entirely in English. "
        "Do NOT use any Portuguese words, phrases, or sentences in your reply."
    ),
}


def _yield_sentences(
    text_buffer: str, chunk: str
) -> tuple[list[str], str]:
    """
    Appends chunk to buffer; returns (sentences_to_speak, new_buffer).
    Splits only at sentence-ending punctuation followed by whitespace,
    so partial sentences stay buffered until complete.
    """
    text_buffer += chunk
    parts = _SENTENCE_RE.split(text_buffer)
    if len(parts) == 1:
        return [], text_buffer
    complete = [s.strip() for s in parts[:-1] if s.strip()]
    return complete, parts[-1]


class Brain:
    def __init__(self):
        self.history: list[dict] = []
        self._client = httpx.Client(timeout=60.0)
        self.pending_tool_call: dict | None = None

    # ── Public API ────────────────────────────────────────────

    def think_stream(
        self, user_text: str, language: str
    ) -> Generator[str, None, None]:
        """
        Streams Claude's reply sentence by sentence.
        Yields str chunks ready for TTS.
        After the generator is exhausted, check self.pending_tool_call.
        """
        self.pending_tool_call = None
        self.history.append({"role": "user", "content": user_text})

        lang_rule = _LANG_INSTRUCTION.get(language, _LANG_INSTRUCTION["pt"])
        payload: dict[str, Any] = {
            "model":      cfg.CLAUDE_MODEL,
            "messages":   [
                {"role": "system", "content": f"{_SYSTEM_BASE}\n\n{lang_rule}"},
                *self.history,
            ],
            "max_tokens": 1024,
            "stream":     True,
            "tools":      TOOLS,
        }

        text_buffer = ""
        full_text   = ""
        tool_acc: dict | None = None   # accumulates streaming tool-call JSON

        with self._client.stream("POST", _API_URL, headers=_HEADERS, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:]
                if raw == "[DONE]":
                    break
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                if "error" in event:
                    raise RuntimeError(f"OpenRouter error: {event['error']}")

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {})

                # ── Text content ──────────────────────────────
                content = delta.get("content") or ""
                if content:
                    full_text += content
                    sentences, text_buffer = _yield_sentences(text_buffer, content)
                    for s in sentences:
                        yield s

                # ── Tool call accumulation ────────────────────
                for tc_delta in delta.get("tool_calls") or []:
                    fn = tc_delta.get("function", {})
                    if tool_acc is None:
                        tool_acc = {
                            "id":        tc_delta.get("id", ""),
                            "name":      fn.get("name", ""),
                            "arguments": fn.get("arguments", ""),
                        }
                    else:
                        tool_acc["arguments"] += fn.get("arguments", "")

        # Flush remainder
        remainder = text_buffer.strip()
        if remainder:
            full_text += remainder
            yield remainder

        # Build assistant history message
        assistant_msg: dict[str, Any] = {
            "role":    "assistant",
            "content": full_text or None,
        }
        if tool_acc:
            self.pending_tool_call = {
                "id":        tool_acc["id"],
                "name":      tool_acc["name"],
                "arguments": json.loads(tool_acc["arguments"]),
            }
            assistant_msg["content"] = None
            assistant_msg["tool_calls"] = [{
                "id":       tool_acc["id"],
                "type":     "function",
                "function": {
                    "name":      tool_acc["name"],
                    "arguments": tool_acc["arguments"],
                },
            }]

        self.history.append(assistant_msg)
        logger.debug(f"Stream done. tool_call={'yes' if tool_acc else 'no'}")

    def add_tool_result(
        self, tool_call_id: str, tool_name: str, result: str, language: str = "pt"
    ) -> Generator[str, None, None]:
        """
        Appends tool result to history and streams Claude's follow-up response.
        Yields sentence chunks ready for TTS.
        """
        self.history.append({
            "role":         "tool",
            "tool_call_id": tool_call_id,
            "name":         tool_name,
            "content":      result,
        })

        lang_rule = _LANG_INSTRUCTION.get(language, _LANG_INSTRUCTION["pt"])
        payload: dict[str, Any] = {
            "model":      cfg.CLAUDE_MODEL,
            "messages":   [
                {"role": "system", "content": f"{_SYSTEM_BASE}\n\n{lang_rule}"},
                *self.history,
            ],
            "max_tokens": 1024,
            "stream":     True,
        }

        text_buffer = ""
        full_text   = ""

        with self._client.stream("POST", _API_URL, headers=_HEADERS, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                raw = line[6:]
                if raw == "[DONE]":
                    break
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                choices = event.get("choices") or []
                if not choices:
                    continue
                content = choices[0].get("delta", {}).get("content") or ""
                if content:
                    full_text += content
                    sentences, text_buffer = _yield_sentences(text_buffer, content)
                    for s in sentences:
                        yield s

        remainder = text_buffer.strip()
        if remainder:
            full_text += remainder
            yield remainder

        self.history.append({"role": "assistant", "content": full_text})

    def clear(self):
        self.history.clear()
        self.pending_tool_call = None
