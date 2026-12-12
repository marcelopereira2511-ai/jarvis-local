"""
Jarvis — main loop (streaming pipeline).

Latência alvo: < 2 s após o utilizador parar de falar.

Pipeline por turno:
  Recorder  →  Transcriber  →  Brain.think_stream()
                                      ↓ chunks por frase
                               Speaker.speak_stream()
                               [Kokoro sintetiza N+1 enquanto N toca]

Run with:  python -m jarvis.main
"""
import sys

from loguru import logger

from jarvis.config.settings  import cfg
from jarvis.core.wake_word   import WakeWordDetector
from jarvis.core.recorder    import Recorder
from jarvis.core.transcriber import Transcriber
from jarvis.core.brain       import Brain
from jarvis.core.speaker     import Speaker
from jarvis.safety.guard     import SafetyGuard, REQUIRES_CONFIRMATION
from jarvis.safety.action_log import ActionLog
from jarvis.skills.web_search   import WebSearch
from jarvis.skills.app_launcher import AppLauncher
from jarvis.skills.file_manager import FileManager
from jarvis.skills.browser   import Browser
from jarvis.skills.computer  import Computer

# ── Logging ───────────────────────────────────────────────────
logger.remove()
logger.add(
    sys.stderr,
    level="DEBUG",
    format="<green>{time:HH:mm:ss}</green> | {level} | {message}",
)
logger.add(cfg.LOG_FILE.parent / "jarvis.log", level="DEBUG", rotation="10 MB")


# ── Skill dispatcher ──────────────────────────────────────────

def _execute_skill(
    name: str,
    args: dict,
    web: WebSearch,
    apps: AppLauncher,
    files: FileManager,
    browser: Browser,
    computer: Computer,
) -> str:
    dispatch = {
        "web_search":  lambda: web.search(args["query"]),
        "open_app":    lambda: apps.launch(args["app_name"]),
        "open_url":    lambda: browser.open_url(args["url"]),
        "read_file":   lambda: files.read(args["path"]),
        "create_file": lambda: files.create(args["path"], args["content"]),
        "delete_file": lambda: files.delete(args["path"]),
        "run_command": lambda: computer.run_command(args["command"]),
        "type_text":   lambda: computer.type_text(args["text"]),
    }
    fn = dispatch.get(name)
    if fn is None:
        return f"Unknown skill: {name}"
    return fn()


# ── Startup ───────────────────────────────────────────────────

def _init() -> tuple:
    logger.info("Initialising Jarvis...")

    transcriber = Transcriber()
    wake        = WakeWordDetector(transcriber)
    recorder    = Recorder()
    brain       = Brain()
    speaker     = Speaker()
    guard       = SafetyGuard()
    action_log  = ActionLog()

    web      = WebSearch()
    apps     = AppLauncher()
    files    = FileManager()
    browser  = Browser()
    computer = Computer()

    logger.info("All modules loaded.")
    return (
        wake, recorder, transcriber, brain, speaker,
        guard, action_log, web, apps, files, browser, computer,
    )


# ── Main loop ─────────────────────────────────────────────────

def run():
    (wake, recorder, transcriber, brain, speaker,
     guard, action_log, web, apps, files, browser, computer) = _init()

    action_count = 0
    speaker.speak("Jarvis online. Ready.", "en")

    while True:
        try:
            # ── 1. Wake word ───────────────────────────────────
            wake.listen()

            # ── 2. Acknowledge ─────────────────────────────────
            speaker.speak("Sim?", "pt")

            # ── 3. Record command ──────────────────────────────
            wav = recorder.record()
            if not wav:
                speaker.speak("Nao ouvi nada.", "pt")
                continue

            # ── 4. Transcribe ──────────────────────────────────
            text, language = transcriber.transcribe(wav)
            if not text:
                no_speech = "Nao percebi." if language == "pt" else "I didn't catch that."
                speaker.speak(no_speech, language)
                continue

            logger.info(f"User [{language}]: {text}")

            # ── 5. Stream LLM → stream TTS (pipeline paralelo) ─
            #
            # speak_stream() consome o gerador inteiramente:
            #   • chunks de texto chegam do LLM via SSE
            #   • Kokoro sintetiza cada frase numa thread separada
            #   • playback corre no thread principal em paralelo
            #
            # Após speak_stream() retornar, brain.pending_tool_call
            # está definido (ou None se foi resposta de texto simples).
            speaker.speak_stream(brain.think_stream(text, language), language)
            tool_call = brain.pending_tool_call

            # Resposta de texto pura — próximo turno
            if not tool_call:
                continue

            # ── 6. Tool call handling ──────────────────────────
            tool_name = tool_call["name"]
            tool_args = tool_call["arguments"]
            tool_id   = tool_call["id"]

            # 6a. Blacklist check
            blocked, reason = guard.is_blacklisted(tool_name, tool_args)
            if blocked:
                msg = (
                    f"Nao posso fazer isso. {reason}"
                    if language == "pt"
                    else f"I can't do that. {reason}"
                )
                speaker.speak(msg, language)
                action_log.log(tool_name, tool_args, f"BLOCKED: {reason}", language)
                continue

            # 6b. Session action limit
            if action_count >= cfg.MAX_ACTIONS_PER_SESSION:
                limit_msg = (
                    "Atingi o limite de accoes desta sessao."
                    if language == "pt"
                    else "I've reached the action limit for this session."
                )
                speaker.speak(limit_msg, language)
                continue

            # 6c. Voice confirmation for risky actions
            confirmed = True
            if tool_name in REQUIRES_CONFIRMATION:
                prompt = guard.confirmation_prompt(tool_name, tool_args, language)
                speaker.speak(prompt, language)
                confirmed = guard.listen_for_confirmation()

                if not confirmed:
                    cancel = "Cancelado." if language == "pt" else "Cancelled."
                    speaker.speak(cancel, language)
                    action_log.log(
                        tool_name, tool_args, "CANCELLED", language, confirmed=False
                    )
                    continue

            # 6d. Execute skill
            skill_result = _execute_skill(
                tool_name, tool_args, web, apps, files, browser, computer
            )
            action_count += 1
            action_log.log(tool_name, tool_args, skill_result, language, confirmed=confirmed)
            logger.info(f"Skill result: {skill_result[:80]}")

            # 6e. Feed result → stream resposta final
            speaker.speak_stream(
                brain.add_tool_result(tool_id, tool_name, skill_result, language),
                language,
            )

        except KeyboardInterrupt:
            logger.info("Shutting down...")
            speaker.speak("Ate logo.", "pt")
            break
        except Exception as e:
            logger.exception(f"Unhandled error: {e}")
            speaker.speak("Ocorreu um erro. A continuar.", "pt")
            continue


if __name__ == "__main__":
    run()
