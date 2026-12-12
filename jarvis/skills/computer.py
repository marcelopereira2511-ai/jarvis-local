"""
Direct PC control: run shell commands and type text via keyboard.
"""
import subprocess

import pyautogui

from loguru import logger

# Prevent pyautogui from throwing on fast machines
pyautogui.PAUSE = 0.05
pyautogui.FAILSAFE = True   # move mouse to top-left corner to abort


class Computer:
    def run_command(self, command: str, timeout: int = 30) -> str:
        """Runs a Windows shell command and returns stdout + stderr."""
        logger.info(f"Running command: {command}")
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                encoding="utf-8",
                errors="replace",
            )
            output = (result.stdout + result.stderr).strip()
            if not output:
                output = f"Command exited with code {result.returncode}"
            return output[:1000]  # truncate long output
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout}s"
        except Exception as e:
            return f"Error running command: {e}"

    def type_text(self, text: str) -> str:
        """Types text into the currently focused window."""
        logger.info(f"Typing: {text[:40]}...")
        try:
            pyautogui.typewrite(text, interval=0.02)
            return f"Typed: {text[:40]}"
        except Exception as e:
            return f"Error typing: {e}"
