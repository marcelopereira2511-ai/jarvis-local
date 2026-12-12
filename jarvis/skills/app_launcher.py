"""
Opens Windows applications by name.
"""
import subprocess

from loguru import logger

# Common names (lowercase) -> Windows executable
_ALIASES: dict[str, str] = {
    "notepad":     "notepad.exe",
    "calculator":  "calc.exe",
    "calculadora": "calc.exe",
    "chrome":      "chrome.exe",
    "firefox":     "firefox.exe",
    "edge":        "msedge.exe",
    "explorer":    "explorer.exe",
    "word":        "winword.exe",
    "excel":       "excel.exe",
    "powerpoint":  "powerpnt.exe",
    "vscode":      "code.exe",
    "vs code":     "code.exe",
    "terminal":    "cmd.exe",
    "cmd":         "cmd.exe",
    "powershell":  "powershell.exe",
    "paint":       "mspaint.exe",
    "spotify":     "spotify.exe",
    "vlc":         "vlc.exe",
    "teams":       "teams.exe",
    "slack":       "slack.exe",
    "discord":     "discord.exe",
    "zoom":        "zoom.exe",
}


class AppLauncher:
    def launch(self, app_name: str) -> str:
        executable = _ALIASES.get(app_name.lower().strip(), app_name)
        logger.info(f"Launching: {executable}")

        try:
            subprocess.Popen(
                executable,
                shell=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"Opened {app_name}"
        except Exception as e:
            logger.error(f"Launch failed: {e}")
            return f"Failed to open {app_name}: {e}"
