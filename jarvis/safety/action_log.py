"""
Logs every Jarvis action to a JSONL file (one JSON object per line).
"""
import json
from datetime import datetime

from jarvis.config.settings import cfg
from loguru import logger


class ActionLog:
    def __init__(self):
        cfg.LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Action log: {cfg.LOG_FILE}")

    def log(
        self,
        action: str,
        arguments: dict,
        outcome: str,
        language: str = "en",
        confirmed: bool | None = None,
    ) -> None:
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "action":    action,
            "arguments": arguments,
            "outcome":   outcome,
            "language":  language,
            "confirmed": confirmed,
        }
        with open(cfg.LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        logger.debug(f"Logged: [{action}] -> {outcome[:60]}")
