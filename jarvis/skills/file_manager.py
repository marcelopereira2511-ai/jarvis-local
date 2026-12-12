"""
File system operations: read, create, delete, move.
"""
import shutil
from pathlib import Path

from loguru import logger


class FileManager:
    def read(self, path: str) -> str:
        p = Path(path)
        if not p.exists():
            return f"File not found: {path}"
        if p.is_dir():
            files = [f.name for f in p.iterdir()]
            return f"Directory contents: {', '.join(files)}"
        try:
            content = p.read_text(encoding="utf-8", errors="replace")
            # Truncate very large files
            if len(content) > 4000:
                content = content[:4000] + "\n... [truncated]"
            return content
        except Exception as e:
            return f"Error reading {path}: {e}"

    def create(self, path: str, content: str) -> str:
        p = Path(path)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            logger.info(f"Created: {path}")
            return f"File created: {path}"
        except Exception as e:
            logger.error(f"Create failed: {e}")
            return f"Error creating {path}: {e}"

    def delete(self, path: str) -> str:
        p = Path(path)
        if not p.exists():
            return f"Not found: {path}"
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            logger.info(f"Deleted: {path}")
            return f"Deleted: {path}"
        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return f"Error deleting {path}: {e}"

    def move(self, source: str, destination: str) -> str:
        try:
            shutil.move(source, destination)
            logger.info(f"Moved: {source} -> {destination}")
            return f"Moved {source} to {destination}"
        except Exception as e:
            logger.error(f"Move failed: {e}")
            return f"Error moving {source}: {e}"
