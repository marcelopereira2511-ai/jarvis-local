"""
Opens URLs in the default browser.
"""
import webbrowser

from loguru import logger


class Browser:
    def open_url(self, url: str) -> str:
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        logger.info(f"Opening URL: {url}")
        webbrowser.open(url)
        return f"Opened {url}"
