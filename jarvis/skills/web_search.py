"""
Web search via Tavily API.
"""
from tavily import TavilyClient

from jarvis.config.settings import cfg
from loguru import logger


class WebSearch:
    def __init__(self):
        self.client = TavilyClient(api_key=cfg.TAVILY_API_KEY)

    def search(self, query: str, max_results: int = 3) -> str:
        """Returns a short plaintext summary of search results."""
        logger.info(f"Web search: {query}")

        response = self.client.search(query=query, max_results=max_results)
        results = response.get("results", [])

        if not results:
            return "No results found."

        lines = []
        for r in results:
            title   = r.get("title", "")
            content = r.get("content", "")[:250]
            lines.append(f"- {title}: {content}")

        return "\n".join(lines)
