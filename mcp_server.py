"""MCP server, so AI assistants can search the labels as a tool. No API key needed.

Run with: python mcp_server.py
"""

from __future__ import annotations

from mcp.server import MCPServer

from pharma.search import get_search

server = MCPServer("pharma-label-assistant")


@server.tool()
def list_drugs() -> list[str]:
    """List the medicines whose FDA labels can be searched."""
    return sorted(get_search().labels)


@server.tool()
def search_drug_labels(question: str, max_passages: int = 6) -> list[dict]:
    """Search official FDA drug labels. The question must name at least one listed medicine.

    Returns the best matching passages with their section and source link. An empty list means
    no listed medicine was named or nothing matched. This is not medical advice.
    """
    passages = get_search().search(question, k=min(max(max_passages, 1), 12))
    return [
        {"drug": p.drug, "section": p.section, "text": p.text, "source": p.url} for p in passages
    ]


if __name__ == "__main__":
    server.run()
