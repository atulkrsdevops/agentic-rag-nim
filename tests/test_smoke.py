"""Smoke tests that run offline (no API key, no network) so CI stays green.

They verify the graph assembles and config loads — the things that break on a
refactor — without making paid/networked NIM calls.
"""
from __future__ import annotations


def test_settings_load():
    from src.settings import get_settings

    s = get_settings()
    assert s.nim_base_url.startswith("https://")
    assert s.top_k > 0
    assert s.max_query_rewrites >= 0


def test_graph_compiles():
    from src.graph import build_graph

    graph = build_graph()
    assert graph is not None


def test_decide_logic():
    from langchain_core.documents import Document

    from src.graph import decide

    base = {"documents": [], "rewrites": 0, "question": "q", "original_question": "q",
            "generation": ""}
    # no docs, budget left -> rewrite
    assert decide(base) == "transform_query"
    # docs present -> generate
    assert decide({**base, "documents": [Document(page_content="x")]}) == "generate"
