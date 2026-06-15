"""The agentic RAG graph (Corrective-RAG / CRAG pattern) built with LangGraph.

State machine:

    retrieve -> grade_documents -> [relevant?] --yes--> generate -> END
                                          |
                                          no (under retry budget)
                                          v
                                   transform_query -> retrieve (loop)

The grading + query-rewrite loop is what makes this *agentic*: the system
inspects its own retrieval quality and self-corrects rather than blindly
answering from whatever came back.
"""
from __future__ import annotations

from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from .llm import get_chat_model
from .observability import span
from .retriever import get_retriever
from .settings import get_settings


class GraphState(TypedDict):
    question: str          # current (possibly rewritten) query
    original_question: str  # what the user actually asked
    documents: list[Document]
    generation: str
    rewrites: int


# --- prompts -----------------------------------------------------------------

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a grader assessing whether a retrieved document is relevant "
            "to a user question. Answer with a single word: 'yes' or 'no'.",
        ),
        ("human", "Question: {question}\n\nDocument:\n{document}"),
    ]
)

GENERATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. Answer the question using ONLY the "
            "provided context. If the context does not contain the answer, say "
            "you don't have enough information. Be concise and cite sources by "
            "their filename.",
        ),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ]
)

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user question to be a better search query for a vector "
            "database. Return only the rewritten query, nothing else.",
        ),
        ("human", "{question}"),
    ]
)


# --- nodes -------------------------------------------------------------------

def _format_context(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source', '?')}]\n{d.page_content}" for d in docs
    )


def retrieve(state: GraphState) -> GraphState:
    with span("retrieve") as a:
        docs = get_retriever().invoke(state["question"])
        a["n_docs"] = len(docs)
    return {**state, "documents": docs}


def grade_documents(state: GraphState) -> GraphState:
    chain = GRADE_PROMPT | get_chat_model(temperature=0) | StrOutputParser()
    kept: list[Document] = []
    with span("grade_documents") as a:
        for d in state["documents"]:
            verdict = chain.invoke(
                {"question": state["question"], "document": d.page_content}
            )
            if verdict.strip().lower().startswith("yes"):
                kept.append(d)
        a["kept"] = len(kept)
    return {**state, "documents": kept}


def transform_query(state: GraphState) -> GraphState:
    chain = REWRITE_PROMPT | get_chat_model(temperature=0) | StrOutputParser()
    with span("transform_query") as a:
        new_q = chain.invoke({"question": state["question"]}).strip()
        a["rewrite"] = state["rewrites"] + 1
    return {**state, "question": new_q, "rewrites": state["rewrites"] + 1}


def generate(state: GraphState) -> GraphState:
    chain = GENERATE_PROMPT | get_chat_model() | StrOutputParser()
    with span("generate") as a:
        answer = chain.invoke(
            {
                "question": state["original_question"],
                "context": _format_context(state["documents"]),
            }
        )
        a["chars"] = len(answer)
    return {**state, "generation": answer}


# --- conditional edge --------------------------------------------------------

def decide(state: GraphState) -> str:
    s = get_settings()
    if state["documents"]:
        return "generate"
    if state["rewrites"] < s.max_query_rewrites:
        return "transform_query"
    return "generate"  # give up rewriting; answer with what we have (likely "no info")


# --- assembly ----------------------------------------------------------------

def build_graph():
    g = StateGraph(GraphState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("transform_query", transform_query)
    g.add_node("generate", generate)

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents",
        decide,
        {"generate": "generate", "transform_query": "transform_query"},
    )
    g.add_edge("transform_query", "retrieve")
    g.add_edge("generate", END)
    return g.compile()


def answer_question(question: str) -> dict:
    graph = build_graph()
    final = graph.invoke(
        {
            "question": question,
            "original_question": question,
            "documents": [],
            "generation": "",
            "rewrites": 0,
        }
    )
    return {
        "answer": final["generation"],
        "sources": [d.metadata.get("source") for d in final["documents"]],
        "rewrites": final["rewrites"],
    }
