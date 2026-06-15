"""CLI entrypoint: input guardrail -> agentic RAG graph -> output guardrail."""
from __future__ import annotations

from .graph import answer_question
from .guardrails import Guard
from .observability import log


def main() -> None:
    guard = Guard()
    print("Agentic RAG on NVIDIA NIM. Type a question (or 'quit').\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in {"quit", "exit"}:
            break

        allowed, message = guard.check_input(question)
        if not allowed:
            print(f"\n[blocked by input guardrail] {message}\n")
            continue

        result = answer_question(question)
        answer = guard.check_output(result["answer"])

        print(f"\n{answer}\n")
        if result["sources"]:
            print(f"sources: {', '.join(s for s in result['sources'] if s)}")
        if result["rewrites"]:
            log.info("answered after %d query rewrite(s)", result["rewrites"])
        print()


if __name__ == "__main__":
    main()
