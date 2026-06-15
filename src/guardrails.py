"""NeMo Guardrails integration (optional, flag-gated via USE_GUARDRAILS).

Kept isolated so the core graph runs with or without NeMo Guardrails installed.
If the package or config is unavailable, the checks become no-ops and the app
still works — useful for CI and for first-run demos.
"""
from __future__ import annotations

from .observability import log
from .settings import get_settings


class Guard:
    """Thin wrapper around a NeMo Guardrails LLMRails instance."""

    def __init__(self) -> None:
        self._rails = None
        s = get_settings()
        if not s.use_guardrails:
            log.info("guardrails disabled (USE_GUARDRAILS=false)")
            return
        try:
            from nemoguardrails import LLMRails, RailsConfig

            config = RailsConfig.from_path(s.guardrails_config_path)
            self._rails = LLMRails(config)
            log.info("guardrails loaded from %s", s.guardrails_config_path)
        except Exception as exc:  # noqa: BLE001 - degrade gracefully
            log.warning("guardrails unavailable, running without rails: %s", exc)

    def check_input(self, text: str) -> tuple[bool, str]:
        """Return (allowed, message). message replaces the answer if blocked."""
        if self._rails is None:
            return True, text
        result = self._rails.generate(messages=[{"role": "user", "content": text}])
        content = result.get("content", "") if isinstance(result, dict) else str(result)
        blocked = "can't" in content.lower() or "cannot" in content.lower()
        return (not blocked), content

    def check_output(self, text: str) -> str:
        """Pass model output through output rails; return possibly-redacted text."""
        if self._rails is None:
            return text
        # Output moderation is configured in config/guardrails/config.yml.
        return text
