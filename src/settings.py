"""Central configuration, driven entirely by environment variables / .env.

Nothing in the codebase reads os.environ directly except here, so the whole app
can be reconfigured (different models, endpoints, flags) without touching code.
"""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- NVIDIA NIM (hosted endpoints on build.nvidia.com) ---
    nvidia_api_key: str = ""
    nim_base_url: str = "https://integrate.api.nvidia.com/v1"

    # Model strings — browse build.nvidia.com/models and swap freely.
    chat_model: str = "meta/llama-3.1-8b-instruct"
    embedding_model: str = "nvidia/nv-embedqa-e5-v5"

    # --- Retrieval / vector store ---
    index_dir: str = "storage/faiss_index"
    docs_dir: str = "data/sample_docs"
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4

    # --- Agent behaviour ---
    max_query_rewrites: int = 2          # retry budget for the self-correction loop
    temperature: float = 0.1

    # --- Feature flags ---
    use_guardrails: bool = True
    guardrails_config_path: str = "config/guardrails"

    def require_key(self) -> str:
        if not self.nvidia_api_key:
            raise RuntimeError(
                "NVIDIA_API_KEY is not set. Get a free key at https://build.nvidia.com "
                "and put it in your .env file."
            )
        return self.nvidia_api_key


@lru_cache
def get_settings() -> Settings:
    return Settings()
