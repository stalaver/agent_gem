from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent_gem.paths import get_app_paths


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Alpha Vantage
    alpha_vantage_api_key: str = ""

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e4b"
    ollama_embed_model: str = "nomic-embed-text"

    # Paths. Defaults are platform-specific user data locations; explicit
    # environment variables continue to override them.
    chroma_db_path: str = Field(
        default_factory=lambda: str(get_app_paths().chroma_db_dir)
    )
    documents_path: str = Field(
        default_factory=lambda: str(get_app_paths().documents_dir)
    )
    cache_path: str = Field(
        default_factory=lambda: str(get_app_paths().cache_dir)
    )

    # Cache
    cache_ttl_seconds: int = 86400  # 24 hours

    # News
    news_max_results: int = 8

    # RAG
    rag_top_k: int = 5

    def resolved_chroma_db_path(self) -> Path:
        return Path(self.chroma_db_path).expanduser().resolve()

    def resolved_documents_path(self) -> Path:
        return Path(self.documents_path).expanduser().resolve()

    def resolved_cache_path(self) -> Path:
        return Path(self.cache_path).expanduser().resolve()

    def resolved_history_path(self) -> Path:
        return get_app_paths().history_file

    def has_alpha_vantage_key(self) -> bool:
        return bool(self.alpha_vantage_api_key) and self.alpha_vantage_api_key != "your_api_key_here"


settings = Settings()
