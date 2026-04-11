from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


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

    # Paths
    chroma_db_path: str = "./chroma_db"
    documents_path: str = "./data/documents"
    cache_path: str = "./data/cache"

    # Cache
    cache_ttl_seconds: int = 86400  # 24 hours

    # News
    news_max_results: int = 8

    # RAG
    rag_top_k: int = 5

    def resolved_chroma_db_path(self) -> Path:
        return Path(self.chroma_db_path).resolve()

    def resolved_documents_path(self) -> Path:
        return Path(self.documents_path).resolve()

    def resolved_cache_path(self) -> Path:
        p = Path(self.cache_path).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def has_alpha_vantage_key(self) -> bool:
        return bool(self.alpha_vantage_api_key) and self.alpha_vantage_api_key != "your_api_key_here"


settings = Settings()
