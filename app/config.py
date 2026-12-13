from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_chat_model: str = "gpt-5-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    database_url: str = "postgresql+psycopg://assistant:assistant@localhost:5432/assistant"
    max_upload_mb: int = 20
    chunk_size: int = 1800
    chunk_overlap: int = 250
    default_top_k: int = 5
    max_top_k: int = 10


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()

