from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "TraceMind"
    app_env: str = "dev"
    debug: bool = False

    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/tracemind",
        description="PostgreSQL async URL",
    )

    enable_llm_judge: bool = False
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    enable_redis_cache: bool = False
    redis_url: str = "redis://localhost:6379/0"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
