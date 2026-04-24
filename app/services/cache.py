import json
from typing import Any

from app.core.config import get_settings


class EvaluationCache:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.memory: dict[str, Any] = {}
        self.redis = None

    async def initialize(self) -> None:
        if self.settings.enable_redis_cache:
            try:
                import redis.asyncio as redis

                self.redis = redis.from_url(self.settings.redis_url, decode_responses=True)
            except Exception:
                self.redis = None

    async def get(self, key: str) -> Any | None:
        if self.redis:
            val = await self.redis.get(key)
            return json.loads(val) if val else None
        return self.memory.get(key)

    async def set(self, key: str, value: Any) -> None:
        if self.redis:
            await self.redis.set(key, json.dumps(value), ex=3600)
            return
        self.memory[key] = value
