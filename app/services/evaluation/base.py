from abc import ABC, abstractmethod
from typing import Any


class BaseEvaluator(ABC):
    name: str

    @abstractmethod
    async def evaluate(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError
