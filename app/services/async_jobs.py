import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any


class AsyncJobStore:
    def __init__(self) -> None:
        self.jobs: dict[str, dict[str, Any]] = {}

    def create(self) -> str:
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = {"status": "queued", "result": None, "error": None}
        return job_id

    def launch(self, job_id: str, coro_factory: Callable[[], Awaitable[Any]]) -> None:
        async def _runner() -> None:
            self.jobs[job_id]["status"] = "running"
            try:
                result = await coro_factory()
                self.jobs[job_id]["status"] = "completed"
                self.jobs[job_id]["result"] = result
            except Exception as exc:  # noqa: BLE001
                self.jobs[job_id]["status"] = "failed"
                self.jobs[job_id]["error"] = str(exc)

        asyncio.create_task(_runner())

    def get(self, job_id: str) -> dict[str, Any] | None:
        return self.jobs.get(job_id)
