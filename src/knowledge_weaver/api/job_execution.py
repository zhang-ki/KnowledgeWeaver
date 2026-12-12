"""Job execution and ownership of in-flight handles on the API event loop."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from knowledge_weaver.core.errors import ErrorCode, KnowledgeWeaverError
from knowledge_weaver.storage.database import Database
from knowledge_weaver.storage.schema import JobRow

INVESTIGATION_CAPACITY = 4


def track_job(
    tasks: dict[str, asyncio.Task[None]],
    operations: dict[str, str],
    job_id: str,
    operation: str,
    task: asyncio.Task[None],
) -> None:
    tasks[job_id] = task
    operations[job_id] = operation

    def cleanup(done: asyncio.Task[None]) -> None:
        # A retry may already own the same id when this callback runs.
        if tasks.get(job_id) is done:
            del tasks[job_id]
            operations.pop(job_id, None)

    task.add_done_callback(cleanup)


async def execute_job(
    database: Database,
    slots: asyncio.Semaphore,
    job_id: str,
    operation: str,
    handler: Callable[[], Awaitable[dict[str, Any]]],
) -> None:
    async with slots:
        async with database.session() as session:
            row = await session.get(JobRow, job_id)
            if row is not None and row.state == "queued":
                row.state = "running"
                await session.commit()
        try:
            output = await handler()
            result: dict[str, Any] = {"operation": operation, **output}
            state = "succeeded"
        except asyncio.CancelledError:
            raise
        except KnowledgeWeaverError as exc:
            result = {"operation": operation, "error": exc.to_dict()}
            state = "failed"
        except Exception:  # noqa: BLE001
            result = {
                "operation": operation,
                "error": {
                    "code": ErrorCode.INTERNAL_ERROR.value,
                    "message": "The local job failed. Run doctor for service status.",
                    "retryable": False,
                },
            }
            state = "failed"
        async with database.session() as session:
            row = await session.get(JobRow, job_id)
            if row is not None:
                old_result = row.result or {}
                row.result = {**old_result, **result}
                row.state = state
                await session.commit()
