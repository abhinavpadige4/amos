"""Tests for task recovery."""

import json

from sqlmodel import Session, SQLModel, create_engine
from sqlalchemy.pool import StaticPool

from task_manager import (
    TaskRepository,
    TaskStatus,
    recover_interrupted_tasks,
)


def test_restart_recovery_marks_only_active_tasks_failed():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)

    with Session(engine) as session:
        for task_id in ("pending-task", "running-task", "completed-task"):
            TaskRepository.create_task(session, task_id, "test request")

        TaskRepository.update_task_status(
            session, "running-task", TaskStatus.RUNNING
        )
        TaskRepository.update_task(
            session,
            "completed-task",
            status=TaskStatus.COMPLETED,
            final_response="already completed",
        )

        assert recover_interrupted_tasks(session) == 2

        pending = TaskRepository.get_task(session, "pending-task")
        running = TaskRepository.get_task(session, "running-task")
        completed = TaskRepository.get_task(session, "completed-task")

        assert pending.status == TaskStatus.FAILED.value
        assert pending.error == "AMOS restarted before this task finished."
        assert running.status == TaskStatus.FAILED.value
        assert completed.status == TaskStatus.COMPLETED.value
        assert completed.final_response == "already completed"

        for task_id in ("pending-task", "running-task"):
            events = TaskRepository.get_events(session, task_id)
            assert len(events) == 1
            assert events[0].event_type == "task.failed"
            assert json.loads(events[0].payload)["reason"] == "backend_restart"