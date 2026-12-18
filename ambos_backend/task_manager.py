"""AMOS Task Management with SQLite persistence"""

from datetime import datetime, timezone
from enum import Enum
import json
import uuid
from typing import Any
from sqlmodel import Field, SQLModel, Session, select, create_engine
from pydantic_settings import BaseSettings


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Task(SQLModel, table=True):
    """Task entity for storing execution metadata"""
    
    task_id: str = Field(primary_key=True)
    user_request: str
    status: str = Field(default=TaskStatus.PENDING.value)
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime | None = Field(default=None)
    started_at: datetime | None = Field(default=None)
    completed_at: datetime | None = Field(default=None)
    final_response: str | None = Field(default=None)
    error: str | None = Field(default=None)
    config: str | None = Field(default=None)


class TaskEvent(SQLModel, table=True):
    """Individual execution events for a task"""
    
    event_id: str = Field(primary_key=True)
    task_id: str = Field(foreign_key="task.task_id")
    timestamp: datetime = Field(default_factory=utcnow)
    event_type: str
    agent_id: str | None = None
    tool_name: str | None = None
    payload: str | None = Field(default=None)


class TaskRepository:
    """Repository for task persistence"""
    
    @classmethod
    def create_task(cls, session: Session, task_id: str, user_request: str, config_json: str | None = None) -> Task:
        task = Task(
            task_id=task_id,
            user_request=user_request,
            config=config_json,
        )
        
        session.add(task)
        session.commit()
        session.refresh(task)
        
        return task
    
    @classmethod
    def get_task(cls, session: Session, task_id: str) -> Task | None:
        return session.get(Task, task_id)
    
    @classmethod
    def update_task_status(cls, session: Session, task_id: str, status: TaskStatus | str) -> bool:
        task = session.get(Task, task_id)
        if not task:
            return False
        
        # Handle both enum and string values
        if isinstance(status, TaskStatus):
            task.status = status.value
        else:
            task.status = status
        task.updated_at = utcnow()
        if isinstance(status, TaskStatus):
            if status == TaskStatus.COMPLETED:
                task.completed_at = utcnow()
            elif status in [TaskStatus.FAILED, TaskStatus.CANCELLED]:
                task.completed_at = utcnow()
        else:
            if status == TaskStatus.COMPLETED.value:
                task.completed_at = utcnow()
            elif status in [TaskStatus.FAILED.value, TaskStatus.CANCELLED.value]:
                task.completed_at = utcnow()
        
        session.add(task)
        session.commit()
        return True
    
    @classmethod
    def add_event(cls, session: Session, task_id: str, event_type: str, payload: dict | None = None,
                  agent_id: str | None = None, tool_name: str | None = None) -> str:
        event = TaskEvent(
            event_id=str(uuid.uuid4()),
            task_id=task_id,
            event_type=event_type,
            agent_id=agent_id,
            tool_name=tool_name,
            payload=json.dumps(payload) if payload else None
        )
        
        session.add(event)
        session.commit()
        session.refresh(event)
        
        return event.event_id
    
    @classmethod
    def get_events(cls, session: Session, task_id: str) -> list[TaskEvent]:
        statement = select(TaskEvent).where(TaskEvent.task_id == task_id).order_by(TaskEvent.timestamp)
        results = session.exec(statement)
        return list(results)
    
    @classmethod
    def list_tasks(cls, session: Session) -> list[Task]:
        statement = select(Task).order_by(Task.created_at.desc())
        results = session.exec(statement)
        return list(results)
    
    @classmethod
    def update_task(cls, session: Session, task_id: str, status: TaskStatus | str | None = None, 
                    final_response: str | None = None, error: str | None = None,
                    started_at: datetime | None = None) -> Task | None:
        task = session.get(Task, task_id)
        if not task:
            return None
        
        if status:
            if isinstance(status, TaskStatus):
                task.status = status.value
            else:
                task.status = status
        if final_response is not None:
            task.final_response = final_response
        if error is not None:
            task.error = error
        if started_at:
            task.started_at = started_at
        task.updated_at = utcnow()
        if status:
            if isinstance(status, TaskStatus):
                if status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]:
                    task.completed_at = utcnow()
            elif status in [TaskStatus.COMPLETED.value, TaskStatus.FAILED.value, TaskStatus.CANCELLED.value]:
                task.completed_at = utcnow()
        
        session.add(task)
        session.commit()
        session.refresh(task)
        return task
    
    @classmethod
    def cancel_task(cls, session: Session, task_id: str) -> bool:
        return cls.update_task_status(session, task_id, TaskStatus.CANCELLED)
    
    @classmethod
    def add_event_from_object(cls, session: Session, event: TaskEvent) -> TaskEvent:
        session.add(event)
        session.commit()
        session.refresh(event)
        return event


def recover_interrupted_tasks(session: Session) -> int:
    """Mark work that cannot survive a backend restart as failed."""
    interrupted_statuses = {
        TaskStatus.PENDING.value,
        TaskStatus.RUNNING.value,
    }
    interruption_error = "AMOS restarted before this task finished."
    recovered = 0

    for task in TaskRepository.list_tasks(session):
        if task.status not in interrupted_statuses:
            continue

        TaskRepository.update_task(
            session,
            task.task_id,
            status=TaskStatus.FAILED,
            error=interruption_error,
        )
        TaskRepository.add_event(
            session,
            task.task_id,
            "task.failed",
            {"error": interruption_error, "reason": "backend_restart"},
        )
        recovered += 1

    return recovered