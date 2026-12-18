"""AMOS Agent Service - Integrates existing AI Coding Agent with FastAPI backend"""

import asyncio
import json
import uuid
from datetime import datetime
from typing import AsyncGenerator, Any

from agent.agent import Agent
from agent.events import AgentEvent, AgentEventType
from task_manager import Task, TaskEvent, TaskRepository, TaskStatus
from config.config import Config, ApprovalPolicy


class AgentService:
    """Service for invoking the existing AI Coding Agent"""
    
    def __init__(self, task_id: str, user_request: str, api_key: str | None = None,
                 base_url: str | None = None, cwd: str | None = None):
        from config.config import Config, ModelConfig, ApprovalPolicy
        
        self.task_id = task_id
        self.user_request = user_request
        self.api_key = api_key
        self.base_url = base_url
        self.cwd = cwd or "."
        self._agent: Agent | None = None
        self._running = False
        self._event_handlers: list[callable] = []
    
    def _build_config(self) -> Config:
        """Build configuration for the agent"""
        
        config_dict = {
            "max_turns": 10,
            "approval": ApprovalPolicy.YOLO,
            "cwd": self.cwd,
        }
        
        if self.api_key:
            config_dict["api_key"] = self.api_key
        if self.base_url:
            config_dict["base_url"] = self.base_url
            
        return Config(**config_dict)
    
    async def start_execution(self) -> None:
        """Start the agent execution"""
        if self._running:
            return
        
        self._running = True
        await self._execute_agent()
    
    def _emit_event(self, event_type: str, payload: dict | None = None,
                    agent_id: str | None = None, tool_name: str | None = None) -> None:
        """Emit an event to the event stream"""
        event = TaskEvent(
            event_id=str(uuid.uuid4()),
            task_id=self.task_id,
            timestamp=datetime.utcnow(),
            event_type=event_type,
            agent_id=agent_id,
            tool_name=tool_name,
            payload=json.dumps(payload) if payload else None
        )
        
        TaskRepository.add_event_from_object(event)
        
        for handler in self._event_handlers:
            try:
                handler(event)
            except Exception:
                pass
    
    async def _execute_agent(self) -> None:
        """Execute the agent with the user request"""
        
        config = self._build_config()
        agent_id = str(uuid.uuid4())
        
        TaskRepository.update_task_status(self.task_id, TaskStatus.RUNNING)
        self._emit_event("task.started", {"task_id": self.task_id})
        
        try:
            async with Agent(config) as agent:
                self._agent = agent
                self._emit_event("agent.started", {"agent_id": agent_id})
                
                final_response = None
                async for event in agent.run(self.user_request):
                    if event.type == AgentEventType.TEXT_DELTA:
                        content = event.data.get("content", "")
                        self._emit_event("agent.message", {"content": content, "partial": True})
                    
                    elif event.type == AgentEventType.TEXT_COMPLETE:
                        content = event.data.get("content", "")
                        self._emit_event("agent.message", {"content": content, "partial": False})
                        final_response = content
                    
                    elif event.type == AgentEventType.TOOL_CALL_START:
                        tool_name = event.data.get("name", "unknown")
                        self._emit_event("tool.started", {"tool_name": tool_name})
                    
                    elif event.type == AgentEventType.TOOL_CALL_COMPLETE:
                        tool_name = event.data.get("name", "unknown")
                        success = event.data.get("success", False)
                        output = event.data.get("output", "")
                        
                        if success:
                            self._emit_event("tool.completed", {
                                "tool_name": tool_name,
                                "output": output[:1000]
                            })
                        else:
                            self._emit_event("tool.failed", {
                                "tool_name": tool_name,
                                "error": event.data.get("error", "Unknown error"),
                                "output": output
                            })
                    
                    elif event.type == AgentEventType.AGENT_ERROR:
                        error = event.data.get("error", "Unknown error")
                        self._emit_event("task.failed", {"error": error})
                        return
                
                if final_response:
                    TaskRepository.update_task(
                        self.task_id,
                        status=TaskStatus.COMPLETED,
                        final_response=final_response
                    )
                    self._emit_event("task.completed", {"response": final_response})
                else:
                    TaskRepository.update_task_status(self.task_id, TaskStatus.FAILED)
                    self._emit_event("task.failed", {"error": "Agent completed without response"})
                    
        except asyncio.CancelledError:
            TaskRepository.cancel_task(self.task_id)
            self._emit_event("task.cancelled", {"reason": "User cancelled"})
        
        except Exception as e:
            TaskRepository.update_task_status(self.task_id, TaskStatus.FAILED)
            self._emit_event("task.failed", {"error": str(e)})
        
        finally:
            self._running = False
            self._agent = None
    
    def stop_execution(self) -> bool:
        """Stop the current execution"""
        if self._agent is None:
            return False
        
        # Cancel the agent execution
        self._running = False
        TaskRepository.cancel_task(self.task_id)
        self._emit_event("task.cancelled", {"reason": "User requested cancellation"})
        return True


def get_db_session():
    """Get a database session - used by repository"""
    from sqlmodel import Session
    from ambos_backend.main import engine
    return Session(engine)