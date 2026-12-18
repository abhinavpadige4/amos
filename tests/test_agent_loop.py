"""Tests for agent loops."""

import pytest

from agent.agent import Agent
from agent.events import AgentEventType
from client.response import StreamEvent, StreamEventType, TextDelta
from config.config import Config
from prompts.system import get_system_prompt


class FakeContextManager:
    def __init__(self):
        self.messages = []

    def needs_compression(self):
        return False

    def get_messages(self):
        return self.messages

    def add_assistant_message(self, content, tool_calls=None):
        self.messages.append({"role": "assistant", "content": content})

    def add_user_message(self, content):
        self.messages.append({"role": "user", "content": content})

    def prune_tool_outputs(self):
        pass

    def set_latest_usage(self, usage):
        pass

    def add_usage(self, usage):
        pass


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)

    async def chat_completion(self, *args, **kwargs):
        for event in next(self.responses):
            yield event


class FakeLoopDetector:
    def record_action(self, *args, **kwargs):
        pass

    def check_for_loop(self):
        return None


class FakeSession:
    def __init__(self, responses):
        self.context_manager = FakeContextManager()
        self.client = FakeClient(responses)
        self.tool_registry = type(
            "FakeToolRegistry", (), {"get_schemas": lambda self: []}
        )()
        self.loop_detector = FakeLoopDetector()

    def increment_turn(self):
        pass


@pytest.mark.asyncio
async def test_agent_retries_model_error_without_emitting_a_false_completion():
    agent = Agent(Config(max_turns=4, allowed_tools=[]))
    agent.session = FakeSession(
        [
            [StreamEvent(type=StreamEventType.ERROR, error="temporary provider error")],
            [
                StreamEvent(
                    type=StreamEventType.TEXT_DELTA,
                    text_delta=TextDelta("Verified response"),
                ),
                StreamEvent(type=StreamEventType.MESSAGE_COMPLETE),
            ],
        ]
    )

    events = [event async for event in agent._agentic_loop()]

    assert [event.type for event in events] == [
        AgentEventType.TEXT_DELTA,
        AgentEventType.TEXT_COMPLETE,
    ]
    assert events[-1].data["content"] == "Verified response"
    retry_message = agent.session.context_manager.messages[1]["content"]
    assert "temporary provider error" in retry_message


@pytest.mark.asyncio
async def test_agent_reports_terminal_provider_error_after_bounded_retries():
    agent = Agent(Config(max_turns=4, allowed_tools=[]))
    agent.session = FakeSession(
        [
            [StreamEvent(type=StreamEventType.ERROR, error="provider unavailable")]
            for _ in range(3)
        ]
    )

    events = [event async for event in agent._agentic_loop()]

    assert [event.type for event in events] == [AgentEventType.AGENT_ERROR]
    assert "provider unavailable" in events[0].data["error"]


def test_frontend_design_playbook_is_included_for_build_sessions_only():
    build_prompt = get_system_prompt(Config())
    chat_prompt = get_system_prompt(Config(allowed_tools=[]))

    assert "Frontend Design Playbook" in build_prompt
    assert "Respect reduced-motion preferences" in build_prompt
    assert "Frontend Design Playbook" not in chat_prompt