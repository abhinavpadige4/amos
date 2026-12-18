"""End-to-end API tests for AMOS backend.

Tests cover:
- Task creation and execution
- Health check endpoint
- Task listing and retrieval

These tests require a running AMOS server on http://127.0.0.1:8000

To start the server:
    python ambos_backend/main.py
"""

import json
import time
import urllib.request
import urllib.error
import pytest

API_BASE = "http://127.0.0.1:8000/api/v1"
HEALTH_URL = "http://127.0.0.1:8000/health"


def make_request(endpoint, method="GET", data=None, timeout=30):
    """Make HTTP request to AMOS API."""
    url = f"{API_BASE}{endpoint}" if not endpoint.startswith("/api/") else endpoint
    headers = {"Content-Type": "application/json"}
    
    if data:
        body = json.dumps(data).encode("utf-8")
    else:
        body = None
    
    req = urllib.request.Request(url, data=body, headers=headers, method=method)

    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_for_server(max_wait=30):
    """Wait for server to become available."""
    start = time.time()
    while time.time() - start < max_wait:
        try:
            urllib.request.urlopen(HEALTH_URL, timeout=2)
            return True
        except (urllib.error.URLError, ConnectionRefusedError):
            time.sleep(0.5)
    return False


@pytest.fixture(scope="module", autouse=True)
def ensure_server():
    """Ensure server is running before tests."""
    if not wait_for_server():
        pytest.fail("Server not running on http://127.0.0.1:8000. Start with: python -m uvicorn main:app --host 127.0.0.1 --port 8000")


class TestHealthCheck:
    """Tests for health endpoint."""

    def test_health_check_returns_200(self):
        """Server health check should return 200."""
        response = urllib.request.urlopen(HEALTH_URL, timeout=5)
        assert response.status == 200


class TestTaskCreation:
    """Tests for creating and managing tasks."""

    def test_create_task_returns_task_id(self):
        """Creating a task should return a task ID and pending status."""
        data = {
            "user_request": "Create a test file",
            "mode": "task",
            "max_turns": 10,
        }
        try:
            response = make_request("/tasks", "POST", data)
            assert "id" in response
            assert response["status"] == "pending"
            assert response["user_request"] == "Create a test file"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                pytest.skip("Rate limited - server at capacity")
            raise

    def test_create_task_returns_workspace_path(self):
        """Creating a task should return a workspace_path."""
        data = {
            "user_request": "Create a calculator",
            "mode": "task",
        }
        try:
            response = make_request("/tasks", "POST", data)
            assert "workspace_path" in response
        except urllib.error.HTTPError as e:
            if e.code == 429:
                pytest.skip("Rate limited - server at capacity")
            raise


class TestTaskRetrieval:
    """Tests for retrieving task information."""

    def test_list_tasks_returns_list(self):
        """List all tasks should return a list."""
        tasks = make_request("/tasks")
        assert isinstance(tasks, list)

    def test_get_task_by_id(self):
        """Get a task by ID should return task details."""
        # Create a task first (skip if rate limited)
        create_data = {"user_request": "Test task retrieval"}
        try:
            created = make_request("/tasks", "POST", create_data)
            task_id = created["id"]

            task = make_request(f"/tasks/{task_id}")
            assert task["id"] == task_id
            assert task["user_request"] == "Test task retrieval"
        except urllib.error.HTTPError as e:
            if e.code == 429:
                pytest.skip("Rate limited - server at capacity")
            raise

    def test_get_nonexistent_task_returns_404(self):
        """Get non-existent task should return 404."""
        try:
            make_request("/tasks/nonexistent-id-12345", timeout=5)
            pytest.fail("Should have raised HTTPError")
        except urllib.error.HTTPError as e:
            assert e.code == 404


class TestSkillsEndpoint:
    """Tests for the skills listing endpoint."""

    def test_list_skills_returns_tool_list(self):
        """List skills should return a list of tools."""
        skills = make_request("/skills", timeout=10)
        assert isinstance(skills, list)
        
        if len(skills) > 0:
            skill = skills[0]
            assert "name" in skill
            assert "description" in skill
            assert "category" in skill


class TestTaskStopping:
    """Tests for stopping tasks."""

    def test_stop_nonexistent_task_returns_404(self):
        """Stop non-existent task should return 404."""
        try:
            make_request("/tasks/nonexistent-id/stop", "POST", timeout=5)
            pytest.fail("Should have raised HTTPError")
        except urllib.error.HTTPError as e:
            assert e.code == 404


class TestArtifactEndpoints:
    """Tests for artifact management."""

    def test_get_artifacts_for_nonexistent_task_returns_404(self):
        """Get artifacts for non-existent task should return 404."""
        try:
            make_request("/tasks/nonexistent-id/artifacts", timeout=5)
            pytest.fail("Should have raised HTTPError")
        except urllib.error.HTTPError as e:
            assert e.code == 404

    def test_get_artifact_nonexistent_returns_404(self):
        """Get non-existent artifact should return 404."""
        try:
            make_request("/artifacts/nonexistent-artifact-id", timeout=5)
            pytest.fail("Should have raised HTTPError")
        except urllib.error.HTTPError as e:
            assert e.code == 404