from tools.builtin.dependency_manager import DependencyManagerTool
from tools.builtin.edit_file import EditTool
from tools.builtin.git_tool import GitTool
from tools.builtin.glob import GlobTool
from tools.builtin.grep import GrepTool
from tools.builtin.list_dir import ListDirTool
from tools.builtin.memory import MemoryTool
from tools.builtin.project_detector import ProjectDetectorTool
from tools.builtin.read_file import ReadFileTool
from tools.builtin.shell import ShellTool
from tools.builtin.todo import TodosTool
from tools.builtin.test_executor import TestExecutorTool
from tools.builtin.web_fetch import WebFetchTool
from tools.builtin.write_file import WriteFileTool

# Lazy import for web_search (requires ddgs)
WebSearchTool = None
try:
    from tools.builtin.web_search import WebSearchTool as _WebSearchTool
    WebSearchTool = _WebSearchTool
except ImportError:
    pass  # WebSearchTool remains None if ddgs is not installed

__all__ = [
    "ReadFileTool",
    "WriteFileTool",
    "EditTool",
    "ShellTool",
    "GitTool",
    "ListDirTool",
    "GrepTool",
    "GlobTool",
    "WebSearchTool",
    "WebFetchTool",
    "TodosTool",
    "MemoryTool",
    "ProjectDetectorTool",
    "TestExecutorTool",
    "DependencyManagerTool",
]


def get_all_builtin_tools() -> list[type]:
    tools = [
        ReadFileTool,
        WriteFileTool,
        EditTool,
        ShellTool,
        GitTool,
        ListDirTool,
        GrepTool,
        GlobTool,
        WebFetchTool,
        TodosTool,
        MemoryTool,
        ProjectDetectorTool,
        TestExecutorTool,
        DependencyManagerTool,
    ]
    if WebSearchTool is not None:
        tools.append(WebSearchTool)
    return tools