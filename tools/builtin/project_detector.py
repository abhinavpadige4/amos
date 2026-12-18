import os
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field

from tools.base import Tool, ToolInvocation, ToolKind, ToolResult
from utils.paths import resolve_path


class ProjectDetectionParams(BaseModel):
    path: str = Field(
        ".", description="Directory to scan for project files (default: current directory)"
    )


class ProjectInfo(BaseModel):
    project_type: str
    language: str
    framework: str | None = None
    dependency_files: list[str] = Field(default_factory=list)
    detected_commands: dict[str, list[str]] = Field(default_factory=dict)
    test_framework: str | None = None
    project_root: str


class ProjectDetectorTool(Tool):
    name = "project_detect"
    description = (
        "Detect project type, language, framework, and configuration. "
        "Scans for known project markers (package.json, pyproject.toml, pom.xml, etc.) "
        "and returns structured project information."
    )
    kind = ToolKind.READ
    schema = ProjectDetectionParams

    # Project signatures: project_type -> {language, files, framework_indicators}
    PROJECT_SIGNATURES = [
        {
            "project_type": "nextjs",
            "language": "javascript",
            "framework": "Next.js",
            "marker_files": ["package.json", "next.config.js", "next.config.mjs"],
            "framework_indicators": {
                "package.json_dependencies": ["next"],
            },
            "commands": {
                "install": ["npm install"],
                "build": ["npm run build"],
                "test": ["npm test"],
                "dev": ["npm run dev"],
                "start": ["npm start"],
            },
            "test_frameworks": ["jest", "vitest", "playwright"],
        },
        {
            "project_type": "react",
            "language": "javascript",
            "framework": "React",
            "marker_files": ["package.json"],
            "framework_indicators": {
                "package.json_dependencies": ["react"],
            },
            "commands": {
                "install": ["npm install"],
                "build": ["npm run build"],
                "test": ["npm test"],
                "start": ["npm start"],
            },
            "test_frameworks": ["jest", "vitest", "react-testing-library"],
        },
        {
            "project_type": "node",
            "language": "javascript",
            "framework": None,
            "marker_files": ["package.json"],
            "commands": {
                "install": ["npm install"],
                "test": ["npm test"],
                "start": ["npm start"],
            },
            "test_frameworks": ["jest", "mocha", "vitest"],
        },
        {
            "project_type": "python",
            "language": "python",
            "framework": None,
            "marker_files": [
                "pyproject.toml",
                "setup.py",
                "setup.cfg",
                "requirements.txt",
                "Pipfile",
            ],
            "commands": {
                "install": ["pip install -r requirements.txt", "pip install -e ."],
                "test": ["pytest", "python -m pytest"],
                "run": ["python main.py", "python app.py"],
            },
            "test_frameworks": ["pytest", "unittest"],
        },
        {
            "project_type": "spring_boot",
            "language": "java",
            "framework": "Spring Boot",
            "marker_files": ["pom.xml", "build.gradle", "build.gradle.kts"],
            "framework_indicators": {
                "pom.xml_content": ["spring-boot-starter"],
                "build.gradle_content": ["spring-boot"],
            },
            "commands": {
                "install": ["mvn install", "gradle build"],
                "test": ["mvn test", "gradle test"],
                "run": ["mvn spring-boot:run", "gradle bootRun"],
            },
            "test_frameworks": ["junit", "testng"],
        },
        {
            "project_type": "java",
            "language": "java",
            "framework": None,
            "marker_files": ["pom.xml", "build.gradle", "build.gradle.kts", "settings.gradle"],
            "commands": {
                "install": ["mvn install", "gradle build"],
                "test": ["mvn test", "gradle test"],
                "run": ["java -jar target/*.jar"],
            },
            "test_frameworks": ["junit", "testng"],
        },
        {
            "project_type": "cpp",
            "language": "cpp",
            "framework": None,
            "marker_files": ["CMakeLists.txt", "Makefile", "configure.ac", "meson.build"],
            "commands": {
                "install": [],
                "build": ["make", "cmake --build ."],
                "test": ["make test", "ctest"],
            },
            "test_frameworks": ["gtest", "catch2"],
        },
        {
            "project_type": "c",
            "language": "c",
            "framework": None,
            "marker_files": ["Makefile", "configure.ac", "meson.build"],
            "commands": {
                "install": [],
                "build": ["make", "cmake --build ."],
                "test": ["make test"],
            },
            "test_frameworks": ["check", "cmocka"],
        },
        {
            "project_type": "dotnet",
            "language": "csharp",
            "framework": ".NET",
            "marker_files": ["*.csproj", "*.sln"],
            "commands": {
                "install": ["dotnet restore"],
                "build": ["dotnet build"],
                "test": ["dotnet test"],
                "run": ["dotnet run"],
            },
            "test_frameworks": ["xunit", "nunit", "mstest"],
        },
    ]

    async def execute(self, invocation: ToolInvocation) -> ToolResult:
        params = ProjectDetectionParams(**invocation.params)
        search_path = resolve_path(invocation.cwd, params.path)

        if not search_path.exists() or not search_path.is_dir():
            return ToolResult.error_result(
                f"Directory does not exist: {search_path}",
                metadata={"tool_name": "project_detect"},
            )

        project_root = str(search_path.resolve())
        detected = self._detect(search_path)

        if not detected:
            return ToolResult.success_result(
                "No recognized project type found",
                metadata={
                    "tool_name": "project_detect",
                    "project_type": "unknown",
                    "project_root": project_root,
                },
            )

        info = ProjectInfo(
            project_type=detected["project_type"],
            language=detected["language"],
            framework=detected.get("framework"),
            dependency_files=detected.get("dependency_files", []),
            detected_commands=detected.get("commands", {}),
            test_framework=detected.get("test_framework"),
            project_root=project_root,
        )

        return ToolResult.success_result(
            f"Detected {detected['project_type']} project ({detected['language']})",
            metadata={
                "tool_name": "project_detect",
                "project_type": info.project_type,
                "language": info.language,
                "framework": info.framework,
                "dependency_files": info.dependency_files,
                "detected_commands": info.detected_commands,
                "test_framework": info.test_framework,
                "project_root": info.project_root,
            },
        )

    def _detect(self, search_path: Path) -> dict[str, Any] | None:
        """Detect project type by scanning for marker files."""
        # Get all files in the project root (not recursive for speed)
        try:
            root_files = {f.name for f in search_path.iterdir() if f.is_file()}
        except Exception:
            return None

        # Also check for dot-files and hidden config
        root_files_lower = {f.lower() for f in root_files}

        best_match = None
        best_score = 0

        for sig in self.PROJECT_SIGNATURES:
            score = 0
            dependency_files = []

            # Check marker files
            for marker in sig["marker_files"]:
                if marker.startswith("*") and marker.endswith("*"):
                    # Glob pattern like *.csproj
                    ext = marker[1:-1]
                    if any(f.endswith(ext) for f in root_files):
                        score += 2
                        dependency_files.extend(
                            [f for f in root_files if f.endswith(ext)]
                        )
                elif marker in root_files_lower or marker in root_files:
                    score += 2
                    dependency_files.append(marker)

            if score == 0:
                continue

            # Check framework indicators in package.json or pom.xml
            framework_indicators = sig.get("framework_indicators", {})
            for indicator_key, indicator_values in framework_indicators.items():
                if indicator_key == "package.json_dependencies":
                    pkg_file = search_path / "package.json"
                    if pkg_file.exists():
                        try:
                            import json

                            pkg_data = json.loads(pkg_file.read_text())
                            deps = {**pkg_data.get("dependencies", {}), **pkg_data.get("devDependencies", {})}
                            for dep in indicator_values:
                                if dep in deps:
                                    score += 3
                        except Exception:
                            pass
                elif indicator_key == "pom.xml_content":
                    pom_file = search_path / "pom.xml"
                    if pom_file.exists():
                        try:
                            content = pom_file.read_text()
                            for indicator in indicator_values:
                                if indicator in content:
                                    score += 3
                        except Exception:
                            pass
                elif indicator_key == "build.gradle_content":
                    gradle_file = search_path / "build.gradle"
                    gradle_kts_file = search_path / "build.gradle.kts"
                    content = ""
                    for f in [gradle_file, gradle_kts_file]:
                        if f.exists():
                            content += f.read_text()
                    for indicator in indicator_values:
                        if indicator in content:
                            score += 3

            if score > best_score:
                best_score = score
                best_match = {
                    "project_type": sig["project_type"],
                    "language": sig["language"],
                    "framework": sig.get("framework"),
                    "dependency_files": list(set(dependency_files)),
                    "commands": sig.get("commands", {}),
                    "test_framework": sig.get("test_frameworks", [None])[0]
                    if sig.get("test_frameworks")
                    else None,
                }

        return best_match
