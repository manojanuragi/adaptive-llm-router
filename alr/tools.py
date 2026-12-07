"""Tier 0 — deterministic tools. Section 5 (Tier 0) of the design doc.

No LLM involved. Each function takes the TaskEnvelope payload and returns
a plain result. Add new tools here and register them in TOOL_REGISTRY;
the router only needs the tool name to dispatch, from analyzer.TOOL_PATTERNS.

All filesystem-touching tools go through `_safe_path`, which resolves the
requested path and rejects anything that escapes ALR_WORKSPACE_ROOT (env
var, defaults to cwd). This closes the path-traversal gap: a payload of
{"path": "../../etc/passwd"} or an absolute path outside the workspace
is rejected before any subprocess runs.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, Optional

WORKSPACE_ROOT = Path(os.environ.get("ALR_WORKSPACE_ROOT", ".")).resolve()

# Commands allowed for the test_execution tool. Arbitrary shell strings
# from a task payload are NOT executed — only a fixed allowlist, split
# safely with shlex rather than passed to a shell.
ALLOWED_TEST_COMMANDS = {"pytest", "pytest -q", "npm test", "go test ./..."}


# Tools that read the workspace or run commands. The HTTP API denies these
# unless ALR_API_WORKSPACE_TOOLS=1 (see alr/api.py): a remote API key should
# not imply read access to whatever is mounted at ALR_WORKSPACE_ROOT.
WORKSPACE_TOOLS = frozenset(
    {"git_status", "git_diff", "git_log", "file_listing", "grep_search", "test_execution"}
)


class UnsafePathError(Exception):
    pass


class ToolError(Exception):
    """The tool could not do its job; the pipeline reports success=False."""


def _safe_path(raw_path: str) -> Path:
    """Resolve `raw_path` relative to WORKSPACE_ROOT and refuse to return
    anything outside it (blocks '../' traversal and absolute-path escape).
    """
    candidate = (WORKSPACE_ROOT / raw_path).resolve()
    try:
        candidate.relative_to(WORKSPACE_ROOT)
    except ValueError:
        raise UnsafePathError(
            f"Path '{raw_path}' resolves outside the workspace root ({WORKSPACE_ROOT})"
        )
    return candidate


def _run(cmd: list, ok_codes: Optional[tuple] = (0,)) -> str:
    """Run `cmd` in the workspace. Exit codes outside `ok_codes` raise
    ToolError; `ok_codes=None` accepts any (a failing test run is still a
    useful answer)."""
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, errors="replace", timeout=10, cwd=str(WORKSPACE_ROOT)
        )
    except FileNotFoundError as e:
        raise ToolError(f"command not found: {cmd[0]}") from e
    except subprocess.TimeoutExpired as e:
        raise ToolError("command timed out after 10s") from e
    output = out.stdout.strip() or out.stderr.strip()
    if ok_codes is not None and out.returncode not in ok_codes:
        raise ToolError(output or f"{cmd[0]} exited {out.returncode}")
    return output


def git_status(payload: Dict[str, Any]) -> str:
    return _run(["git", "status", "--porcelain=v1"])


def git_diff(payload: Dict[str, Any]) -> str:
    return _run(["git", "diff"])


def git_log(payload: Dict[str, Any]) -> str:
    try:
        n = max(1, min(1000, int(payload.get("n", 10))))
    except (TypeError, ValueError) as e:
        raise ToolError("'n' must be an integer") from e
    return _run(["git", "log", "--oneline", "-n", str(n)])


def file_listing(payload: Dict[str, Any]) -> str:
    safe = _safe_path(payload.get("path", "."))
    return _run(["ls", "-la", str(safe)])


def grep_search(payload: Dict[str, Any]) -> str:
    pattern = payload.get("pattern", "")
    if not pattern or not isinstance(pattern, str):
        raise ToolError("'pattern' (string) required in payload for grep_search")
    safe = _safe_path(payload.get("path", "."))
    # `-e` and `--` keep caller input from being parsed as grep options: a
    # pattern of "--include=.env" used to expose non-Python files.
    # grep exits 1 for "no matches", which is a valid answer.
    return _run(["grep", "-rn", "--include=*.py", "-e", pattern, "--", str(safe)], ok_codes=(0, 1))


def test_execution(payload: Dict[str, Any]) -> str:
    cmd_str = payload.get("command", "pytest -q")
    if cmd_str not in ALLOWED_TEST_COMMANDS:
        raise ToolError(
            f"command '{cmd_str}' is not in the test-command allowlist "
            f"({sorted(ALLOWED_TEST_COMMANDS)}). This tool also requires policy "
            f"approval — see alr/policy.py APPROVAL_REQUIRED_TOOLS."
        )
    return _run(shlex.split(cmd_str), ok_codes=None)


def json_parse(payload: Dict[str, Any]) -> Any:
    raw = payload.get("raw", "")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        return {"error": f"invalid json: {e}"}


def csv_parse(payload: Dict[str, Any]) -> Any:
    import csv
    import io

    raw = payload.get("raw", "")
    reader = csv.DictReader(io.StringIO(raw))
    return list(reader)


TOOL_REGISTRY: Dict[str, Callable[[Dict[str, Any]], Any]] = {
    "git_status": git_status,
    "git_diff": git_diff,
    "git_log": git_log,
    "file_listing": file_listing,
    "grep_search": grep_search,
    "test_execution": test_execution,
    "json_parse": json_parse,
    "csv_parse": csv_parse,
}


def run_tool(tool_name: str, payload: Dict[str, Any]) -> Any:
    fn = TOOL_REGISTRY.get(tool_name)
    if fn is None:
        raise KeyError(f"No Tier-0 tool registered for '{tool_name}'")
    return fn(payload)
