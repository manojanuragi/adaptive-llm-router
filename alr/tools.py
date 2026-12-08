"""Tier 0 — deterministic tools. Section 5 (Tier 0) of the design doc.

No LLM involved. Each function takes the TaskEnvelope payload and returns
a plain result. Add new tools here and register them in TOOL_REGISTRY;
the router only needs the tool name to dispatch. alr/commands.py recognises
requests and reads tool arguments out of them; pure computations live in
alr/quick_tools.py.

All filesystem-touching tools go through `_safe_path`, which resolves the
requested path and rejects anything that escapes ALR_WORKSPACE_ROOT (env
var, defaults to cwd). This closes the path-traversal gap: a payload of
{"path": "../../etc/passwd"} or an absolute path outside the workspace
is rejected before any subprocess runs.
"""
from __future__ import annotations

import fnmatch
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .quick_tools import QUICK_TOOLS

WORKSPACE_ROOT = Path(os.environ.get("ALR_WORKSPACE_ROOT", ".")).resolve()

# Commands allowed for the test_execution tool. Arbitrary shell strings
# from a task payload are NOT executed — only a fixed allowlist, split
# safely with shlex rather than passed to a shell.
ALLOWED_TEST_COMMANDS = {"pytest", "pytest -q", "npm test", "go test ./..."}


# Tools that read the workspace, inspect this machine or run commands. The HTTP API denies these
# unless ALR_API_WORKSPACE_TOOLS=1 (see alr/api.py): a remote API key should
# not imply read access to whatever is mounted at ALR_WORKSPACE_ROOT.
WORKSPACE_TOOLS = frozenset(
    {
        "git_status", "git_diff", "git_log", "git_branch", "git_last_commit",
        "file_listing", "read_file", "count_lines", "find_files", "grep_search", "test_execution",
        "disk_usage", "system_info", "local_ip", "port_check", "docker_ps",
    }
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
    return _run(["git", "diff"] + (["--staged"] if payload.get("staged") else [])) or "no changes"


def git_branch(payload: Dict[str, Any]) -> str:
    return _run(["git", "branch", "-vv"])


def git_last_commit(payload: Dict[str, Any]) -> str:
    return _run(["git", "show", "--stat", "--no-color", "HEAD"])


def git_log(payload: Dict[str, Any]) -> str:
    try:
        n = max(1, min(1000, int(payload.get("n", 10))))
    except (TypeError, ValueError) as e:
        raise ToolError("'n' must be an integer") from e
    return _run(["git", "log", "--oneline", "-n", str(n)])


def file_listing(payload: Dict[str, Any]) -> str:
    safe = _safe_path(payload.get("path", "."))
    return _run(["ls", "-la", str(safe)])


MAX_READ_BYTES = 200_000
SKIP_DIRS = {"node_modules", "venv", "__pycache__", "Library"}
PRIVATE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".env", ".db", ".sqlite"}


def _readable_file(raw_path: Any) -> Path:
    """Workspace file that is safe to print: hidden files and likely
    credentials are refused, since API callers may reach these tools too."""
    if not raw_path:
        raise ToolError("'path' required")
    path = _safe_path(str(raw_path))
    parts = [p.lower() for p in path.relative_to(WORKSPACE_ROOT).parts]
    private = any(p.startswith((".", "id_rsa", "id_ed25519")) or "secret" in p or "credential" in p for p in parts)
    if private or path.suffix.lower() in PRIVATE_SUFFIXES:
        raise ToolError(f"refusing to read '{raw_path}': hidden files and credentials are off limits")
    if not path.is_file():
        raise ToolError(f"no such file: {raw_path}")
    return path


def read_file(payload: Dict[str, Any]) -> str:
    with open(_readable_file(payload.get("path")), "rb") as f:
        data = f.read(MAX_READ_BYTES + 1)
    if b"\0" in data:
        raise ToolError("not a text file")
    text = data[:MAX_READ_BYTES].decode("utf-8", errors="replace")
    return text + ("\n[... file is longer, rest not shown]" if len(data) > MAX_READ_BYTES else "")


def count_lines(payload: Dict[str, Any]) -> str:
    with open(_readable_file(payload.get("path")), "rb") as f:
        return f"{sum(1 for _ in f)} lines"


def find_files(payload: Dict[str, Any]) -> str:
    name = str(payload.get("name") or "").lower()
    if not name:
        raise ToolError("'name' required")
    pattern = name if set(name) & set("*?") else f"*{name}*"
    found, stopped, deadline = [], False, time.monotonic() + 10
    for folder, dirs, files in os.walk(WORKSPACE_ROOT):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
        found += [os.path.relpath(os.path.join(folder, f), WORKSPACE_ROOT)
                  for f in sorted(files) if fnmatch.fnmatchcase(f.lower(), pattern)]
        if len(found) >= 200 or time.monotonic() > deadline:
            stopped = True
            break
    note = "\n[... stopped early, there may be more]" if stopped else ""
    return ("\n".join(found[:200]) or f"no files matching '{name}'") + note


def disk_usage(payload: Dict[str, Any]) -> str:
    total, _, free = shutil.disk_usage(WORKSPACE_ROOT)
    return f"{free / 1e9:.1f} GB free of {total / 1e9:.1f} GB"


def system_info(payload: Dict[str, Any]) -> str:
    return f"{platform.platform()}, {platform.machine()}, {os.cpu_count()} CPU cores, Python {platform.python_version()}"


def local_ip(payload: Dict[str, Any]) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("192.0.2.1", 9))  # UDP connect picks the outgoing interface; nothing is sent
        return s.getsockname()[0]


def port_check(payload: Dict[str, Any]) -> str:
    port = str(payload.get("port", ""))
    if not port.isdecimal() or not 1 <= int(port) <= 65535:
        raise ToolError("'port' must be 1 to 65535")
    # lsof exits 1 when nothing matches.
    return _run(["lsof", "-nP", f"-iTCP:{int(port)}", "-sTCP:LISTEN"], ok_codes=(0, 1)) or f"nothing is listening on port {port}"


def docker_ps(payload: Dict[str, Any]) -> str:
    return _run(["docker", "ps"])


def grep_search(payload: Dict[str, Any]) -> str:
    pattern = payload.get("pattern", "")
    if not pattern or not isinstance(pattern, str):
        raise ToolError("'pattern' (string) required in payload for grep_search")
    safe = _safe_path(payload.get("path", "."))
    # `-e` and `--` keep caller input from being parsed as grep options: a
    # pattern of "--include=.env" used to expose non-Python files.
    # grep exits 1 for "no matches", which is a valid answer.
    out = _run(["grep", "-rn", "--include=*.py", "-e", pattern, "--", str(safe)], ok_codes=(0, 1))
    return out or "no matches in Python files"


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


# One example request per tool, shown by "list tools" and checked by the tests.
TOOL_EXAMPLES: Dict[str, str] = {
    "calculator": "what is 15% of 240",
    "unit_convert": "convert 10 km to miles",
    "current_time": "what time is it in Tokyo",
    "date_math": "how many days until 25 December",
    "timestamp_convert": "timestamp 1700000000",
    "text_stats": "count words: one two three",
    "text_transform": "uppercase: hello",
    "extract_items": "extract emails from: ask bob@example.com",
    "generate_id": "generate a password",
    "json_parse": 'format json: {"a": 1}',
    "csv_parse": "parse csv: a,b\n1,2",
    "git_status": "git status",
    "git_diff": "what changed",
    "git_log": "last 5 commits",
    "git_branch": "which branch am I on",
    "git_last_commit": "show the last commit",
    "file_listing": "list files in alr",
    "read_file": "read README.md",
    "count_lines": "how many lines in README.md",
    "find_files": "find all .yaml files",
    "grep_search": "grep TaskEnvelope",
    "test_execution": "run tests",
    "disk_usage": "disk space",
    "system_info": "system info",
    "local_ip": "what is my local ip",
    "port_check": "what is running on port 8000",
    "docker_ps": "docker ps",
    "tool_help": "list tools",
}


def tool_help(payload: Dict[str, Any]) -> str:
    return "\n".join(f"{name:<18} {example!r}" for name, example in TOOL_EXAMPLES.items())


TOOL_REGISTRY: Dict[str, Callable[[Dict[str, Any]], Any]] = {
    "git_status": git_status,
    "git_diff": git_diff,
    "git_log": git_log,
    "file_listing": file_listing,
    "grep_search": grep_search,
    "test_execution": test_execution,
    "json_parse": json_parse,
    "csv_parse": csv_parse,
    "git_branch": git_branch,
    "git_last_commit": git_last_commit,
    "read_file": read_file,
    "count_lines": count_lines,
    "find_files": find_files,
    "disk_usage": disk_usage,
    "system_info": system_info,
    "local_ip": local_ip,
    "port_check": port_check,
    "docker_ps": docker_ps,
    "tool_help": tool_help,
    **QUICK_TOOLS,
}


def run_tool(tool_name: str, payload: Dict[str, Any]) -> Any:
    fn = TOOL_REGISTRY.get(tool_name)
    if fn is None:
        raise KeyError(f"No Tier-0 tool registered for '{tool_name}'")
    return fn(payload)
