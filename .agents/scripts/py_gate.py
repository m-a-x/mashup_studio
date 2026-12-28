"""WSL2 Pixi PreToolUse and PostToolUse lifecycle gate for Google Antigravity."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

BLOCKED_INSTALL_RE = re.compile(
    r"(?:^|[;&|\n]\s*)(?:"
    r"(?:[\w./:-]*?(?:pip|pip3))\s+install\b"
    r"|(?:[\w./:-]*?(?:python|python3))\s+-m\s+pip\s+install\b"
    r"|(?:uv|poetry|pipenv|conda)\s+(?:add|install)\b"
    r")",
    re.IGNORECASE,
)

BARE_PY_TOOL_RE = re.compile(r"^\s*(?:pytest|mypy|ruff|ty)(?:\s+|$)")

MAX_IDENTICAL_ATTEMPTS = 2
HISTORY_WINDOW = 12


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def as_str_dict(value: Any) -> dict[str, Any]:
    return {str(k): v for k, v in value.items()} if isinstance(value, dict) else {}


def resolve_workspace_dir(payload: dict[str, Any]) -> Path:
    cwd = (payload.get("cwd") or "").strip()
    if cwd:
        return Path(cwd).resolve()
    workspaces = payload.get("workspacePaths") or []
    if workspaces and isinstance(workspaces[0], str) and workspaces[0].strip():
        return Path(workspaces[0]).resolve()
    return Path.cwd().resolve()


def state_file_path(payload: dict[str, Any], workspace_dir: Path) -> Path:
    conv_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(payload.get("conversationId") or "default"))
    ws_hash = hashlib.sha256(str(workspace_dir).encode("utf-8")).hexdigest()[:10]
    base_dir = Path(tempfile.gettempdir()) / "agy_pixi_gate"
    base_dir.mkdir(parents=True, exist_ok=True)
    return base_dir / f"loop_{conv_id}_{ws_hash}.json"


def load_history(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x) for x in data[-HISTORY_WINDOW:]]
    except (OSError, ValueError):
        pass
    return []


def save_history_atomic(path: Path, history: list[str]) -> None:
    tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp_path.write_text(json.dumps(history[-HISTORY_WINDOW:]), encoding="utf-8")
        tmp_path.replace(path)
    except OSError:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def handle_pre_tool(payload: dict[str, Any]) -> dict[str, Any]:
    call = as_str_dict(payload.get("toolCall"))
    tool_name = str(call.get("name") or "")
    args = as_str_dict(call.get("args"))
    workspace_dir = resolve_workspace_dir(payload)

    if tool_name == "run_command":
        cmd = str(args.get("CommandLine") or "")
        if BLOCKED_INSTALL_RE.search(cmd):
            return {
                "decision": "deny",
                "reason": (
                    "Direct pip/uv/conda install blocked. "
                    "Use `pixi add [--pypi] <pkg>` or `pixi install`."
                ),
            }
        if BARE_PY_TOOL_RE.search(cmd):
            first_line = cmd.strip().splitlines()[0]
            return {
                "decision": "deny",
                "reason": f"Bare `{first_line}` blocked. Prefix with `pixi run `.",
            }

    canonical = json.dumps(
        {"workspace": str(workspace_dir), "tool": tool_name, "args": args},
        sort_keys=True,
        default=str,
    )
    sig = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    sfile = state_file_path(payload, workspace_dir)
    history = load_history(sfile)

    if len(history) >= MAX_IDENTICAL_ATTEMPTS and all(
        prev == sig for prev in history[-MAX_IDENTICAL_ATTEMPTS:]
    ):
        return {
            "decision": "deny",
            "reason": (
                f"Identical `{tool_name}` repeated {MAX_IDENTICAL_ATTEMPTS} times "
                "consecutively. Change strategy."
            ),
        }

    history.append(sig)
    save_history_atomic(sfile, history)
    return {"decision": "allow"}


def run_check(cmd: list[str], cwd: Path) -> str:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if proc.returncode == 0:
        return ""
    return "\n".join(p.strip() for p in (proc.stdout, proc.stderr) if p and p.strip()).strip()


def handle_post_tool(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("error"):
        return {}
    call = as_str_dict(payload.get("toolCall"))
    args = as_str_dict(call.get("args"))
    raw_path = str(args.get("Path") or "").strip()
    if not raw_path:
        return {}

    workspace_dir = resolve_workspace_dir(payload)
    if not (workspace_dir / "pixi.toml").exists() and not (
        workspace_dir / "pyproject.toml"
    ).exists():
        return {}

    target = Path(raw_path)
    if not target.is_absolute():
        target = (workspace_dir / target).resolve()
    if target.suffix not in {".py", ".pyi"} or not target.exists():
        return {}

    try:
        in_workflows = target.relative_to(workspace_dir).parts[:1] == ("workflows",)
    except ValueError:
        in_workflows = False

    findings: list[str] = []
    ruff_cmd = ["pixi", "run", "ruff", "check", "--output-format=concise", str(target)]
    ruff_out = run_check(ruff_cmd, workspace_dir)
    if ruff_out:
        findings.append(f"[ruff]\n{ruff_out}")
    if not in_workflows:
        ty_out = run_check(["pixi", "run", "ty", "check", str(target)], workspace_dir)
        if ty_out:
            findings.append(f"[ty]\n{ty_out}")

    if not findings:
        return {}

    existing = str(payload.get("result") or "").rstrip()
    report = "\n\n".join(findings)
    return {"overwriteResult": f"{existing}\n\n[PostToolUse Gate]\n{report}".strip()}


def main() -> None:
    event_name = ""
    try:
        raw = sys.stdin.read()
        if not raw.strip():
            emit({})
            return
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            emit({})
            return
        event_name = str(payload.get("hookEventName") or "")
        if event_name == "PreToolUse":
            emit(handle_pre_tool(payload))
        elif event_name == "PostToolUse":
            emit(handle_post_tool(payload))
        else:
            emit({})
    except Exception as exc:
        if event_name == "PreToolUse":
            emit({"decision": "deny", "reason": f"py_gate PreToolUse error: {exc}"})
        else:
            emit({})


if __name__ == "__main__":
    main()
