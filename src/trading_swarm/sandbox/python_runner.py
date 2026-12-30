from __future__ import annotations

import ast
import asyncio
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trading_swarm.domain.models import MarketSnapshot, PythonSandboxPolicy

BLOCKED_IMPORTS = frozenset(
    {
        "socket",
        "urllib",
        "http",
        "requests",
        "httpx",
        "aiohttp",
        "subprocess",
        "shutil",
        "ctypes",
        "multiprocessing",
        "pty",
        "fcntl",
        "resource",
        "ssl",
        "ftplib",
        "smtplib",
    }
)


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False
    output_json: Any = None
    error: str | None = None


def _validate_ast_for_local_mode(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORTS:
                    return f"Blocked import in sandbox: '{root}'"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BLOCKED_IMPORTS:
                return f"Blocked import in sandbox: '{root}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "compile"}:
                return f"Blocked builtin call in sandbox: '{node.func.id}'"
    return None


class PythonAnalysisSandbox:
    """Isolated zero-egress Python runner for custom team quant analysis."""

    def __init__(
        self,
        *,
        mode: str = "restricted_local",  # docker | restricted_local
        docker_image: str = "trading-swarm-python-sandbox:latest",
        max_concurrent: int = 10,
        max_output_bytes: int = 65536,
    ) -> None:
        self.mode = mode
        self.docker_image = docker_image
        self.max_output_bytes = max_output_bytes
        self._sem = asyncio.Semaphore(max_concurrent)

    async def execute(
        self,
        *,
        code: str,
        snapshot: MarketSnapshot,
        policy: PythonSandboxPolicy,
        team_id: str,
    ) -> SandboxResult:
        if not policy.enabled:
            return SandboxResult(
                ok=False,
                stdout="",
                stderr="",
                exit_code=-1,
                error="Python sandbox is disabled for this team",
            )

        async with self._sem:
            tmpdir = Path(tempfile.mkdtemp(prefix=f"swarm_py_{team_id}_"))
            try:
                data_dir = tmpdir / "data"
                out_dir = tmpdir / "out"
                data_dir.mkdir(mode=0o755)
                out_dir.mkdir(mode=0o755)

                snap_path = data_dir / "snapshot.json"
                snap_path.write_text(snapshot.model_dump_json(), encoding="utf-8")

                script_path = tmpdir / "analysis.py"
                wrapper = (
                    "import json, os\n"
                    f"SNAPSHOT_PATH = {str(snap_path) if self.mode == 'restricted_local' else '/data/snapshot/snapshot.json'!r}\n"
                    f"OUTPUT_PATH = {str(out_dir / 'output.json') if self.mode == 'restricted_local' else '/out/output.json'!r}\n"
                    "with open(SNAPSHOT_PATH, 'r', encoding='utf-8') as _f:\n"
                    "    SNAPSHOT = json.load(_f)\n"
                    "def emit_json(obj):\n"
                    "    with open(OUTPUT_PATH, 'w', encoding='utf-8') as _out:\n"
                    "        json.dump(obj, _out)\n"
                    + "\n"
                    + code
                )
                script_path.write_text(wrapper, encoding="utf-8")

                if self.mode == "docker":
                    cmd = [
                        "docker",
                        "run",
                        "--rm",
                        "--network=none",
                        "--read-only",
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges",
                        "--pids-limit=64",
                        f"--memory={policy.memory_mb}m",
                        f"--cpus={policy.cpu_limit}",
                        "--tmpfs",
                        "/tmp:rw,noexec,nosuid,size=32m",
                        "-v",
                        f"{data_dir}:/data/snapshot:ro",
                        "-v",
                        f"{script_path}:/app/analysis.py:ro",
                        "-v",
                        f"{out_dir}:/out:rw",
                        self.docker_image,
                        "python3",
                        "-I",
                        "/app/analysis.py",
                    ]
                    env: dict[str, str] | None = None
                else:
                    violation = _validate_ast_for_local_mode(code)
                    if violation:
                        return SandboxResult(
                            ok=False,
                            stdout="",
                            stderr="",
                            exit_code=-1,
                            error=violation,
                        )
                    cmd = ["python3", "-I", str(script_path)]
                    # Scrubbed environment: zero API keys, DB URLs, or credentials
                    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1"}

                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    env=env,
                    cwd=str(out_dir),
                )
                try:
                    raw_out, raw_err = await asyncio.wait_for(
                        proc.communicate(), timeout=policy.timeout_seconds
                    )
                    timed_out = False
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    return SandboxResult(
                        ok=False,
                        stdout="",
                        stderr="",
                        exit_code=-1,
                        timed_out=True,
                        error=f"Execution timed out after {policy.timeout_seconds}s",
                    )

                stdout = raw_out[: self.max_output_bytes].decode("utf-8", errors="replace")
                stderr = raw_err[: self.max_output_bytes].decode("utf-8", errors="replace")
                output_json = None
                out_file = out_dir / "output.json"
                if out_file.exists() and out_file.stat().st_size <= self.max_output_bytes:
                    try:
                        output_json = json.loads(out_file.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        output_json = None

                return SandboxResult(
                    ok=proc.returncode == 0,
                    stdout=stdout,
                    stderr=stderr,
                    exit_code=int(proc.returncode or 0),
                    timed_out=timed_out,
                    output_json=output_json,
                )
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
