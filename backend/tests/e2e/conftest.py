"""End-to-end fixtures: real processes (CLI, uvicorn) with their own data directories."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from tests.conftest import FAST_CONFIG

BACKEND = Path(__file__).resolve().parents[2]
E2E_KEY = "e2e-admin-key"


def process_env(base: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LAD_")}
    env.update({
        "LAD_DATA_DIR": str(base / "data"), "LAD_ARTIFACTS_DIR": str(base / "artifacts"),
        "LAD_ADMIN_API_KEY": E2E_KEY, "LAD_MIN_VALID_ROWS": "20", "TF_CPP_MIN_LOG_LEVEL": "3",
        "PYTHONWARNINGS": "ignore",
    })
    return env


def run_cli(base: Path, *args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "app.cli", *args], cwd=BACKEND, env=process_env(base),
                          capture_output=True, text=True, timeout=timeout)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """A uvicorn process serving the API (and the dashboard build, when present)."""

    def __init__(self, base: Path):
        self.base, self.port, self.proc = base, _free_port(), None
        self.url = f"http://127.0.0.1:{self.port}"
        self.log = base / "server.log"

    def start(self) -> "Server":
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(self.port), "--log-level", "warning"],
            cwd=BACKEND, env=process_env(self.base), stdout=self.log.open("a"), stderr=subprocess.STDOUT)
        deadline = time.time() + 90
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early:\n{self.log.read_text()[-3000:]}")
            try:
                if requests.get(self.url + "/health", timeout=5).ok:
                    return self
            except requests.RequestException:  # not listening yet (ConnectionError) or still busy starting (ReadTimeout)
                pass
            time.sleep(0.3)
        raise RuntimeError("server did not start in time")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def api(self, method: str, path: str, **kw) -> requests.Response:
        headers = {"X-API-Key": E2E_KEY, **kw.pop("headers", {})}
        return requests.request(method, self.url + path, headers=headers, timeout=kw.pop("timeout", 300), **kw)

    def wait_job(self, job_id: str, timeout: int = 300) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = self.api("GET", f"/api/jobs/{job_id}").json()
            if job["status"] in ("succeeded", "failed"):
                return job
            time.sleep(0.5)
        raise AssertionError(f"job {job_id} still running after {timeout}s")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    srv = Server(tmp_path_factory.mktemp("e2e-server")).start()
    yield srv
    srv.stop()


@pytest.fixture(scope="module")
def fast_config_file(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("cfg") / "fast.json"
    path.write_text(json.dumps(FAST_CONFIG))
    return path
