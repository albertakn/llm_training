"""Run distributed tests in two fresh processes; students only run pytest."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORKER = os.environ.get("HW_TEST_WORKER") == "1"


def pytest_addoption(parser):
    parser.addoption("--device", choices=("cuda", "cpu"), default="cuda")
    parser.addoption("--distributed-timeout", type=int, default=120)


def pytest_configure(config):
    torch.set_num_threads(1)
    config.addinivalue_line("markers", "distributed: requires two distributed workers")
    config.addinivalue_line("markers", "bonus: optional Ulysses assignment")
    if getattr(config.option, "numprocesses", None):
        raise pytest.UsageError("Run these tests without pytest-xdist: each test owns both GPUs.")


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if WORKER or pyfuncitem.get_closest_marker("distributed") is None:
        return None
    device = pyfuncitem.config.getoption("--device")
    if device == "cuda" and torch.cuda.device_count() < 2:
        pytest.skip("Two CUDA GPUs are required; --device=cpu runs Gloo correctness tests.")

    node = f"{pyfuncitem.path}::{pyfuncitem.nodeid.split('::', 1)[1]}"
    command = [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node=2", "-m", "pytest", "-q", "-s",
        "-o", "addopts=", f"--device={device}", node,
    ]
    env = os.environ.copy()
    env.update(HW_TEST_WORKER="1", OMP_NUM_THREADS="1")
    env.pop("PYTEST_ADDOPTS", None)
    timeout = pyfuncitem.config.getoption("--distributed-timeout")
    with tempfile.TemporaryFile(mode="w+") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout=timeout)
        except BaseException as error:
            timed_out = isinstance(error, subprocess.TimeoutExpired)
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            if not timed_out:
                raise
        log.seek(0)
        output = log.read()
    if timed_out:
        pytest.fail(f"Two-rank test exceeded {timeout}s. Worker output:\n{output}", pytrace=False)
    if process.returncode:
        pytest.fail(f"Two-rank test failed. Worker output:\n{output}", pytrace=False)
    return True


@pytest.fixture(scope="session")
def mesh(pytestconfig):
    if not WORKER:
        yield None
        return
    device = pytestconfig.getoption("--device")
    if device == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo", timeout=timedelta(seconds=60)
    )
    try:
        yield init_device_mesh(device, (2,))
    finally:
        dist.destroy_process_group()
