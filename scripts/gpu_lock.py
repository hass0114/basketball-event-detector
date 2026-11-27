"""Serialize GPU operations across processes sharing a host."""

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
from tempfile import gettempdir


@contextmanager
def gpu_inference_lock():
    default = Path(gettempdir()) / "highlight_inference_gpu_infer.lock"
    path = Path(os.environ.get("GPU_INFER_LOCK", default))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield
