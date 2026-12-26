"""Bounded, default-stream-only SM70 scratch (never model weights).

Call only after Candidate E eligibility, under the owning CUDA device and
stream. A lease covers all enqueued reads, including the final output cast;
same-stream FIFO ordering permits reuse without host synchronization.
"""
from __future__ import annotations

from threading import Lock
import torch

_POOLS = {}
_LOCK = Lock()


class _Pool:
    def __init__(self, device, stream_id):
        self.device = device
        self.stream_id = stream_id
        self.lock = Lock()
        self.x16 = self.c32 = self.exponents = self.slow_rows = None
        self.size_x = self.size_c = self.size_rows = 0

    def bytes_held(self):
        return 2 * self.size_x + 4 * self.size_c + 8 * self.size_rows

    def ensure(self, m, n, k, limit):
        sx, sc, sr = max(self.size_x, m*k), max(self.size_c, m*n), max(self.size_rows, m)
        if 2*sx + 4*sc + 8*sr > limit:
            return False
        # Allocate on the owning stream. Earlier reads on that stream finish
        # before the allocator can reuse replaced storage on the same stream.
        if sx > self.size_x:
            self.x16 = torch.empty((sx,), dtype=torch.float16, device=self.device)
            self.size_x = sx
        if sc > self.size_c:
            self.c32 = torch.empty((sc,), dtype=torch.float32, device=self.device)
            self.size_c = sc
        if sr > self.size_rows:
            exponents = torch.empty((sr,), dtype=torch.int32, device=self.device)
            slow_rows = torch.empty((sr,), dtype=torch.int32, device=self.device)
            self.exponents, self.slow_rows = exponents, slow_rows
            self.size_rows = sr
        return True


class Lease:
    def __init__(self, pool, m, n, k):
        self._pool = pool
        self.released = False
        self.x16 = pool.x16[:m*k].view(m, k)
        self.c32 = pool.c32[:m*n].view(m, n)
        self.exponents = pool.exponents[:m]
        self.slow_rows = pool.slow_rows[:m]

    def release(self):
        if not self.released:
            self.released = True
            self._pool.lock.release()


def try_acquire(m, n, k, device, stream, *, config):
    """Return a scratch lease or None. Never pool cross-stream or graph work."""
    if not config.workspace or min(m, n, k) <= 0:
        return None
    index = device.index
    if device.type != "cuda" or index is None:
        return None
    if torch.cuda.current_device() != index or stream.device != device:
        return None
    stream_id = stream.cuda_stream
    if (stream_id != torch.cuda.default_stream(device).cuda_stream
            or stream_id != torch.cuda.current_stream(device).cuda_stream
            or torch.cuda.is_current_stream_capturing()):
        return None
    limit = config.workspace_max_mib * (1 << 20)
    if 2*m*k + 4*m*n + 8*m > limit:
        return None
    with _LOCK:
        pool = _POOLS.get(index)
        if pool is None:
            pool = _POOLS[index] = _Pool(device, stream_id)
        elif pool.stream_id != stream_id:
            return None
    if not pool.lock.acquire(blocking=False):
        return None
    try:
        if pool.ensure(m, n, k, limit):
            return Lease(pool, m, n, k)
    except BaseException:
        pool.lock.release()
        raise
    pool.lock.release()
    return None
