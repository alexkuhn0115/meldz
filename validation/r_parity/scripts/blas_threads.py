from __future__ import annotations

from contextlib import nullcontext


def default_blas_threads(n_jobs, blas_threads):
    if blas_threads is not None:
        return blas_threads
    if n_jobs > 1:
        return 1
    return None


def blas_thread_context(blas_threads):
    if blas_threads is None:
        return nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise RuntimeError(
            "threadpoolctl is required when blas_threads is set"
        ) from exc
    return threadpool_limits(limits=blas_threads)
