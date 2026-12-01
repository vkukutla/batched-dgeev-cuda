"""ctypes binding of the C interface (cuda/lapack_cpp_c.h) of the batched eigenvalue library.

    import batched_dgeev as bd
    w, info = bd.dgeev_eigvals(A)                      # A: (batch, n, n) float64, eigenvalues of every A[m]
    w, info, route, bound = bd.dpr1_eigvals(p, r, D)   # DPR1 matrices given by (p, r, D), see below

The shared library is built with CMake:

    cmake -S . -B build -DBUILD_PYTHON_BINDING=ON -DCMAKE_CUDA_ARCHITECTURES=native
    cmake --build build --target lapack_cpp_c

and found through the environment variable BATCHED_DGEEV_LIB (path to the library), or by searching `build*/`
below the repository root. NumPy is the only Python dependency. All arrays are host arrays; the library stages
them through the GPU.

dgeev_eigvals(A)   A[m] is the m-th real n x n matrix (any NumPy layout). Returns (w, info): w is complex128 of
                   shape (batch, n) in DGEEV's order (conjugate pairs adjacent, positive imaginary part first),
                   info is int32 of shape (batch,): 0 success, >0 QR did not converge (retry that matrix with
                   LAPACK dgeev), -4 non-finite input. Raises RuntimeError on a whole-call error.
dpr1_eigvals(p, r, D, H=None, certify=True, fallback=True, d_tol=1e-8)
                   The matrices are A - b c^T / D whose eigenvalues are the zeros of D + sum_k r_k / (z - p_k)
                   (vector-fitting relocation matrices). p, r: complex (batch, n) with conjugate pairs listed
                   explicitly, D: (batch,) real, non-zero. H (optional): the equivalent real matrices (batch, n, n)
                   for the dense fallback; if omitted the library builds them from (p, r, D). Returns
                   (w, info, route, bound): route[m] 0 = certified by Ehrlich-Aberth, 1..4 = solved by the dense
                   kernel (see lapack_cpp_c.h), bound[m] the certified relative inclusion bound (-1 if dense).
"""
import ctypes
import glob
import os
import sys

import numpy as np

__all__ = ["dgeev_eigvals", "dpr1_eigvals", "library_path"]

ERRORS = {-1001: "matrix does not fit the shared-memory path", -1002: "a CUDA runtime call failed",
          -1003: "null pointer or argument out of range"}


class Options(ctypes.Structure):
    _fields_ = [("max_sweeps", ctypes.c_int), ("tol", ctypes.c_double), ("d_tol", ctypes.c_double),
                ("certify", ctypes.c_int), ("symmetrize", ctypes.c_int), ("fallback", ctypes.c_int)]


def library_path():
    env = os.environ.get("BATCHED_DGEEV_LIB")
    if env:
        return env
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    names = ["lapack_cpp_c.dll", "liblapack_cpp_c.so", "liblapack_cpp_c.dylib"]
    for pat in ("build*", "build*/*", "out/*"):
        for d in glob.glob(os.path.join(root, pat)):
            for nme in names:
                f = os.path.join(d, nme)
                if os.path.isfile(f):
                    return f
    raise OSError("lapack_cpp_c library not found; build it (target lapack_cpp_c, option BUILD_PYTHON_BINDING) "
                  "or set BATCHED_DGEEV_LIB")


_lib = None


def _load():
    global _lib
    if _lib is None:
        path = library_path()
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(os.path.dirname(os.path.abspath(path)))
        lib = ctypes.CDLL(path)
        dp = ctypes.c_void_p
        lib.lcu_dgeev_eigvals_batched.argtypes = [ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, ctypes.c_ssize_t,
                                                  dp, dp, ctypes.c_ssize_t, dp]
        lib.lcu_dgeev_eigvals_batched.restype = ctypes.c_int
        lib.lcu_dgeev_eigvals_batched_pipelined.argtypes = [ctypes.c_int, ctypes.c_int, dp, ctypes.c_int, ctypes.c_ssize_t,
                                                            dp, dp, ctypes.c_ssize_t, dp, ctypes.c_int, ctypes.c_int]
        lib.lcu_dgeev_eigvals_batched_pipelined.restype = ctypes.c_int
        lib.lcu_release_buffers.argtypes = []
        lib.lcu_release_buffers.restype = None
        lib.lcu_dpr1_eigvals_batched.argtypes = [ctypes.c_int, ctypes.c_int, dp, dp, dp, dp, ctypes.c_int,
                                                 ctypes.c_ssize_t, dp, dp, ctypes.c_ssize_t, dp, dp, dp, dp, dp,
                                                 ctypes.POINTER(Options)]
        lib.lcu_dpr1_eigvals_batched.restype = ctypes.c_int
        _lib = lib
    return _lib


def _check(rc, what):
    if rc < 0:
        raise RuntimeError(f"{what} failed with code {rc}: {ERRORS.get(rc, 'unknown error')}")
    return rc


def _colmajor(A):
    """(batch, n, n) array -> contiguous buffer holding every matrix column-major (the transpose, C-ordered)."""
    return np.ascontiguousarray(np.asarray(A, dtype=np.float64).transpose(0, 2, 1))


def dgeev_eigvals(A, pipelined=False, depth=0, chunk=0):
    """Eigenvalues of a batch of real matrices on the GPU. pipelined=True uses the double-buffered multi-stream host
    interface (pinned staging, copies overlapped with the kernel; identical results; depth chunks in flight, chunk
    matrices per chunk, 0 = defaults)."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim == 2:
        A = A[None]
    batch, n, n2 = A.shape
    if n != n2:
        raise ValueError("A must have shape (batch, n, n)")
    buf = _colmajor(A)
    wr = np.zeros((batch, n))
    wi = np.zeros((batch, n))
    info = np.zeros(batch, dtype=np.int32)
    if pipelined:
        rc = _load().lcu_dgeev_eigvals_batched_pipelined(batch, n, buf.ctypes.data, n, n * n, wr.ctypes.data,
                                                         wi.ctypes.data, n, info.ctypes.data, depth, chunk)
        _check(rc, "lcu_dgeev_eigvals_batched_pipelined")
    else:
        rc = _load().lcu_dgeev_eigvals_batched(batch, n, buf.ctypes.data, n, n * n, wr.ctypes.data, wi.ctypes.data, n,
                                               info.ctypes.data)
        _check(rc, "lcu_dgeev_eigvals_batched")
    return wr + 1j * wi, info


def _interleave(z):
    z = np.ascontiguousarray(np.asarray(z, dtype=np.complex128))
    return z, z.view(np.float64)  # (re, im) interleaved, 2*n doubles per matrix


def dpr1_eigvals(p, r, D, H=None, certify=True, fallback=True, d_tol=1e-8):
    p, _ = _interleave(p)
    r, _ = _interleave(r)
    D = np.ascontiguousarray(np.asarray(D, dtype=np.float64))
    if p.ndim == 1:
        p, r, D = p[None], r[None], np.atleast_1d(D)
    batch, n = p.shape
    if r.shape != p.shape or D.shape != (batch,):
        raise ValueError("p and r must have shape (batch, n) and D shape (batch,)")
    hbuf = None if H is None else _colmajor(H)
    wr = np.zeros((batch, n))
    wi = np.zeros((batch, n))
    info = np.zeros(batch, dtype=np.int32)
    route = np.zeros(batch, dtype=np.int32)
    bound = np.zeros(batch)
    opt = Options(16, 1e-14, d_tol, int(certify), 1, int(fallback))
    rc = _load().lcu_dpr1_eigvals_batched(
        batch, n, p.ctypes.data, r.ctypes.data, D.ctypes.data, None if hbuf is None else hbuf.ctypes.data, n,
        n * n, wr.ctypes.data, wi.ctypes.data, n, info.ctypes.data, route.ctypes.data, bound.ctypes.data, None,
        None, ctypes.byref(opt))
    _check(rc, "lcu_dpr1_eigvals_batched")
    return wr + 1j * wi, info, route, bound
