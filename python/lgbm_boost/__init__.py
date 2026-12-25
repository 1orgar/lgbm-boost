from __future__ import annotations

import atexit
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
import ctypes
import hashlib
from importlib.resources import as_file, files
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any
import weakref
import zlib

import numpy as np

__version__ = "0.3.1"

__all__ = [
    "FastBooster",
    "FastEnsemble",
    "FastEnsembleScorer",
    "detect_best_isa",
    "is_isa_available",
]

# ============================================================================
# Load pure C ABI shared library via importlib.resources (editable & zip-safe)
# ============================================================================

_EXIT_STACK = ExitStack()
atexit.register(_EXIT_STACK.close)


def _load_shared_library() -> ctypes.CDLL:
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    pkg_files = files("lgbm_boost")
    candidates = [f"liblgbm_boost_c{suffix}"]
    if sys.platform == "win32":
        candidates.append("lgbm_boost_c.dll")

    last_err: Exception | None = None
    for name in candidates:
        try:
            traversable = pkg_files / name
            lib_path = _EXIT_STACK.enter_context(as_file(traversable))
            if lib_path.exists():
                return ctypes.CDLL(str(lib_path))
        except Exception as exc:  # pragma: no cover
            last_err = exc

    # Fallback relative to __file__ for direct source-tree execution
    pkg_dir = Path(__file__).resolve().parent
    for name in candidates:
        candidate_path = pkg_dir / name
        if candidate_path.exists():
            return ctypes.CDLL(str(candidate_path))

    raise RuntimeError(
        f"Failed to locate compiled lgbm_boost C shared library ({candidates})"
    ) from last_err


_LIB = _load_shared_library()

# Configure C ABI function signatures
_LIB.lgbm_boost_get_last_error.argtypes = []
_LIB.lgbm_boost_get_last_error.restype = ctypes.c_char_p

_LIB.lgbm_boost_detect_best_isa.argtypes = []
_LIB.lgbm_boost_detect_best_isa.restype = ctypes.c_char_p

_LIB.lgbm_boost_is_isa_available.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int),
]
_LIB.lgbm_boost_is_isa_available.restype = ctypes.c_int

_LIB.lgbm_boost_create_from_string.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_void_p),
]
_LIB.lgbm_boost_create_from_string.restype = ctypes.c_int

_LIB.lgbm_boost_create_from_file.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(ctypes.c_void_p),
]
_LIB.lgbm_boost_create_from_file.restype = ctypes.c_int

_LIB.lgbm_boost_free.argtypes = [ctypes.c_void_p]
_LIB.lgbm_boost_free.restype = None

_LIB.lgbm_boost_get_metadata.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
]
_LIB.lgbm_boost_get_metadata.restype = ctypes.c_int

_LIB.lgbm_boost_num_feature_names.argtypes = [ctypes.c_void_p]
_LIB.lgbm_boost_num_feature_names.restype = ctypes.c_uint64

_LIB.lgbm_boost_get_feature_name.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
_LIB.lgbm_boost_get_feature_name.restype = ctypes.c_char_p

_LIB.lgbm_boost_predict_row_major_f32.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_void_p,  # data (const float*)
    ctypes.c_uint64,  # n_rows
    ctypes.c_uint64,  # n_cols
    ctypes.c_int64,   # row_stride_elems
    ctypes.c_void_p,  # out_f64 (double*)
    ctypes.c_void_p,  # out_f32 (float*)
    ctypes.c_int32,   # start_iteration
    ctypes.c_int32,   # num_iteration
    ctypes.c_int32,   # raw_score
    ctypes.c_int32,   # num_threads
    ctypes.c_int32,   # isa_id
    ctypes.c_int32,   # kernel_id
]
_LIB.lgbm_boost_predict_row_major_f32.restype = ctypes.c_int

_LIB.lgbm_boost_predict_row_major_f64.argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_void_p,  # data (const double*)
    ctypes.c_uint64,  # n_rows
    ctypes.c_uint64,  # n_cols
    ctypes.c_int64,   # row_stride_elems
    ctypes.c_void_p,  # out_f64 (double*)
    ctypes.c_void_p,  # out_f32 (float*)
    ctypes.c_int32,   # start_iteration
    ctypes.c_int32,   # num_iteration
    ctypes.c_int32,   # raw_score
    ctypes.c_int32,   # num_threads
    ctypes.c_int32,   # isa_id
    ctypes.c_int32,   # kernel_id
]
_LIB.lgbm_boost_predict_row_major_f64.restype = ctypes.c_int

_LIB.lgbm_boost_predict_columnar.argtypes = [
    ctypes.c_void_p,                  # handle
    ctypes.POINTER(ctypes.c_void_p),  # col_ptrs
    ctypes.POINTER(ctypes.c_uint8),   # col_dtypes
    ctypes.c_uint64,                  # n_rows
    ctypes.c_uint64,                  # n_cols
    ctypes.c_void_p,                  # out_f64 (double*)
    ctypes.c_void_p,                  # out_f32 (float*)
    ctypes.c_int32,                   # start_iteration
    ctypes.c_int32,                   # num_iteration
    ctypes.c_int32,                   # raw_score
    ctypes.c_int32,                   # num_threads
    ctypes.c_int32,                   # isa_id
    ctypes.c_int32,                   # kernel_id
]
_LIB.lgbm_boost_predict_columnar.restype = ctypes.c_int

# ============================================================================
# Enum & dtype mappings
# ============================================================================

_ISA_IDS: dict[str, int] = {
    "": 0,
    "auto": 0,
    "scalar": 1,
    "avx2": 2,
    "avx512": 3,
}

_KERNEL_IDS: dict[str, int] = {
    "": 0,
    "auto": 0,
    "quickscorer": 1,
    "qs": 1,
    "compact": 2,
    "tree": 2,
}

# Must match fast_scorer::ColumnDType in include/fast_scorer/model.h
_COLUMN_DTYPE_CODES: dict[np.dtype[Any], int] = {
    np.dtype(np.float32): 0,
    np.dtype(np.float64): 1,
    np.dtype(np.int32): 2,
    np.dtype(np.int64): 3,
    np.dtype(np.int16): 4,
    np.dtype(np.int8): 5,
    np.dtype(np.uint8): 6,
    np.dtype(np.bool_): 6,
    np.dtype(np.uint16): 7,
    np.dtype(np.uint32): 8,
}

_PANDAS_CAT_KEY = "pandas_categorical:"


def _load_pandas_categorical(
    *,
    model_str: str | None = None,
    file_path: str | Path | None = None,
) -> list[list[Any]] | None:
    """Extract LightGBM's trailing ``pandas_categorical:[...]`` metadata if present."""
    last_line = ""
    if model_str is not None:
        s = model_str.rstrip()
        if not s:
            return None
        nl = s.rfind("\n")
        last_line = s[nl + 1 :].strip() if nl >= 0 else s.strip()
    elif file_path is not None:
        p = Path(file_path)
        size = p.stat().st_size
        if size == 0:
            return None
        offset = -len(_PANDAS_CAT_KEY)
        max_offset = -size
        with p.open("rb") as f:
            while True:
                offset = max(offset, max_offset)
                f.seek(offset, os.SEEK_END)
                lines = f.readlines()
                if len(lines) >= 2 or offset == max_offset:
                    break
                offset *= 2
        if lines:
            cand = lines[-1].decode("utf-8", errors="replace").strip()
            if not cand.startswith(_PANDAS_CAT_KEY) and len(lines) >= 2:
                cand = lines[-2].decode("utf-8", errors="replace").strip()
            last_line = cand

    if last_line.startswith(_PANDAS_CAT_KEY):
        return json.loads(last_line[len(_PANDAS_CAT_KEY) :])
    return None


def _check_status(code: int) -> None:
    if code == 0:
        return
    raw_msg = _LIB.lgbm_boost_get_last_error()
    msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else "Unknown C++ error"
    if code == -1:
        raise ValueError(msg)
    raise RuntimeError(msg)


def _parse_isa_id(isa: str) -> int:
    try:
        return _ISA_IDS[isa]
    except KeyError:
        raise ValueError(
            f"Unknown SIMD ISA {isa!r}. Expected 'auto', 'scalar', 'avx2', or 'avx512'."
        ) from None


def _parse_kernel_id(kernel: str) -> int:
    try:
        return _KERNEL_IDS[kernel]
    except KeyError:
        raise ValueError(
            f"Unknown kernel {kernel!r}. Expected 'auto', 'quickscorer', or 'compact'."
        ) from None


def detect_best_isa() -> str:
    raw = _LIB.lgbm_boost_detect_best_isa()
    return raw.decode("ascii") if raw else "scalar"


def is_isa_available(isa: str) -> bool:
    isa_id = _parse_isa_id(isa)
    avail = ctypes.c_int(0)
    _check_status(_LIB.lgbm_boost_is_isa_available(isa_id, ctypes.byref(avail)))
    return bool(avail.value)


def _os_fsencode(path: str) -> bytes:
    if sys.platform == "win32":
        return path.encode("utf-8")
    return os.fsencode(path)


# ============================================================================
# Reference-counted C++ handle & process-wide worker compilation caches
# ============================================================================


class _SharedHandle:
    """Reference-counted owner of a C++ ``LGBMBoostHandle`` pointer.

    Allows multiple unpickled ``FastEnsembleScorer`` / ``FastBooster`` objects
    inside a reused PySpark Python worker to share one compiled C++ model safely
    without double-free or use-after-free.
    """

    __slots__ = ("ptr",)
    _lib_ref = _LIB
    _free_fn = _LIB.lgbm_boost_free

    def __init__(self, ptr: ctypes.c_void_p) -> None:
        if not ptr or not ptr.value:
            raise ValueError("Invalid null LGBMBoostHandle")
        self.ptr = ptr

    def __del__(self) -> None:
        ptr = getattr(self, "ptr", None)
        free_fn = getattr(self, "_free_fn", None)
        if ptr and getattr(ptr, "value", None) and free_fn is not None:
            free_fn(ptr)
            self.ptr = ctypes.c_void_p(0)


_PROCESS_CACHE_LOCK = threading.Lock()
_PROCESS_SCORER_CACHE: OrderedDict[tuple[bytes, int, int], FastEnsembleScorer] = OrderedDict()
_MAX_PROCESS_SCORER_CACHE = 32

_BOOSTER_WRAP_LOCK = threading.Lock()
_BOOSTER_WRAP_CACHE: weakref.WeakKeyDictionary[Any, tuple[int, int, int, FastEnsembleScorer, list[list[Any]] | None]] = (
    weakref.WeakKeyDictionary()
)


# ============================================================================
# Low-level ctypes wrapper around C++ FastEnsembleScorer (fully picklable!)
# ============================================================================


class FastEnsembleScorer:
    """Low-level Python-ABI-independent wrapper around C++ FastEnsembleScorer.

    Supports ``pickle``, ``cloudpickle``, ``dill``, ``copy.deepcopy``, and
    ``SparkContext.broadcast`` out of the box via ``zlib``-compressed model state
    and a process-wide LRU compilation cache on worker processes.
    """

    def __init__(
        self,
        handle: ctypes.c_void_p | _SharedHandle,
        *,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
        source_model_str: str | None = None,
        raw_model_bytes: bytes | None = None,
        source_filepath: Path | None = None,
        compressed_model: bytes | None = None,
        digest: bytes | None = None,
    ) -> None:
        shared = handle if isinstance(handle, _SharedHandle) else _SharedHandle(handle)
        self._init_from_shared_handle(
            shared,
            qs32_block_trees=qs32_block_trees,
            qs64_block_trees=qs64_block_trees,
            source_model_str=source_model_str,
            raw_model_bytes=raw_model_bytes,
            source_filepath=source_filepath,
            compressed_model=compressed_model,
            digest=digest,
        )

    def _init_from_shared_handle(
        self,
        shared: _SharedHandle,
        *,
        qs32_block_trees: int,
        qs64_block_trees: int,
        source_model_str: str | None = None,
        raw_model_bytes: bytes | None = None,
        source_filepath: Path | None = None,
        compressed_model: bytes | None = None,
        digest: bytes | None = None,
    ) -> None:
        self._shared_handle = shared
        self._handle = shared.ptr
        self._qs32_block_trees = int(qs32_block_trees)
        self._qs64_block_trees = int(qs64_block_trees)
        self._source_model_str = source_model_str
        self._raw_model_bytes = raw_model_bytes
        self._source_filepath = source_filepath
        self._compressed_model = compressed_model
        self._digest = digest

        nf = ctypes.c_int32()
        no = ctypes.c_int32()
        ti = ctypes.c_int32()
        tt = ctypes.c_int32()
        ml = ctypes.c_int32()
        q32 = ctypes.c_uint64()
        q64 = ctypes.c_uint64()
        dt = ctypes.c_uint64()
        _check_status(
            _LIB.lgbm_boost_get_metadata(
                self._handle,
                ctypes.byref(nf),
                ctypes.byref(no),
                ctypes.byref(ti),
                ctypes.byref(tt),
                ctypes.byref(ml),
                ctypes.byref(q32),
                ctypes.byref(q64),
                ctypes.byref(dt),
            )
        )
        self.num_features: int = int(nf.value)
        self.num_outputs: int = int(no.value)
        self.total_iterations: int = int(ti.value)
        self.total_trees: int = int(tt.value)
        self.max_num_leaves: int = int(ml.value)
        self.num_qs32_blocks: int = int(q32.value)
        self.num_qs64_blocks: int = int(q64.value)
        self.num_deep_trees: int = int(dt.value)

        n_names = _LIB.lgbm_boost_num_feature_names(self._handle)
        names: list[str] = []
        for i in range(n_names):
            raw_name = _LIB.lgbm_boost_get_feature_name(self._handle, i)
            names.append(raw_name.decode("utf-8", errors="replace") if raw_name else "")
        self.feature_names: list[str] = names

    def _copy_from_cached(self, other: FastEnsembleScorer) -> None:
        self._shared_handle = other._shared_handle
        self._handle = other._handle
        self._qs32_block_trees = other._qs32_block_trees
        self._qs64_block_trees = other._qs64_block_trees
        self._source_model_str = other._source_model_str
        self._raw_model_bytes = other._raw_model_bytes
        self._source_filepath = other._source_filepath
        self._compressed_model = other._compressed_model
        self._digest = other._digest
        self.num_features = other.num_features
        self.num_outputs = other.num_outputs
        self.total_iterations = other.total_iterations
        self.total_trees = other.total_trees
        self.max_num_leaves = other.max_num_leaves
        self.num_qs32_blocks = other.num_qs32_blocks
        self.num_qs64_blocks = other.num_qs64_blocks
        self.num_deep_trees = other.num_deep_trees
        self.feature_names = list(other.feature_names)

    def _get_raw_model_bytes(self) -> bytes:
        if self._raw_model_bytes is not None:
            return self._raw_model_bytes
        if self._source_model_str is not None:
            return self._source_model_str.encode("utf-8")
        if self._compressed_model is not None:
            return zlib.decompress(self._compressed_model)
        if self._source_filepath is not None:
            return self._source_filepath.read_bytes()
        raise RuntimeError("Cannot serialize FastEnsembleScorer without model source bytes")

    def get_model_string(self) -> str:
        if self._source_model_str is not None:
            return self._source_model_str
        raw = self._get_raw_model_bytes()
        self._source_model_str = raw.decode("utf-8")
        return self._source_model_str

    def __getstate__(self) -> tuple[int, bytes, bytes, int, int]:
        if self._compressed_model is None or self._digest is None:
            raw = self._get_raw_model_bytes()
            if self._digest is None:
                self._digest = hashlib.blake2b(raw, digest_size=16).digest()
            if self._compressed_model is None:
                self._compressed_model = zlib.compress(raw, level=6)
            self._raw_model_bytes = None
        return (
            1,
            self._compressed_model,
            self._digest,
            self._qs32_block_trees,
            self._qs64_block_trees,
        )

    def __setstate__(self, state: tuple[int, bytes, bytes, int, int]) -> None:
        _ver, compressed_bytes, digest, qs32, qs64 = state
        cache_key = (digest, int(qs32), int(qs64))

        with _PROCESS_CACHE_LOCK:
            cached = _PROCESS_SCORER_CACHE.get(cache_key)
            if cached is not None:
                _PROCESS_SCORER_CACHE.move_to_end(cache_key)
                self._copy_from_cached(cached)
                return

        raw = zlib.decompress(compressed_bytes)
        handle = ctypes.c_void_p()
        _check_status(
            _LIB.lgbm_boost_create_from_string(
                raw,
                len(raw),
                int(qs32),
                int(qs64),
                ctypes.byref(handle),
            )
        )
        self._init_from_shared_handle(
            _SharedHandle(handle),
            qs32_block_trees=int(qs32),
            qs64_block_trees=int(qs64),
            compressed_model=compressed_bytes,
            digest=digest,
        )

        with _PROCESS_CACHE_LOCK:
            existing = _PROCESS_SCORER_CACHE.get(cache_key)
            if existing is None:
                _PROCESS_SCORER_CACHE[cache_key] = self
                if len(_PROCESS_SCORER_CACHE) > _MAX_PROCESS_SCORER_CACHE:
                    _PROCESS_SCORER_CACHE.popitem(last=False)
            else:
                _PROCESS_SCORER_CACHE.move_to_end(cache_key)
                self._copy_from_cached(existing)

    @classmethod
    def from_model_string(
        cls,
        model_str: str,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
    ) -> FastEnsembleScorer:
        encoded = model_str.encode("utf-8")
        digest = hashlib.blake2b(encoded, digest_size=16).digest()
        cache_key = (digest, int(qs32_block_trees), int(qs64_block_trees))

        with _PROCESS_CACHE_LOCK:
            cached = _PROCESS_SCORER_CACHE.get(cache_key)
            if cached is not None:
                _PROCESS_SCORER_CACHE.move_to_end(cache_key)
                inst = cls.__new__(cls)
                inst._copy_from_cached(cached)
                if inst._source_model_str is None:
                    inst._source_model_str = model_str
                return inst

        handle = ctypes.c_void_p()
        _check_status(
            _LIB.lgbm_boost_create_from_string(
                encoded,
                len(encoded),
                int(qs32_block_trees),
                int(qs64_block_trees),
                ctypes.byref(handle),
            )
        )
        inst = cls(
            handle,
            qs32_block_trees=qs32_block_trees,
            qs64_block_trees=qs64_block_trees,
            source_model_str=model_str,
            digest=digest,
        )
        with _PROCESS_CACHE_LOCK:
            _PROCESS_SCORER_CACHE[cache_key] = inst
            if len(_PROCESS_SCORER_CACHE) > _MAX_PROCESS_SCORER_CACHE:
                _PROCESS_SCORER_CACHE.popitem(last=False)
        return inst

    @classmethod
    def from_model_file(
        cls,
        filepath: str,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
    ) -> FastEnsembleScorer:
        resolved = Path(filepath).resolve()
        raw_bytes = resolved.read_bytes()
        digest = hashlib.blake2b(raw_bytes, digest_size=16).digest()
        cache_key = (digest, int(qs32_block_trees), int(qs64_block_trees))

        with _PROCESS_CACHE_LOCK:
            cached = _PROCESS_SCORER_CACHE.get(cache_key)
            if cached is not None:
                _PROCESS_SCORER_CACHE.move_to_end(cache_key)
                inst = cls.__new__(cls)
                inst._copy_from_cached(cached)
                if inst._raw_model_bytes is None and inst._compressed_model is None and inst._source_model_str is None:
                    inst._raw_model_bytes = raw_bytes
                return inst

        handle = ctypes.c_void_p()
        _check_status(
            _LIB.lgbm_boost_create_from_string(
                raw_bytes,
                len(raw_bytes),
                int(qs32_block_trees),
                int(qs64_block_trees),
                ctypes.byref(handle),
            )
        )
        inst = cls(
            handle,
            qs32_block_trees=qs32_block_trees,
            qs64_block_trees=qs64_block_trees,
            raw_model_bytes=raw_bytes,
            source_filepath=resolved,
            digest=digest,
        )
        with _PROCESS_CACHE_LOCK:
            _PROCESS_SCORER_CACHE[cache_key] = inst
            if len(_PROCESS_SCORER_CACHE) > _MAX_PROCESS_SCORER_CACHE:
                _PROCESS_SCORER_CACHE.popitem(last=False)
        return inst

    def _resolve_out_ptrs(self, n_rows: int, out: np.ndarray) -> tuple[int, int]:
        if not out.flags.c_contiguous:
            raise ValueError("out array must be C-contiguous")
        if out.size != n_rows * self.num_outputs:
            raise ValueError("Output buffer size mismatch")
        if out.dtype == np.float64:
            return out.ctypes.data, 0
        if out.dtype == np.float32:
            return 0, out.ctypes.data
        raise ValueError(f"Unsupported output dtype {out.dtype}; expected float64 or float32")

    def predict_f32(
        self,
        X: np.ndarray,
        out: np.ndarray,
        start_iteration: int = 0,
        num_iteration: int = -1,
        raw_score: bool = False,
        num_threads: int = 0,
        isa: str = "auto",
        kernel: str = "auto",
    ) -> None:
        if X.ndim != 2 or X.dtype != np.float32:
            raise ValueError("X must be a 2D float32 numpy array")
        n_rows, n_cols = X.shape
        if n_cols > 1 and X.strides[1] != 4:
            raise ValueError("X must have contiguous rows (strides[1] == 4)")
        row_stride_elems = (X.strides[0] // 4) if n_rows > 0 else n_cols
        out_f64_ptr, out_f32_ptr = self._resolve_out_ptrs(n_rows, out)

        _check_status(
            _LIB.lgbm_boost_predict_row_major_f32(
                self._handle,
                X.ctypes.data,
                n_rows,
                n_cols,
                row_stride_elems,
                out_f64_ptr,
                out_f32_ptr,
                int(start_iteration),
                int(num_iteration),
                1 if raw_score else 0,
                int(num_threads),
                _parse_isa_id(isa),
                _parse_kernel_id(kernel),
            )
        )

    def predict_f64(
        self,
        X: np.ndarray,
        out: np.ndarray,
        start_iteration: int = 0,
        num_iteration: int = -1,
        raw_score: bool = False,
        num_threads: int = 0,
        isa: str = "auto",
        kernel: str = "auto",
    ) -> None:
        if X.ndim != 2 or X.dtype != np.float64:
            raise ValueError("X must be a 2D float64 numpy array")
        n_rows, n_cols = X.shape
        if n_cols > 1 and X.strides[1] != 8:
            raise ValueError("X must have contiguous rows (strides[1] == 8)")
        row_stride_elems = (X.strides[0] // 8) if n_rows > 0 else n_cols
        out_f64_ptr, out_f32_ptr = self._resolve_out_ptrs(n_rows, out)

        _check_status(
            _LIB.lgbm_boost_predict_row_major_f64(
                self._handle,
                X.ctypes.data,
                n_rows,
                n_cols,
                row_stride_elems,
                out_f64_ptr,
                out_f32_ptr,
                int(start_iteration),
                int(num_iteration),
                1 if raw_score else 0,
                int(num_threads),
                _parse_isa_id(isa),
                _parse_kernel_id(kernel),
            )
        )

    def predict_columnar(
        self,
        columns: list[np.ndarray],
        out: np.ndarray,
        start_iteration: int = 0,
        num_iteration: int = -1,
        raw_score: bool = False,
        num_threads: int = 0,
        isa: str = "auto",
        kernel: str = "auto",
    ) -> None:
        n_cols = len(columns)
        if n_cols == 0:
            raise ValueError("Empty column list")

        col_ptrs = (ctypes.c_void_p * n_cols)()
        col_dtypes = (ctypes.c_uint8 * n_cols)()
        n_rows = 0

        for idx, arr in enumerate(columns):
            if arr.ndim != 1 or not arr.flags.c_contiguous:
                raise ValueError(f"Column {idx} must be a 1D C-contiguous numpy array")
            if idx == 0:
                n_rows = arr.shape[0]
            elif arr.shape[0] != n_rows:
                raise ValueError("All columns must have identical row counts")
            dt_code = _COLUMN_DTYPE_CODES.get(arr.dtype)
            if dt_code is None:
                raise ValueError(f"Unsupported column dtype {arr.dtype} at column {idx}")
            col_ptrs[idx] = arr.ctypes.data
            col_dtypes[idx] = dt_code

        out_f64_ptr, out_f32_ptr = self._resolve_out_ptrs(n_rows, out)

        _check_status(
            _LIB.lgbm_boost_predict_columnar(
                self._handle,
                col_ptrs,
                col_dtypes,
                n_rows,
                n_cols,
                out_f64_ptr,
                out_f32_ptr,
                int(start_iteration),
                int(num_iteration),
                1 if raw_score else 0,
                int(num_threads),
                _parse_isa_id(isa),
                _parse_kernel_id(kernel),
            )
        )


def _extract_1d_numeric_column(col_obj: Any) -> np.ndarray:
    """Convert a 1D pandas.Series or numpy.ndarray into a C-contiguous supported 1D ndarray."""
    if isinstance(col_obj, np.ndarray):
        arr = col_obj
        if arr.ndim == 1 and arr.flags.c_contiguous and arr.dtype in _COLUMN_DTYPE_CODES:
            return arr
        return np.ascontiguousarray(arr, dtype=np.float64).ravel()

    if hasattr(col_obj, "to_numpy"):
        col_arr = col_obj.to_numpy(copy=False)
        if (
            isinstance(col_arr, np.ndarray)
            and col_arr.ndim == 1
            and col_arr.flags.c_contiguous
            and col_arr.dtype in _COLUMN_DTYPE_CODES
        ):
            return col_arr
        return np.ascontiguousarray(col_obj.to_numpy(dtype=np.float64, na_value=np.nan))

    return np.ascontiguousarray(col_obj, dtype=np.float64).ravel()


# ============================================================================
# High-level user-facing FastBooster API
# ============================================================================


class FastBooster:
    """High-throughput exact float64 SIMD batch scorer compatible with LightGBM Booster models.

    Fully supports ``pickle``, ``cloudpickle``, ``dill``, and ``SparkContext.broadcast``
    so instances created on a PySpark driver can be sent directly to worker UDFs without
    ``ctypes`` pointer pickling errors, with automatic per-worker compilation caching.
    """

    def __init__(
        self,
        model: Any,
        *,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
        pandas_categorical: list[list[Any]] | None = None,
    ) -> None:
        self.pandas_categorical: list[list[Any]] | None = pandas_categorical
        self._pandas_cat_indices: list[Any] | None = None
        self._pandas_identity_luts: dict[tuple[int, int], np.ndarray] = {}

        if isinstance(model, FastBooster):
            self._scorer = model._scorer
            if self.pandas_categorical is None:
                self.pandas_categorical = model.pandas_categorical
            return

        if isinstance(model, FastEnsembleScorer):
            self._scorer = model
            return

        # Support sklearn-API estimators (LGBMClassifier, LGBMRegressor, LGBMRanker)
        if hasattr(model, "booster_"):
            model = model.booster_

        # Support lightgbm.Booster directly (with fast WeakKeyDictionary cache for repeated calls in UDF loops!)
        if hasattr(model, "model_to_string"):
            cur_trees = int(model.num_trees()) if hasattr(model, "num_trees") and callable(model.num_trees) else -1
            if pandas_categorical is None:
                try:
                    with _BOOSTER_WRAP_LOCK:
                        cached_entry = _BOOSTER_WRAP_CACHE.get(model)
                    if (
                        cached_entry is not None
                        and cached_entry[0] == cur_trees
                        and cached_entry[1] == int(qs32_block_trees)
                        and cached_entry[2] == int(qs64_block_trees)
                    ):
                        self._scorer = cached_entry[3]
                        self.pandas_categorical = cached_entry[4]
                        return
                except TypeError:
                    pass

            model_str = model.model_to_string()
            if self.pandas_categorical is None:
                pcat = getattr(model, "pandas_categorical", None)
                if pcat is not None:
                    self.pandas_categorical = pcat
                else:
                    self.pandas_categorical = _load_pandas_categorical(model_str=model_str)
            self._scorer = FastEnsembleScorer.from_model_string(
                model_str,
                qs32_block_trees=qs32_block_trees,
                qs64_block_trees=qs64_block_trees,
            )
            try:
                with _BOOSTER_WRAP_LOCK:
                    _BOOSTER_WRAP_CACHE[model] = (
                        cur_trees,
                        int(qs32_block_trees),
                        int(qs64_block_trees),
                        self._scorer,
                        self.pandas_categorical,
                    )
            except TypeError:
                pass
            return

        if isinstance(model, Path):
            if self.pandas_categorical is None:
                self.pandas_categorical = _load_pandas_categorical(file_path=model)
            self._scorer = FastEnsembleScorer.from_model_file(
                str(model),
                qs32_block_trees=qs32_block_trees,
                qs64_block_trees=qs64_block_trees,
            )
            return

        if isinstance(model, str):
            if "\nTree=" in model or model.startswith("tree\n") or model.startswith("tree\r\n"):
                if self.pandas_categorical is None:
                    self.pandas_categorical = _load_pandas_categorical(model_str=model)
                self._scorer = FastEnsembleScorer.from_model_string(
                    model,
                    qs32_block_trees=qs32_block_trees,
                    qs64_block_trees=qs64_block_trees,
                )
            else:
                if self.pandas_categorical is None:
                    self.pandas_categorical = _load_pandas_categorical(file_path=model)
                self._scorer = FastEnsembleScorer.from_model_file(
                    model,
                    qs32_block_trees=qs32_block_trees,
                    qs64_block_trees=qs64_block_trees,
                )
            return

        raise TypeError(
            f"Unsupported model type {type(model)!r}. Pass a lightgbm.Booster, "
            "LGBMModel, file path, or model string."
        )

    def __getstate__(self) -> tuple[int, tuple[int, bytes, bytes, int, int], list[list[Any]] | None]:
        return (1, self._scorer.__getstate__(), self.pandas_categorical)

    def __setstate__(self, state: tuple[int, tuple[int, bytes, bytes, int, int], list[list[Any]] | None]) -> None:
        _ver, scorer_state, pcat = state
        scorer = FastEnsembleScorer.__new__(FastEnsembleScorer)
        scorer.__setstate__(scorer_state)
        self._scorer = scorer
        self.pandas_categorical = pcat
        self._pandas_cat_indices = None
        self._pandas_identity_luts = {}

    @classmethod
    def from_file(
        cls,
        filepath: str | Path,
        *,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
    ) -> FastBooster:
        return cls(
            Path(filepath),
            qs32_block_trees=qs32_block_trees,
            qs64_block_trees=qs64_block_trees,
        )

    @classmethod
    def from_string(
        cls,
        model_str: str,
        *,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
    ) -> FastBooster:
        return cls(
            FastEnsembleScorer.from_model_string(
                model_str,
                qs32_block_trees=qs32_block_trees,
                qs64_block_trees=qs64_block_trees,
            ),
            pandas_categorical=_load_pandas_categorical(model_str=model_str),
        )

    @classmethod
    def from_mlflow(
        cls,
        model_uri_or_path: str | Path,
        *,
        dst_path: str | Path | None = None,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
    ) -> FastBooster:
        """Load a ``FastBooster`` directly from an MLflow model URI or local artifact folder."""
        from .spark import extract_model_string_from_mlflow

        model_str = extract_model_string_from_mlflow(model_uri_or_path, dst_path=dst_path)
        return cls.from_string(
            model_str,
            qs32_block_trees=qs32_block_trees,
            qs64_block_trees=qs64_block_trees,
        )

    def model_to_string(self) -> str:
        """Return the underlying LightGBM model text representation."""
        return self._scorer.get_model_string()

    def to_spark_udf(
        self,
        spark: Any,
        *,
        result_type: str = "double",
        num_threads: int = 1,
        raw_score: bool = False,
        start_iteration: int = 0,
        num_iteration: int = -1,
    ) -> Any:
        """Create a broadcast-backed PySpark ``pandas_udf`` compatible with ``F.struct(*cols)``."""
        from .spark import spark_udf

        return spark_udf(
            spark,
            self,
            result_type=result_type,
            num_threads=num_threads,
            raw_score=raw_score,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
        )

    @property
    def num_features(self) -> int:
        return self._scorer.num_features

    @property
    def num_outputs(self) -> int:
        return self._scorer.num_outputs

    @property
    def total_iterations(self) -> int:
        return self._scorer.total_iterations

    @property
    def total_trees(self) -> int:
        return self._scorer.total_trees

    @property
    def feature_names(self) -> list[str]:
        return self._scorer.feature_names

    def _encode_pandas_categorical_column(
        self,
        cat_ord_idx: int,
        series: Any,
    ) -> np.ndarray:
        cat_acc = series.cat
        codes = np.asarray(cat_acc.codes)
        cur_cats = cat_acc.categories
        n_cats = len(cur_cats)

        if self.pandas_categorical is not None:
            if self._pandas_cat_indices is None:
                import pandas as pd

                self._pandas_cat_indices = [pd.Index(c) for c in self.pandas_categorical]

            train_idx = self._pandas_cat_indices[cat_ord_idx]
            if cur_cats.equals(train_idx):
                key = (cat_ord_idx, n_cats)
                lut = self._pandas_identity_luts.get(key)
                if lut is None:
                    lut = np.empty(n_cats + 1, dtype=np.float64)
                    lut[0] = np.nan
                    lut[1:] = np.arange(n_cats, dtype=np.float64)
                    self._pandas_identity_luts[key] = lut
                return lut[codes + 1]

            indexer = train_idx.get_indexer(cur_cats)
            lut = np.empty(n_cats + 1, dtype=np.float64)
            lut[0] = np.nan
            lut[1:] = np.where(indexer >= 0, indexer.astype(np.float64), np.nan)
            return lut[codes + 1]

        lut = np.empty(n_cats + 1, dtype=np.float64)
        lut[0] = np.nan
        lut[1:] = np.arange(n_cats, dtype=np.float64)
        return lut[codes + 1]

    def _prepare_named_columns(
        self,
        get_col_fn: Any,
        shared_numeric_cache: dict[str, np.ndarray] | None = None,
    ) -> tuple[list[np.ndarray], int]:
        if not self.feature_names or len(self.feature_names) != self.num_features:
            raise ValueError(
                "Model does not contain feature_names metadata required for name-based alignment."
            )

        series_list = [get_col_fn(name) for name in self.feature_names]
        cat_count = sum(
            1 for s in series_list if getattr(getattr(s, "dtype", None), "name", "") == "category"
        )
        if self.pandas_categorical is not None and cat_count != len(self.pandas_categorical):
            raise ValueError(
                "train and valid dataset categorical_feature do not match: "
                f"expected {len(self.pandas_categorical)} pandas category columns, got {cat_count}"
            )

        cols: list[np.ndarray] = []
        cat_ord_idx = 0
        n_rows = 0
        for name, col_obj in zip(self.feature_names, series_list):
            dt_name = getattr(getattr(col_obj, "dtype", None), "name", "")
            if dt_name == "category":
                arr = self._encode_pandas_categorical_column(cat_ord_idx, col_obj)
                cat_ord_idx += 1
            elif shared_numeric_cache is not None:
                cached_arr = shared_numeric_cache.get(name)
                if cached_arr is None:
                    cached_arr = _extract_1d_numeric_column(col_obj)
                    shared_numeric_cache[name] = cached_arr
                arr = cached_arr
            else:
                arr = _extract_1d_numeric_column(col_obj)

            if not cols:
                n_rows = arr.shape[0]
            cols.append(arr)

        return cols, n_rows

    def _allocate_or_validate_out(
        self,
        n_rows: int,
        out: np.ndarray | None,
        dtype: Any,
    ) -> np.ndarray:
        k = self._scorer.num_outputs
        expected_shape = (n_rows,) if k == 1 else (n_rows, k)
        if out is None:
            out_dtype = np.dtype(dtype)
            if out_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
                raise ValueError(
                    f"dtype must be float64 or float32, got {out_dtype}"
                )
            return np.empty(expected_shape, dtype=out_dtype)

        if (
            out.dtype not in (np.dtype(np.float64), np.dtype(np.float32))
            or not out.flags.c_contiguous
            or out.shape != expected_shape
        ):
            raise ValueError(
                f"out must be C-contiguous float64 or float32 ndarray with shape {expected_shape}, "
                f"got dtype={out.dtype}, shape={out.shape}"
            )
        return out

    def predict(
        self,
        data: Any,
        start_iteration: int = 0,
        num_iteration: int = -1,
        raw_score: bool = False,
        *,
        num_threads: int = 0,
        isa: str = "auto",
        kernel: str = "auto",
        align_features: bool = False,
        dtype: Any = np.float64,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score a batch of samples using exact float64 SIMD tree evaluation.

        Accepts:
        - ``numpy.ndarray`` (row-major, Fortran-major, or strided views)
        - ``pandas.DataFrame`` (zero-copy per-column extraction; set ``align_features=True``
          to select ``self.feature_names`` by name without copying via ``df.loc[:, ...]``)
        - ``Mapping[str, pd.Series | np.ndarray]`` (zero-copy dict of columns, ideal inside
          PySpark ``@F.pandas_udf`` ``*args`` without calling ``pd.concat``!)
        """
        # 1. Fast path for numpy.ndarray
        if isinstance(data, np.ndarray):
            arr = data
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            elif arr.ndim != 2:
                raise ValueError(f"Expected 2D input array, got {arr.ndim}D")

            n_rows, n_cols = arr.shape
            out_arr = self._allocate_or_validate_out(n_rows, out, dtype)
            if n_rows == 0:
                return out_arr

            if arr.dtype == np.float64 and (n_cols <= 1 or arr.strides[1] == 8):
                self._scorer.predict_f64(
                    arr,
                    out_arr,
                    start_iteration,
                    num_iteration,
                    raw_score,
                    num_threads,
                    isa,
                    kernel,
                )
                return out_arr

            if arr.dtype == np.float32 and (n_cols <= 1 or arr.strides[1] == 4):
                self._scorer.predict_f32(
                    arr,
                    out_arr,
                    start_iteration,
                    num_iteration,
                    raw_score,
                    num_threads,
                    isa,
                    kernel,
                )
                return out_arr

            if arr.strides[0] == arr.itemsize and arr.dtype in _COLUMN_DTYPE_CODES:
                cols = [arr[:, j] for j in range(n_cols)]
                self._scorer.predict_columnar(
                    cols,
                    out_arr,
                    start_iteration,
                    num_iteration,
                    raw_score,
                    num_threads,
                    isa,
                    kernel,
                )
                return out_arr

            arr_f64 = np.ascontiguousarray(arr, dtype=np.float64)
            self._scorer.predict_f64(
                arr_f64,
                out_arr,
                start_iteration,
                num_iteration,
                raw_score,
                num_threads,
                isa,
                kernel,
            )
            return out_arr

        # 2. Zero-concat dict / Mapping of named 1D Series or arrays (`{col_name: series}`)
        if isinstance(data, Mapping):
            cols, n_rows = self._prepare_named_columns(lambda name: data[name])
            out_arr = self._allocate_or_validate_out(n_rows, out, dtype)
            if n_rows > 0:
                self._scorer.predict_columnar(
                    cols,
                    out_arr,
                    start_iteration,
                    num_iteration,
                    raw_score,
                    num_threads,
                    isa,
                    kernel,
                )
            return out_arr

        # 3. Zero-copy columnar path for pandas.DataFrame (avoids full float64 matrix copy!)
        if hasattr(data, "dtypes") and hasattr(data, "shape") and hasattr(data, "iloc"):
            n_rows, n_cols = data.shape
            out_arr = self._allocate_or_validate_out(n_rows, out, dtype)
            if n_rows == 0:
                return out_arr

            if align_features:
                cols, _ = self._prepare_named_columns(lambda name: data[name])
                self._scorer.predict_columnar(
                    cols,
                    out_arr,
                    start_iteration,
                    num_iteration,
                    raw_score,
                    num_threads,
                    isa,
                    kernel,
                )
                return out_arr

            dtypes = list(data.dtypes)
            cat_positions = [j for j, dt in enumerate(dtypes) if getattr(dt, "name", "") == "category"]
            if self.pandas_categorical is not None and len(cat_positions) != len(self.pandas_categorical):
                raise ValueError(
                    "train and valid dataset categorical_feature do not match: "
                    f"expected {len(self.pandas_categorical)} pandas category columns, got {len(cat_positions)}"
                )

            cols = []
            cat_ord_idx = 0
            for j in range(n_cols):
                series = data.iloc[:, j]
                if getattr(dtypes[j], "name", "") == "category":
                    col_arr = self._encode_pandas_categorical_column(cat_ord_idx, series)
                    cat_ord_idx += 1
                    cols.append(col_arr)
                    continue

                cols.append(_extract_1d_numeric_column(series))

            self._scorer.predict_columnar(
                cols,
                out_arr,
                start_iteration,
                num_iteration,
                raw_score,
                num_threads,
                isa,
                kernel,
            )
            return out_arr

        # 4. Generic iterable / list-of-lists fallback
        arr_f64 = np.ascontiguousarray(data, dtype=np.float64)
        if arr_f64.ndim == 1:
            arr_f64 = arr_f64.reshape(1, -1)
        out_arr = self._allocate_or_validate_out(arr_f64.shape[0], out, dtype)
        if arr_f64.shape[0] > 0:
            self._scorer.predict_f64(
                arr_f64,
                out_arr,
                start_iteration,
                num_iteration,
                raw_score,
                num_threads,
                isa,
                kernel,
            )
        return out_arr


# ============================================================================
# Multi-model / CV-Fold Ensemble Scorer (FastEnsemble)
# ============================================================================


class FastEnsemble:
    """High-throughput multi-model (CV fold) ensemble scorer with shared column extraction.

    Eliminates ``pd.concat``, repeated ``X.loc[:, model.feature_names]`` DataFrame copies,
    and per-batch C++ recompilation when averaging predictions across K LightGBM models.
    Fully picklable via ``pickle``, ``cloudpickle``, ``dill``, and ``SparkContext.broadcast``.
    """

    def __init__(
        self,
        models: Sequence[Any],
        *,
        weights: Sequence[float] | None = None,
        normalize_weights: bool = True,
        qs32_block_trees: int = 64,
        qs64_block_trees: int = 64,
    ) -> None:
        if not models:
            raise ValueError("FastEnsemble requires at least one model")

        self.models: tuple[FastBooster, ...] = tuple(
            m
            if isinstance(m, FastBooster)
            else FastBooster(
                m,
                qs32_block_trees=qs32_block_trees,
                qs64_block_trees=qs64_block_trees,
            )
            for m in models
        )

        k0 = self.models[0].num_outputs
        for idx, m in enumerate(self.models[1:], start=1):
            if m.num_outputs != k0:
                raise ValueError(
                    f"All models in FastEnsemble must have identical num_outputs; "
                    f"model 0 has {k0}, model {idx} has {m.num_outputs}"
                )

        if weights is None:
            w = np.full(len(self.models), 1.0 / len(self.models), dtype=np.float64)
        else:
            if len(weights) != len(self.models):
                raise ValueError(
                    f"weights length ({len(weights)}) must match models length ({len(self.models)})"
                )
            w = np.asarray(weights, dtype=np.float64).copy()
            if normalize_weights:
                w_sum = float(np.sum(w))
                if w_sum == 0.0:
                    raise ValueError("Sum of weights cannot be zero when normalize_weights=True")
                w /= w_sum
        self.weights: tuple[float, ...] = tuple(float(x) for x in w)

        seen: set[str] = set()
        union_feats: list[str] = []
        for m in self.models:
            for fname in m.feature_names:
                if fname not in seen:
                    seen.add(fname)
                    union_feats.append(fname)
        self.feature_names: list[str] = union_feats

    @property
    def num_models(self) -> int:
        return len(self.models)

    @property
    def num_outputs(self) -> int:
        return self.models[0].num_outputs

    def to_spark_udf(
        self,
        spark: Any,
        *,
        result_type: str = "double",
        num_threads: int = 1,
        raw_score: bool = False,
    ) -> Any:
        """Create a broadcast-backed PySpark ``pandas_udf`` scoring all CV folds in one pass."""
        from .spark import spark_udf

        return spark_udf(
            spark,
            self,
            result_type=result_type,
            num_threads=num_threads,
            raw_score=raw_score,
        )

    def predict(
        self,
        data: Any,
        start_iteration: int = 0,
        num_iteration: int = -1,
        raw_score: bool = False,
        *,
        num_threads: int = 0,
        isa: str = "auto",
        kernel: str = "auto",
        align_features: bool = True,
        dtype: Any = np.float64,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute weighted/averaged predictions across all ensemble models.

        When ``data`` is a ``pandas.DataFrame`` or ``dict[str, Series | ndarray]`` and
        ``align_features=True`` (default), each model selects its own ``model.feature_names``
        by name while sharing extracted 1D numeric column buffers across all models
        (zero ``X.loc[:, model.feature_names]`` DataFrame copies!).
        """
        out_dtype = np.dtype(dtype)
        if out_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
            raise ValueError(f"dtype must be float64 or float32, got {out_dtype}")

        # Single-model shortcut
        if len(self.models) == 1 and self.weights[0] == 1.0:
            use_align = align_features and (
                isinstance(data, Mapping)
                or (
                    hasattr(data, "columns")
                    and bool(self.models[0].feature_names)
                    and set(self.models[0].feature_names).issubset(set(data.columns))
                )
            )
            return self.models[0].predict(
                data,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                raw_score=raw_score,
                num_threads=num_threads,
                isa=isa,
                kernel=kernel,
                align_features=use_align,
                dtype=out_dtype,
                out=out,
            )

        # Shared column-extraction fast path for DataFrame or dict[str, Series/ndarray]
        is_mapping = isinstance(data, Mapping)
        is_df = hasattr(data, "dtypes") and hasattr(data, "shape") and hasattr(data, "columns")

        can_align_named = False
        if is_mapping:
            can_align_named = True
        elif is_df and align_features and all(bool(m.feature_names) for m in self.models):
            avail_cols = set(data.columns)
            can_align_named = all(set(m.feature_names).issubset(avail_cols) for m in self.models)

        if can_align_named:
            get_col = (lambda name: data[name])
            shared_num_cache: dict[str, np.ndarray] = {}

            first_cols, n_rows = self.models[0]._prepare_named_columns(get_col, shared_num_cache)
            out_arr = self.models[0]._allocate_or_validate_out(n_rows, out, out_dtype)
            if n_rows == 0:
                return out_arr

            k = self.num_outputs
            acc_shape = (n_rows,) if k == 1 else (n_rows, k)
            acc = out_arr if out_arr.dtype == np.float64 else np.empty(acc_shape, dtype=np.float64)
            fold_buf = np.empty(acc_shape, dtype=np.float64)

            self.models[0]._scorer.predict_columnar(
                first_cols,
                fold_buf,
                start_iteration,
                num_iteration,
                raw_score,
                num_threads,
                isa,
                kernel,
            )
            np.multiply(fold_buf, self.weights[0], out=acc)

            for m, w in zip(self.models[1:], self.weights[1:]):
                m_cols, _ = m._prepare_named_columns(get_col, shared_num_cache)
                m._scorer.predict_columnar(
                    m_cols,
                    fold_buf,
                    start_iteration,
                    num_iteration,
                    raw_score,
                    num_threads,
                    isa,
                    kernel,
                )
                if w == 1.0:
                    acc += fold_buf
                else:
                    acc += fold_buf * w

            if out_arr.dtype == np.float32:
                out_arr[:] = acc
            return out_arr

        # General ndarray / positional DataFrame path
        first_pred = self.models[0].predict(
            data,
            start_iteration=start_iteration,
            num_iteration=num_iteration,
            raw_score=raw_score,
            num_threads=num_threads,
            isa=isa,
            kernel=kernel,
            dtype=np.float64,
        )
        n_rows = first_pred.shape[0]
        out_arr = self.models[0]._allocate_or_validate_out(n_rows, out, out_dtype)
        if n_rows == 0:
            return out_arr

        acc = out_arr if out_arr.dtype == np.float64 else np.empty_like(first_pred, dtype=np.float64)
        np.multiply(first_pred, self.weights[0], out=acc)
        fold_buf = first_pred

        for m, w in zip(self.models[1:], self.weights[1:]):
            m.predict(
                data,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                raw_score=raw_score,
                num_threads=num_threads,
                isa=isa,
                kernel=kernel,
                dtype=np.float64,
                out=fold_buf,
            )
            if w == 1.0:
                acc += fold_buf
            else:
                acc += fold_buf * w

        if out_arr.dtype == np.float32:
            out_arr[:] = acc
        return out_arr
