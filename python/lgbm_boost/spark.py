"""Drop-in MLflow & PySpark integration helpers for ``lgbm_boost.FastBooster`` & ``FastEnsemble``.

All external dependencies (``mlflow``, ``pyspark``, ``pandas``, ``dill``, ``cloudpickle``)
are imported lazily so ``lgbm_boost`` keeps zero hard dependencies beyond ``numpy``.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from pathlib import Path
import pickle
from typing import Any
import zlib

import numpy as np

from . import FastBooster, FastEnsemble

__all__ = [
    "extract_model_string_from_mlflow",
    "spark_udf",
]

# Per-Python-worker LRU cache on Spark executors so reused Python workers
# (`spark.python.worker.reuse=true`) compile `FastBooster` only ONCE per executor!
_WORKER_BOOSTER_CACHE: OrderedDict[int, FastBooster] = OrderedDict()
_MAX_WORKER_CACHE_ENTRIES = 16


def _get_or_compile_worker_booster(bc_id: int, compressed_bytes: bytes) -> FastBooster:
    fb = _WORKER_BOOSTER_CACHE.get(bc_id)
    if fb is not None:
        _WORKER_BOOSTER_CACHE.move_to_end(bc_id)
        return fb

    model_str = zlib.decompress(compressed_bytes).decode("utf-8")
    fb = FastBooster.from_string(model_str)
    _WORKER_BOOSTER_CACHE[bc_id] = fb
    if len(_WORKER_BOOSTER_CACHE) > _MAX_WORKER_CACHE_ENTRIES:
        _WORKER_BOOSTER_CACHE.popitem(last=False)
    return fb


def _extract_booster_model_string_from_object(obj: Any) -> str:
    """Extract LightGBM text model from Booster, sklearn LGBMModel, or single-step Pipeline."""
    if isinstance(obj, FastBooster):
        return obj.model_to_string()

    if hasattr(obj, "steps") and isinstance(obj.steps, list):
        if len(obj.steps) != 1:
            raise ValueError(
                f"Cannot convert multi-step sklearn Pipeline ({[n for n, _ in obj.steps]}) "
                "to pure LightGBM FastBooster without skipping preprocessing steps."
            )
        obj = obj.steps[0][1]

    if hasattr(obj, "booster_"):
        obj = obj.booster_
    elif hasattr(obj, "_Booster"):
        obj = obj._Booster

    if hasattr(obj, "model_to_string"):
        return obj.model_to_string()

    raise TypeError(
        f"Loaded object of type {type(obj)!r} is not a LightGBM Booster or LGBMModel."
    )


def _load_serialized_file_to_model_string(file_path: Path) -> str:
    with file_path.open("rb") as f:
        head = f.read(256)
    if head.startswith((b"tree\n", b"tree\r\n")) or b"\nTree=" in head:
        return file_path.read_text(encoding="utf-8")

    raw = file_path.read_bytes()
    loaders = [pickle.loads]
    try:
        import cloudpickle  # type: ignore[import-not-found]

        loaders.append(cloudpickle.loads)
    except ImportError:
        pass
    try:
        import dill  # type: ignore[import-not-found]

        loaders.append(dill.loads)
    except ImportError:
        pass

    last_err: Exception | None = None
    for loader in loaders:
        try:
            obj = loader(raw)
            return _extract_booster_model_string_from_object(obj)
        except Exception as exc:
            last_err = exc

    raise RuntimeError(
        f"Failed to extract LightGBM model from file {file_path}"
    ) from last_err


def extract_model_string_from_mlflow(
    model_uri_or_path: str | Path,
    *,
    dst_path: str | Path | None = None,
) -> str:
    """Resolve an MLflow model URI (e.g. ``models:/name/version``) or local directory/file
    into a raw LightGBM ``model_str`` on the driver without running ``mlflow.pyfunc`` on workers.
    """
    local_path: Path
    if isinstance(model_uri_or_path, Path) or Path(str(model_uri_or_path)).exists():
        local_path = Path(model_uri_or_path)
    else:
        import mlflow.artifacts  # type: ignore[import-not-found]

        dl_kwargs: dict[str, Any] = {"artifact_uri": str(model_uri_or_path)}
        if dst_path is not None:
            Path(dst_path).mkdir(parents=True, exist_ok=True)
            dl_kwargs["dst_path"] = str(dst_path)
        downloaded = mlflow.artifacts.download_artifacts(**dl_kwargs)
        local_path = Path(downloaded)

    if local_path.is_file():
        return _load_serialized_file_to_model_string(local_path)

    if not local_path.is_dir():
        raise FileNotFoundError(f"MLflow artifact path does not exist: {local_path}")

    for direct_name in ("model.lgb", "model.txt", "lgb_model.txt"):
        cand = local_path / direct_name
        if cand.is_file():
            return _load_serialized_file_to_model_string(cand)

    mlmodel_file = local_path / "MLmodel"
    if mlmodel_file.is_file():
        for raw_line in mlmodel_file.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            for prefix in ("data:", "pickled_model:", "model_path:"):
                if stripped.startswith(prefix):
                    rel = stripped[len(prefix) :].strip().strip("'\"")
                    cand = local_path / rel
                    if cand.is_file():
                        return _load_serialized_file_to_model_string(cand)

    for pattern in ("*.lgb", "*.txt", "*.pkl", "*.pickle", "*.dill"):
        matches = [
            p
            for p in sorted(local_path.glob(pattern))
            if p.name not in ("requirements.txt", "conda.yaml", "python_env.yaml", "features.txt")
        ]
        if matches:
            return _load_serialized_file_to_model_string(matches[0])

    raise FileNotFoundError(
        f"Could not locate a LightGBM model file (.lgb/.txt/.pkl/.dill) inside {local_path}"
    )


def spark_udf(
    spark: Any,
    model: str | Path | FastBooster | FastEnsemble | Sequence[Any] | Any,
    *,
    result_type: str = "double",
    num_threads: int = 1,
    raw_score: bool = False,
    start_iteration: int = 0,
    num_iteration: int = -1,
    dst_path: str | Path | None = None,
) -> Any:
    """Drop-in high-speed replacement for ``mlflow.pyfunc.spark_udf(spark, model_uri, result_type='double')``.

    Accepts a single model (MLflow URI, file path, ``Booster``, ``LGBMModel``, ``FastBooster``)
    OR a ``FastEnsemble`` / list of CV-fold models!
    """
    import pandas as pd
    import pyspark.sql.functions as F  # type: ignore[import-not-found]

    scorer_obj: FastBooster | FastEnsemble
    if isinstance(model, (FastBooster, FastEnsemble)):
        scorer_obj = model
    elif isinstance(model, Sequence) and not isinstance(model, (str, bytes, Path)):
        scorer_obj = FastEnsemble(model)
    elif hasattr(model, "model_to_string") or hasattr(model, "booster_"):
        scorer_obj = FastBooster(model)
    else:
        model_str = extract_model_string_from_mlflow(model, dst_path=dst_path)
        scorer_obj = FastBooster.from_string(model_str)

    if scorer_obj.num_outputs != 1 and result_type in ("double", "float"):
        raise ValueError(
            f"Model produces {scorer_obj.num_outputs} outputs per row; "
            f"use result_type='array<{result_type}>' instead of {result_type!r}."
        )

    # FastBooster and FastEnsemble are now natively picklable with zlib compression
    # and hit the per-worker _PROCESS_SCORER_CACHE automatically on unpickle!
    bc_scorer = spark.sparkContext.broadcast(scorer_obj)
    out_np_dtype = (
        np.float32
        if "float" in str(result_type).lower() and "double" not in str(result_type).lower()
        else np.float64
    )
    is_array_output = scorer_obj.num_outputs > 1

    if isinstance(scorer_obj, FastBooster):
        has_pcat = scorer_obj.pandas_categorical is not None and len(scorer_obj.pandas_categorical) > 0
    else:
        has_pcat = any(
            m.pandas_categorical is not None and len(m.pandas_categorical) > 0
            for m in scorer_obj.models
        )

    @F.pandas_udf(result_type)
    def _predict_iter(batch_iter: Iterator[pd.DataFrame]) -> Iterator[pd.Series]:
        worker_model = bc_scorer.value

        for pdf in batch_iter:
            if len(pdf) == 0:
                yield pd.Series([], dtype=out_np_dtype if not is_array_output else object)
                continue

            if has_pcat:
                str_cols = [
                    c
                    for c, dt in zip(pdf.columns, pdf.dtypes)
                    if getattr(dt, "name", "") in ("object", "string", "str")
                    or getattr(dt, "kind", "") in ("O", "U", "S")
                ]
                if str_cols:
                    pdf = pdf.copy(deep=False)
                    for c in str_cols:
                        pdf[c] = pdf[c].astype("category")

            preds = worker_model.predict(
                pdf,
                start_iteration=start_iteration,
                num_iteration=num_iteration,
                raw_score=raw_score,
                num_threads=num_threads,
                dtype=out_np_dtype,
            )
            if not is_array_output:
                yield pd.Series(preds, copy=False)
            else:
                yield pd.Series(list(preds))

    return _predict_iter
