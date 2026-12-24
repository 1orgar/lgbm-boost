from __future__ import annotations

import os
from pathlib import Path
import pickle
import subprocess
import tempfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from lgbm_boost import FastBooster
from lgbm_boost.spark import _get_or_compile_worker_booster, extract_model_string_from_mlflow

PROJECT_ROOT = Path(__file__).resolve().parent.parent
X86_CLI = PROJECT_ROOT / "build_x86" / "fast_scorer_cli"


@pytest.mark.parametrize("objective", ["binary", "regression", "multiclass"])
@pytest.mark.parametrize("num_leaves", [15, 31, 32, 55, 64, 110])
@pytest.mark.parametrize("max_cat", [12, 32, 180])
def test_issue1_categorical_features_exact_parity(
    objective: str, num_leaves: int, max_cat: int
) -> None:
    """Reproduces Issue #1 ([categorical_feature: 4,5,6,7,8]) across all leaf tiers & cardinalities."""
    rng = np.random.default_rng(1000 + num_leaves + max_cat)
    n_train, n_test, n_cols = 900, 333, 12
    cat_cols = [4, 5, 6, 7, 8]

    X_train = rng.normal(size=(n_train, n_cols)).astype(np.float64)
    for c in cat_cols:
        X_train[:, c] = rng.integers(0, max_cat, size=n_train).astype(np.float64)
        X_train[rng.random(n_train) < 0.08, c] = np.nan
    X_train[rng.random(X_train.shape) < 0.05] = np.nan

    signal = (
        X_train[:, 0]
        + np.isin(X_train[:, 4], [1, 3, max_cat - 1]).astype(np.float64) * 1.5
        - np.isin(X_train[:, 7], [0, 2, max_cat // 2]).astype(np.float64) * 1.2
    )
    signal = np.nan_to_num(signal, nan=0.0)

    params: dict = {
        "objective": objective,
        "num_leaves": num_leaves,
        "min_data_in_leaf": 3,
        "min_data_per_group": 2,
        "max_cat_threshold": 64,
        "verbose": -1,
        "seed": 42,
    }
    if objective == "binary":
        y_train = (signal + rng.normal(scale=0.5, size=n_train) > 0.2).astype(np.int32)
    elif objective == "multiclass":
        params["num_class"] = 3
        y_train = (np.digitize(signal, [-0.5, 0.7]) % 3).astype(np.int32)
    else:
        y_train = signal + rng.normal(scale=0.3, size=n_train)

    ds = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_cols)
    booster = lgb.train(params, ds, num_boost_round=35)
    fb = FastBooster(booster)

    X_test = rng.normal(size=(n_test, n_cols)).astype(np.float64)
    for c in cat_cols:
        # Include unseen high categories, negative values, non-integer floats, and NaNs
        X_test[:, c] = rng.integers(-3, max_cat + 25, size=n_test).astype(np.float64)
        X_test[rng.random(n_test) < 0.1, c] = np.nan
    # Inject tricky edge float values into categorical columns
    edge_vals = [0.0, -0.0, -0.5, -0.99, -1.0, 2.7, 31.0, 31.9, 32.0, np.inf, -np.inf, 1e16]
    for i, ev in enumerate(edge_vals):
        X_test[i, cat_cols[i % len(cat_cols)]] = ev

    for raw_score in (False, True):
        ref = booster.predict(X_test, raw_score=raw_score)
        for kernel in ("auto", "quickscorer", "compact"):
            pred = fb.predict(X_test, raw_score=raw_score, kernel=kernel, num_threads=2)
            assert pred.dtype == np.float64
            np.testing.assert_allclose(pred, ref, rtol=1e-12, atol=1e-12)


def test_pandas_categorical_strings_reordered_unseen_and_ordered() -> None:
    """Verify full parity with LightGBM on pandas.DataFrame with pd.Categorical columns."""
    rng = np.random.default_rng(2026)
    n_train = 600
    cities_train = ["moscow", "spb", "kazan", "novosibirsk", "ekb", "sochi"]
    tariffs_train = ["basic", "plus", "pro", "ultra"]
    levels_ord = ["low", "mid", "high"]

    df_train = pd.DataFrame(
        {
            "num_a": rng.normal(size=n_train),
            "city": pd.Categorical(rng.choice([*cities_train, None], size=n_train), categories=cities_train),
            "cat_code": rng.choice([0, 1, 5, 12, 31, 45], size=n_train),
            "tariff": pd.Categorical(rng.choice([*tariffs_train, None], size=n_train), categories=tariffs_train),
            "level_ord": pd.Categorical(
                rng.choice([*levels_ord, None], size=n_train),
                categories=levels_ord,
                ordered=True,
            ),
            "num_b": rng.uniform(-2.0, 2.0, size=n_train),
        }
    )
    y_train = (
        (df_train["city"].isin(["moscow", "kazan"])).astype(int)
        + (df_train["cat_code"].isin([5, 31])).astype(int)
        + (df_train["num_a"] > 0).astype(int)
        >= 2
    ).astype(int)

    ds = lgb.Dataset(df_train, label=y_train, categorical_feature=["city", "cat_code", "tariff"])
    booster = lgb.train(
        {"objective": "binary", "num_leaves": 31, "min_data_in_leaf": 3, "min_data_per_group": 2, "verbose": -1},
        ds,
        num_boost_round=40,
    )

    # Test DataFrame with REORDERED categories + UNSEEN categories ("vladivostok", "enterprise") + None!
    n_test = 257
    df_test = pd.DataFrame(
        {
            "num_a": rng.normal(size=n_test),
            "city": pd.Categorical(
                rng.choice(["sochi", "vladivostok", "moscow", "kazan", None], size=n_test),
                categories=["vladivostok", "sochi", "moscow", "kazan", "samara"],
            ),
            "cat_code": rng.choice([-1, 0, 5, 31, 45, 999], size=n_test),
            "tariff": pd.Categorical(
                rng.choice(["ultra", "enterprise", "basic", None], size=n_test),
                categories=["enterprise", "ultra", "basic"],
            ),
            "level_ord": pd.Categorical(
                rng.choice(["high", "low", "mid", None], size=n_test),
                categories=["high", "mid", "low"],
                ordered=True,
            ),
            "num_b": rng.uniform(-2.0, 2.0, size=n_test),
        }
    )

    ref = booster.predict(df_test)

    # 1. Loaded from in-memory Booster
    fb_mem = FastBooster(booster)
    np.testing.assert_allclose(fb_mem.predict(df_test, kernel="quickscorer"), ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fb_mem.predict(df_test, kernel="compact"), ref, rtol=1e-12, atol=1e-12)

    # 2. Loaded from saved model file (tests _load_pandas_categorical from file)
    with tempfile.TemporaryDirectory() as tmp:
        model_file = Path(tmp) / "cat_model.txt"
        booster.save_model(str(model_file))
        fb_file = FastBooster.from_file(model_file)
        np.testing.assert_allclose(fb_file.predict(df_test), ref, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not X86_CLI.exists(), reason="x86_64 CLI binary not built")
@pytest.mark.parametrize(
    ("num_leaves", "max_cat"),
    [
        (31, 20),   # QS32 single-word bitset (<= 32)
        (31, 150),  # QS32 multi-word bitset (> 32)
        (55, 25),   # QS64 single-word bitset (<= 32)
        (55, 160),  # QS64 multi-word bitset (> 32)
        (105, 140), # CompactTree multi-word bitset
    ],
)
def test_x86_64_avx2_categorical_intrinsics_parity(num_leaves: int, max_cat: int) -> None:
    rng = np.random.default_rng(808 + num_leaves + max_cat)
    n_rows, n_cols = 777, 10
    cat_cols = [1, 3, 6, 8]

    X_train = rng.normal(size=(n_rows, n_cols)).astype(np.float64)
    for c in cat_cols:
        X_train[:, c] = rng.integers(0, max_cat, size=n_rows).astype(np.float64)
    y_train = rng.integers(0, 2, size=n_rows)

    booster = lgb.train(
        {
            "objective": "binary",
            "num_leaves": num_leaves,
            "min_data_in_leaf": 2,
            "min_data_per_group": 1,
            "verbose": -1,
        },
        lgb.Dataset(X_train, y_train, categorical_feature=cat_cols),
        num_boost_round=40,
    )

    X_test = rng.normal(size=(n_rows, n_cols)).astype(np.float64)
    for c in cat_cols:
        X_test[:, c] = rng.integers(-2, max_cat + 20, size=n_rows).astype(np.float64)
        X_test[rng.random(n_rows) < 0.1, c] = np.nan
    X_test[0, 1] = -0.5
    X_test[1, 3] = np.inf
    X_test[2, 6] = -np.inf

    ref = np.ascontiguousarray(booster.predict(X_test), dtype=np.float64)
    env = os.environ.copy()
    env["ROSETTA_ADVERTISE_AVX"] = "1"

    with tempfile.TemporaryDirectory() as d:
        m_path = f"{d}/m.txt"
        x_path = f"{d}/x.bin"
        r_path = f"{d}/ref.bin"
        booster.save_model(m_path)
        X_test.tofile(x_path)
        ref.tofile(r_path)

        for kernel in ("quickscorer", "compact"):
            proc = subprocess.run(
                [
                    str(X86_CLI),
                    m_path,
                    x_path,
                    r_path,
                    str(n_rows),
                    str(n_cols),
                    "1",
                    "0",
                    "avx2",
                    kernel,
                    "2",
                    "1e-12",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"AVX2 categorical CLI failed: {proc.stderr}\n{proc.stdout}"


def test_mlflow_local_directory_and_worker_cache_integration() -> None:
    """Verify FastBooster.from_mlflow handles both LightGBM text and pickled sklearn MLflow layouts."""
    import zlib

    rng = np.random.default_rng(77)
    X = rng.normal(size=(200, 6))
    X[:, 2] = rng.integers(0, 10, size=200)
    y = rng.integers(0, 2, size=200)

    clf = lgb.LGBMClassifier(n_estimators=20, num_leaves=15, verbose=-1, random_state=77)
    clf.fit(X, y, categorical_feature=[2])
    ref = clf.predict_proba(X)[:, 1]

    with tempfile.TemporaryDirectory() as tmp:
        # Layout 1: MLflow lightgbm flavor (`MLmodel` + `model.lgb`)
        dir_lgb = Path(tmp) / "mlflow_lgb"
        dir_lgb.mkdir()
        (dir_lgb / "MLmodel").write_text("flavors:\n  lightgbm:\n    data: model.lgb\n", encoding="utf-8")
        clf.booster_.save_model(str(dir_lgb / "model.lgb"))

        fb1 = FastBooster.from_mlflow(dir_lgb)
        np.testing.assert_allclose(fb1.predict(X), ref, rtol=1e-12, atol=1e-12)

        # Layout 2: MLflow sklearn flavor (`MLmodel` + `model.pkl`)
        dir_skl = Path(tmp) / "mlflow_skl"
        dir_skl.mkdir()
        (dir_skl / "MLmodel").write_text("flavors:\n  sklearn:\n    pickled_model: model.pkl\n", encoding="utf-8")
        with (dir_skl / "model.pkl").open("wb") as f:
            pickle.dump(clf, f)

        model_str = extract_model_string_from_mlflow(dir_skl)
        compressed = zlib.compress(model_str.encode("utf-8"))
        worker_fb_a = _get_or_compile_worker_booster(99901, compressed)
        worker_fb_b = _get_or_compile_worker_booster(99901, compressed)
        assert worker_fb_a is worker_fb_b  # cached across Spark partitions!
        np.testing.assert_allclose(worker_fb_a.predict(X), ref, rtol=1e-12, atol=1e-12)
