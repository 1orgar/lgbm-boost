from __future__ import annotations

import copy
import gc
import multiprocessing as mp
from pathlib import Path
import pickle
import tempfile
import time

import cloudpickle
import dill
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from lgbm_boost import FastBooster, FastEnsemble, FastEnsembleScorer


def _train_mixed_cat_fold_models(seed: int = 123) -> tuple[list[lgb.Booster], pd.DataFrame, list[str]]:
    """Build a realistic 5-fold CV ensemble with different feature subsets & fold-specific categories."""
    rng = np.random.default_rng(seed)
    n_rows = 700
    all_cities = ["moscow", "spb", "kazan", "ekb", "sochi", "perm", "omsk"]
    all_segments = ["mass", "affluent", "vip", "private"]

    all_feats = ["num_0", "num_1", "num_2", "num_3", "city", "segment", "cat_int", "extra_unused"]
    df = pd.DataFrame(
        {
            "num_0": rng.normal(size=n_rows),
            "num_1": rng.uniform(-3.0, 3.0, size=n_rows).astype(np.float32),
            "num_2": rng.normal(loc=1.0, scale=2.0, size=n_rows),
            "num_3": rng.integers(-10, 50, size=n_rows).astype(np.int32),
            "city": rng.choice(all_cities, size=n_rows),
            "segment": rng.choice(all_segments, size=n_rows),
            "cat_int": rng.choice([0, 2, 5, 11, 35, 70], size=n_rows),
            "extra_unused": rng.normal(size=n_rows),
        }
    )
    df.loc[rng.random(n_rows) < 0.07, "num_0"] = np.nan

    y = (
        (df["num_0"].fillna(0.0) * 0.8 + df["num_2"] * 0.4 > 0.3).astype(int)
        ^ (df["city"].isin(["moscow", "kazan"])).astype(int)
    ).astype(np.int32)

    fold_feature_subsets = [
        ["num_0", "num_1", "city", "segment", "cat_int"],
        ["num_2", "city", "num_0", "cat_int"],
        ["segment", "city", "num_3", "num_1", "num_0"],
        ["cat_int", "num_0", "num_2", "num_3", "city", "segment"],
        ["num_1", "num_2", "city", "cat_int"],
    ]
    # Deliberately vary category vocabulary ordering / rare categories per fold!
    fold_city_vocabs = [
        ["moscow", "spb", "kazan", "ekb", "sochi"],
        ["kazan", "moscow", "spb", "perm", "omsk"],
        ["sochi", "ekb", "moscow", "spb", "kazan", "perm"],
        ["moscow", "kazan", "omsk", "spb"],
        ["spb", "moscow", "kazan", "ekb", "sochi", "omsk"],
    ]
    fold_seg_vocabs = [
        ["mass", "affluent", "vip"],
        ["vip", "mass", "private", "affluent"],
        ["affluent", "mass", "vip", "private"],
        ["private", "vip", "mass"],
        ["mass", "vip", "affluent"],
    ]

    boosters: list[lgb.Booster] = []
    for fold_idx in range(5):
        feats = fold_feature_subsets[fold_idx]
        idx = rng.choice(n_rows, size=480, replace=False)
        sub = df.iloc[idx][feats].copy()
        if "city" in sub.columns:
            vocab_city = fold_city_vocabs[fold_idx]
            sub["city"] = pd.Categorical(
                sub["city"].where(sub["city"].isin(vocab_city), np.nan),
                categories=vocab_city,
            )
        if "segment" in sub.columns:
            vocab_seg = fold_seg_vocabs[fold_idx]
            sub["segment"] = pd.Categorical(
                sub["segment"].where(sub["segment"].isin(vocab_seg), np.nan),
                categories=vocab_seg,
            )

        cat_feats = [c for c in ("city", "segment", "cat_int") if c in feats]
        ds = lgb.Dataset(sub, label=y[idx], categorical_feature=cat_feats)
        booster = lgb.train(
            {
                "objective": "binary",
                "num_leaves": 31 if fold_idx % 2 == 0 else 55,
                "min_data_in_leaf": 3,
                "min_data_per_group": 2,
                "verbose": -1,
                "seed": seed + fold_idx,
            },
            ds,
            num_boost_round=30 + fold_idx * 3,
        )
        boosters.append(booster)

    # Prepare evaluation DataFrame with shuffled columns, unseen categories, and None
    df_eval = df.iloc[:257].copy()
    df_eval.loc[0, "city"] = "vladivostok"  # unseen across all folds
    df_eval.loc[1, "segment"] = None
    df_eval["city"] = df_eval["city"].astype("category")
    df_eval["segment"] = df_eval["segment"].astype("category")
    # Shuffle column order relative to all folds
    shuffled_cols = ["extra_unused", "segment", "num_3", "city", "num_1", "cat_int", "num_2", "num_0"]
    df_eval = df_eval[shuffled_cols]
    return boosters, df_eval, shuffled_cols


def _worker_run_cloudpickled_udf(payload_and_args: tuple[bytes, tuple[pd.Series, ...]]) -> np.ndarray:
    udf_bytes, series_args = payload_and_args
    fn = cloudpickle.loads(udf_bytes)
    res = fn(*series_args)
    return np.asarray(res, dtype=np.float64)


@pytest.mark.parametrize("serializer_name", ["pickle", "cloudpickle", "dill", "deepcopy"])
def test_native_serialization_all_serializers_and_tempdir_safety(serializer_name: str) -> None:
    """Ensure FastEnsembleScorer, FastBooster, and FastEnsemble serialize cleanly without ctypes errors."""
    boosters, df_eval, _ = _train_mixed_cat_fold_models(seed=301)
    b0 = boosters[0]
    X_sub = df_eval[b0.feature_name()]
    ref0 = b0.predict(X_sub)

    # Also test FastBooster loaded from a temporary file that is DELETED before pickling!
    with tempfile.TemporaryDirectory() as tmp:
        tmp_model = Path(tmp) / "temp_booster.txt"
        b0.save_model(str(tmp_model))
        fb_from_deleted_file = FastBooster.from_file(tmp_model)

    fb_direct = FastBooster(b0)
    ens = FastEnsemble(boosters)
    ref_ens = np.mean([b.predict(df_eval[b.feature_name()]) for b in boosters], axis=0)

    def roundtrip(obj):
        if serializer_name == "pickle":
            return pickle.loads(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
        if serializer_name == "cloudpickle":
            return cloudpickle.loads(cloudpickle.dumps(obj))
        if serializer_name == "dill":
            return dill.loads(dill.dumps(obj))
        if serializer_name == "deepcopy":
            return copy.deepcopy(obj)
        raise AssertionError(serializer_name)

    scorer_rt = roundtrip(fb_direct._scorer)
    assert isinstance(scorer_rt, FastEnsembleScorer)

    fb_rt = roundtrip(fb_direct)
    fb_file_rt = roundtrip(fb_from_deleted_file)
    ens_rt = roundtrip(ens)

    np.testing.assert_allclose(fb_rt.predict(X_sub), ref0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(fb_file_rt.predict(X_sub), ref0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(ens_rt.predict(df_eval), ref_ens, rtol=1e-12, atol=1e-12)


def test_pyspark_cloudpickle_closure_across_spawned_worker_process() -> None:
    """Simulate exact PySpark driver -> cloudpickle -> spawned executor worker execution of predict_boost(*args)."""
    boosters, df_eval, list_feats = _train_mixed_cat_fold_models(seed=404)
    fillna_dict = {"num_0": -999.0}

    df_filled = df_eval.fillna(fillna_dict)
    ref_preds = np.mean([b.predict(df_filled[b.feature_name()]) for b in boosters], axis=0)

    # Pattern A: User's exact closure style, passing `[FastBooster(m) for m in list_models]` from driver!
    list_fast = [FastBooster(m) for m in boosters]

    def predict_boost_list_fast(*args: pd.Series) -> pd.Series:
        X = pd.concat(args, axis=1)
        X.columns = list_feats
        X = X.fillna(fillna_dict)
        predictions = np.zeros(X.shape[0], dtype=np.float64)
        for model in list_fast:
            preds = model.predict(X, align_features=True, num_threads=1)
            predictions += preds
        predictions /= len(list_fast)
        return pd.Series(predictions, index=X.index)

    # Pattern B: Zero-concat FastEnsemble on driver + dict(zip(list_feats, args)) on worker!
    fast_ensemble = FastEnsemble(boosters)

    def predict_boost_fast_ensemble(*args: pd.Series) -> pd.Series:
        cols = {
            name: (s.fillna(fillna_dict[name]) if name in fillna_dict else s)
            for name, s in zip(list_feats, args)
        }
        preds = fast_ensemble.predict(cols, num_threads=1)
        return pd.Series(preds, index=args[0].index)

    payload_a = cloudpickle.dumps(predict_boost_list_fast)
    payload_b = cloudpickle.dumps(predict_boost_fast_ensemble)
    series_args = tuple(df_eval[col] for col in list_feats)

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=1) as pool:
        out_a = pool.apply(_worker_run_cloudpickled_udf, ((payload_a, series_args),))
        out_b = pool.apply(_worker_run_cloudpickled_udf, ((payload_b, series_args),))

    np.testing.assert_allclose(out_a, ref_preds, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out_b, ref_preds, rtol=1e-12, atol=1e-12)


def test_worker_cache_handle_sharing_and_booster_weakref_cache() -> None:
    """Verify _PROCESS_SCORER_CACHE shares C++ handles safely and WeakKeyDictionary caches FastBooster(booster)."""
    rng = np.random.default_rng(88)
    X = rng.normal(size=(250, 8)).astype(np.float64)
    y = rng.integers(0, 2, size=250)

    booster = lgb.train(
        {"objective": "binary", "num_leaves": 31, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=40,
    )
    ref = booster.predict(X)

    # 1. Repeated FastBooster(booster) calls hit WeakKeyDictionary in ~microseconds and share _scorer
    fb1 = FastBooster(booster)
    t0 = time.perf_counter()
    for _ in range(100):
        fb_cached = FastBooster(booster)
    elapsed_100 = time.perf_counter() - t0
    assert fb_cached._scorer is fb1._scorer
    assert elapsed_100 < 0.05  # 100 cached wraps take < 1ms vs ~50ms uncached

    # 2. Unpickling multiple times in the same worker reuses the compiled C++ _SharedHandle
    blob = cloudpickle.dumps(fb1)
    u1 = cloudpickle.loads(blob)
    u2 = cloudpickle.loads(blob)
    assert u1._scorer._shared_handle is u2._scorer._shared_handle

    # Deleting u1 and forcing GC must NOT free the shared C++ handle while u2 & cache still hold it
    del u1
    gc.collect()
    np.testing.assert_allclose(u2.predict(X), ref, rtol=1e-12, atol=1e-12)

    # 3. Continuing training on the same Booster invalidates WeakKeyDictionary entry by num_trees()
    booster_more = lgb.train(
        {"objective": "binary", "num_leaves": 31, "verbose": -1},
        lgb.Dataset(X, y),
        num_boost_round=10,
        init_model=booster,
    )
    fb_more = FastBooster(booster_more)
    assert fb_more.total_trees == 50
    np.testing.assert_allclose(fb_more.predict(X), booster_more.predict(X), rtol=1e-12, atol=1e-12)


def test_align_features_dict_columns_and_multiclass_weighted_ensemble() -> None:
    """Verify align_features=True, dict[str, Series/ndarray], and weighted multiclass FastEnsemble."""
    rng = np.random.default_rng(515)
    n_rows = 320
    feat_names = [f"feat_{i}" for i in range(7)]
    df = pd.DataFrame(rng.normal(size=(n_rows, 7)), columns=feat_names)
    y = rng.integers(0, 3, size=n_rows)

    m1_feats = ["feat_5", "feat_1", "feat_3", "feat_0"]
    m2_feats = ["feat_2", "feat_6", "feat_1", "feat_4", "feat_0"]
    m3_feats = ["feat_0", "feat_3", "feat_4", "feat_6"]

    models = [
        lgb.train(
            {"objective": "multiclass", "num_class": 3, "num_leaves": 23, "verbose": -1, "seed": i},
            lgb.Dataset(df[f_sub], label=y),
            num_boost_round=25,
        )
        for i, f_sub in enumerate([m1_feats, m2_feats, m3_feats])
    ]

    # Single model with align_features=True and dict input
    fb1 = FastBooster(models[0])
    ref1 = models[0].predict(df[m1_feats])
    np.testing.assert_allclose(fb1.predict(df, align_features=True), ref1, rtol=1e-12, atol=1e-12)

    col_dict_np = {col: df[col].to_numpy() for col in df.columns}
    np.testing.assert_allclose(fb1.predict(col_dict_np), ref1, rtol=1e-12, atol=1e-12)

    # Weighted multiclass FastEnsemble
    weights = [0.5, 0.3, 0.2]
    ens = FastEnsemble(models, weights=weights)
    ref_weighted = (
        weights[0] * models[0].predict(df[m1_feats])
        + weights[1] * models[1].predict(df[m2_feats])
        + weights[2] * models[2].predict(df[m3_feats])
    )

    pred_df_f64 = ens.predict(df)
    pred_dict_f64 = ens.predict(col_dict_np)
    pred_df_f32 = ens.predict(df, dtype=np.float32)

    assert pred_df_f64.shape == (n_rows, 3)
    assert pred_df_f64.dtype == np.float64
    assert pred_df_f32.dtype == np.float32
    np.testing.assert_allclose(pred_df_f64, ref_weighted, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_dict_f64, ref_weighted, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(pred_df_f32, ref_weighted.astype(np.float32), rtol=1e-6, atol=1e-6)

    # Empty 0-row DataFrame check
    empty_pred = ens.predict(df.iloc[:0])
    assert empty_pred.shape == (0, 3)
    assert empty_pred.dtype == np.float64
