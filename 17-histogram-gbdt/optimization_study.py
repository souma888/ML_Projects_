import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from benchmark import peak_rss_bytes

SETTINGS = {
    "n_estimators": 32,
    "learning_rate": 0.10,
    "max_depth": 5,
    "max_leaves": 20,
    "min_samples_leaf": 16,
    "l2": 1.0,
}
BINS = 64
DATASETS = ("bike", "news", "sgemm")
CORE = ("rebuild1", "subtract1", "subtract4", "lightgbm1")
EXTRAS = ("subtract2", "subtract8", "lightgbm4")
MASKED = ("native", "median", "lightgbm1")
ATOL = 1e-10
RTOL = 1e-10


def fit_case(data_path, seed, name, predictions=None):
    import numpy as np
    import psutil
    from lightgbm import LGBMRegressor
    from threadpoolctl import threadpool_limits

    from histgbdt import HistogramGBDT

    with np.load(data_path) as data:
        X_train, X_test, y_train, y_test = (
            data[key] for key in ("X_train", "X_test", "y_train", "y_test")
        )

    external = name.startswith("lightgbm")
    threads = 1 if name in {"native", "median"} else int(name[-1])
    masked = data_path.stem.endswith("_masked")
    if external:
        model = LGBMRegressor(
            n_estimators=SETTINGS["n_estimators"],
            learning_rate=SETTINGS["learning_rate"],
            max_depth=SETTINGS["max_depth"],
            num_leaves=SETTINGS["max_leaves"],
            min_child_samples=SETTINGS["min_samples_leaf"],
            reg_lambda=SETTINGS["l2"],
            max_bin=BINS,
            min_data_in_bin=1,
            subsample_for_bin=len(X_train),
            use_missing=masked,
            deterministic=True,
            force_col_wise=True,
            n_jobs=threads,
            random_state=seed,
            verbosity=-1,
        )
    else:
        model = HistogramGBDT(
            max_bins=BINS,
            histogram_subtraction=name != "rebuild1",
            n_threads=threads,
            profile=True,
            **SETTINGS,
        )

    # Headline time includes the imputer, when used, and excludes prediction.
    process = psutil.Process()
    with threadpool_limits(limits=1, user_api="blas"):
        before = peak_rss_bytes()
        pre_fit_rss = process.memory_info().rss
        start = perf_counter()
        if name == "median":
            columns = np.flatnonzero(np.isnan(X_train).any(axis=0))
            medians = np.nanmedian(X_train[:, columns], axis=0)
            for col, median in zip(columns, medians):
                X_train[np.isnan(X_train[:, col]), col] = median
        model.fit(X_train, y_train)
        fit_time = perf_counter() - start
        peak = peak_rss_bytes()

    affected = (
        np.isnan(X_test).any(axis=1) if masked else np.zeros(len(X_test), dtype=bool)
    )
    if name == "median":
        for col, median in zip(columns, medians):
            X_test[np.isnan(X_test[:, col]), col] = median
    predicted = (
        model.booster_.predict(X_test, num_threads=threads)
        if external
        else model.predict(X_test)
    )
    errors = predicted - y_test
    stats = {
        "model": name,
        "threads": threads,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "features": X_train.shape[1],
        "fit_ms": fit_time * 1000,
        "pre_fit_rss_mib": pre_fit_rss / 2**20,
        "pre_fit_peak_mib": before / 2**20,
        "peak_rss_mib": peak / 2**20,
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "mae": float(np.mean(np.abs(errors))),
        "mean_rmse": float(np.sqrt(np.mean((y_train.mean() - y_test) ** 2))),
        "masked_test_rows": int(affected.sum()),
        "masked_rmse": float(np.sqrt(np.mean(errors[affected] ** 2)))
        if affected.any()
        else None,
        "complete_rmse": float(np.sqrt(np.mean(errors[~affected] ** 2))),
    }
    if not external:
        structure = json.dumps(
            model.tree_structure(), separators=(",", ":"), allow_nan=False
        )
        stats["tree_sha256"] = hashlib.sha256(structure.encode()).hexdigest()
        stats.update(model.fit_profile)
    if predictions is not None:
        np.save(predictions, predicted)
    return stats


def check_parity(rows, predictions):
    import numpy as np

    indexed = {
        (row["dataset"], row["seed"], row["repeat"], row["model"]): row
        for row in rows
        if row["scenario"] == "clean"
    }
    comparisons = []
    for key, row in indexed.items():
        if not row["model"].startswith("subtract"):
            continue
        dataset, seed, repeat, model = key
        ref_key = (dataset, seed, repeat, "rebuild1")
        if ref_key not in indexed:
            ref_key = (dataset, seed, 1, "rebuild1")
        ref = indexed[ref_key]
        baseline = np.load(predictions[ref_key])
        candidate = np.load(predictions[key])
        comparisons.append(
            {
                "dataset": dataset,
                "seed": seed,
                "repeat": repeat,
                "model": model,
                "same_tree_structure": row["tree_sha256"] == ref["tree_sha256"],
                "max_abs_prediction_difference": float(
                    np.max(np.abs(baseline - candidate))
                ),
                "predictions_within_tolerance": bool(
                    np.allclose(baseline, candidate, atol=ATOL, rtol=RTOL)
                ),
            }
        )
    return comparisons


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_study(args):
    from study_data import MASK_COLUMNS, SEEDS, save_splits

    runs = []
    for dataset in args.datasets:
        for seed in SEEDS:
            runs.extend((dataset, seed, 1, "clean", model) for model in CORE)
            if dataset in MASK_COLUMNS:
                runs.extend((dataset, seed, 1, "masked", model) for model in MASKED)
        if dataset in MASK_COLUMNS:
            runs.extend((dataset, 29, 1, "clean", model) for model in EXTRAS)
            for repeat in range(2, args.timing_repeats + 1):
                runs.extend(
                    (dataset, 29, repeat, "clean", model)
                    for model in ("rebuild1", "subtract1")
                )

    random.Random(516).shuffle(runs)
    env = dict(
        os.environ, OMP_DYNAMIC="FALSE", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    rows = []
    predictions = {}
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        save_splits(folder, args.cache, args.datasets)
        for i, (dataset, seed, repeat, scenario, model) in enumerate(runs, start=1):
            suffix = "_masked" if scenario == "masked" else ""
            file = folder / f"{dataset}_{seed}{suffix}.npz"
            prediction_path = (
                folder / f"{dataset}_{seed}_{repeat}_{scenario}_{model}.npy"
            )
            result = subprocess.check_output(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "_worker",
                    str(file),
                    str(seed),
                    model,
                    str(prediction_path),
                ],
                env=env,
                text=True,
            )
            scores = json.loads(result)
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "repeat": repeat,
                    "scenario": scenario,
                    **scores,
                }
            )
            if scenario == "clean" and not model.startswith("lightgbm"):
                predictions[dataset, seed, repeat, model] = prediction_path
            print(
                f"{i:2}/{len(runs)} {dataset:5} {seed:2} {scenario:6} {model:9} "
                f"{scores['fit_ms']:8.1f} ms",
                flush=True,
            )

        parity = check_parity(rows, predictions)
    rows.sort(
        key=lambda row: (
            row["dataset"],
            row["scenario"],
            row["seed"],
            row["repeat"],
            row["model"],
        )
    )
    parity.sort(
        key=lambda row: (row["dataset"], row["seed"], row["repeat"], row["model"])
    )
    write_csv(args.output / "optimization_runs.csv", rows)
    write_csv(args.output / "optimization_parity.csv", parity)
    if not all(
        row["same_tree_structure"] and row["predictions_within_tolerance"]
        for row in parity
    ):
        raise SystemExit("Parity check failed. See optimization_parity.csv.")


def main():
    parser = argparse.ArgumentParser(
        description="Run the controlled histogram optimization study."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--cache", type=Path, default=Path("data/raw"))
    run.add_argument("--output", type=Path, default=Path("artifacts/optimization"))
    run.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    run.add_argument("--timing-repeats", type=int, default=3)
    worker = sub.add_parser("_worker")
    worker.add_argument("data", type=Path)
    worker.add_argument("seed", type=int)
    worker.add_argument("model", choices=sorted(set(CORE + EXTRAS + MASKED)))
    worker.add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.command == "_worker":
        stats = fit_case(args.data, args.seed, args.model, args.predictions)
        print(json.dumps(stats, allow_nan=False))
        return
    if args.timing_repeats < 1 or len(set(args.datasets)) != len(args.datasets):
        parser.error("use a positive repeat count and unique datasets")
    run_study(args)


if __name__ == "__main__":
    main()
