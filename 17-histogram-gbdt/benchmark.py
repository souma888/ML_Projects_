import argparse
import csv
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

DATASETS = ("diabetes", "friedman_16k", "friedman_64k")
BIN_COUNTS = (16, 64, 255)
MODELS = ("cpp", "lightgbm")
SEED = 17
SETTINGS = {
    "n_estimators": 60,
    "learning_rate": 0.08,
    "max_depth": 5,
    "max_leaves": 24,
    "min_samples_leaf": 10,
    "l2": 1.0,
}


def peak_rss_bytes():
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def save_datasets(folder):
    import numpy as np
    from sklearn.datasets import load_diabetes, make_friedman1
    from sklearn.model_selection import train_test_split

    X, y = load_diabetes(return_X_y=True, scaled=False)
    split = train_test_split(X, y, test_size=0.2, random_state=SEED)
    np.savez(
        folder / "diabetes.npz",
        X_train=split[0],
        X_test=split[1],
        y_train=split[2],
        y_test=split[3],
    )

    X, y = make_friedman1(n_samples=80_000, n_features=24, noise=1, random_state=SEED)
    for name, train_rows in (("friedman_16k", 16_000), ("friedman_64k", 64_000)):
        np.savez(
            folder / f"{name}.npz",
            X_train=X[:train_rows],
            X_test=X[64_000:],
            y_train=y[:train_rows],
            y_test=y[64_000:],
        )


def measure(args):
    import numpy as np
    import psutil
    from lightgbm import LGBMRegressor
    from threadpoolctl import threadpool_limits

    from histgbdt import HistogramGBDT

    with np.load(args.data) as data:
        X_train, X_test, y_train, y_test = (
            np.ascontiguousarray(data[key])
            for key in ("X_train", "X_test", "y_train", "y_test")
        )

    if args.model == "cpp":
        model = HistogramGBDT(max_bins=args.bins, **SETTINGS)
    else:
        model = LGBMRegressor(
            n_estimators=SETTINGS["n_estimators"],
            learning_rate=SETTINGS["learning_rate"],
            max_depth=SETTINGS["max_depth"],
            num_leaves=SETTINGS["max_leaves"],
            min_child_samples=SETTINGS["min_samples_leaf"],
            reg_lambda=SETTINGS["l2"],
            max_bin=args.bins,
            min_data_in_bin=1,
            subsample_for_bin=len(X_train),
            use_missing=False,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            random_state=SEED,
            verbosity=-1,
        )

    process = psutil.Process()
    with threadpool_limits(limits=1):
        pre_fit_rss = process.memory_info().rss
        peak_before_fit = peak_rss_bytes()
        start = perf_counter()
        model.fit(X_train, y_train)
        seconds = perf_counter() - start
        peak_fit = peak_rss_bytes()

    predicted = (
        model.predict(X_test)
        if args.model == "cpp"
        else model.booster_.predict(X_test, num_threads=1)
    )
    error = predicted - y_test
    print(
        json.dumps(
            {
                "dataset": args.data.stem,
                "model": args.model,
                "bins": args.bins,
                "train_rows": len(y_train),
                "test_rows": len(y_test),
                "features": X_train.shape[1],
                "fit_seconds": seconds,
                "peak_rss_mib": peak_fit / 2**20,
                "pre_fit_rss_mib": pre_fit_rss / 2**20,
                "pre_fit_peak_mib": peak_before_fit / 2**20,
                "rmse": float(np.sqrt(np.mean(error**2))),
                "mae": float(np.mean(np.abs(error))),
                "mean_baseline_rmse": float(
                    np.sqrt(np.mean((y_train.mean() - y_test) ** 2))
                ),
            }
        )
    )


def run_benchmarks(output, repeats):
    # Fresh interpreters reset the process high-water mark for every fit.
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    runs = [
        (repeat, dataset, model, bins)
        for repeat in range(1, repeats + 1)
        for dataset in DATASETS
        for model in MODELS
        for bins in BIN_COUNTS
    ]
    random.Random(SEED).shuffle(runs)

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        save_datasets(folder)
        rows = []
        for i, (repeat, dataset, model, bins) in enumerate(runs, start=1):
            sample = subprocess.check_output(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "_measure",
                    str(folder / f"{dataset}.npz"),
                    model,
                    str(bins),
                ],
                env=env,
                text=True,
            )
            rows.append({"repeat": repeat, **json.loads(sample)})
            print(f"{i:2}/{len(runs)}  {dataset:13} {model:8} bins={bins}", flush=True)

    rows.sort(
        key=lambda row: (row["dataset"], row["model"], row["bins"], row["repeat"])
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output} ({platform.platform()}, Python {platform.python_version()})")


def main():
    parser = argparse.ArgumentParser(
        description="Compare the C++ trainer with LightGBM."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--output", type=Path, default=Path("artifacts/benchmark.csv"))
    run.add_argument("--repeats", type=int, default=3)

    worker = commands.add_parser("_measure")
    worker.add_argument("data", type=Path)
    worker.add_argument("model", choices=MODELS)
    worker.add_argument("bins", type=int, choices=BIN_COUNTS)
    args = parser.parse_args()
    if args.command == "_measure":
        measure(args)
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    run_benchmarks(args.output, args.repeats)


if __name__ == "__main__":
    main()
