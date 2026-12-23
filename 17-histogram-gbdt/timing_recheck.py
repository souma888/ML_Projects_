import argparse
import gc
import random
import tempfile
from pathlib import Path

from optimization_study import CORE, DATASETS, EXTRAS, fit_case, write_csv

# Peak measurements belong to the fresh-process run, not this warmed interpreter.
EXCLUDE = {"peak_rss_mib", "pre_fit_rss_mib", "pre_fit_peak_mib", "tree_sha256"}


def run(args):
    from study_data import SEEDS, save_splits

    blocks = [
        (dataset, seed, repeat)
        for dataset in args.datasets
        for seed in SEEDS
        for repeat in range(1, args.repeats + 1)
    ]
    rng = random.Random(1729)
    rng.shuffle(blocks)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        save_splits(folder, args.cache, args.datasets)
        for i, (dataset, seed, repeat) in enumerate(blocks, start=1):
            models = list(CORE)
            if seed == 29 and dataset in {"news", "sgemm"}:
                models.extend(EXTRAS)
            rng.shuffle(models)
            for model in models:
                gc.collect()
                stats = fit_case(folder / f"{dataset}_{seed}.npz", seed, model)
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "repeat": repeat,
                        **{
                            key: value
                            for key, value in stats.items()
                            if key not in EXCLUDE
                        },
                    }
                )
            print(
                f"{i:2}/{len(blocks)} {dataset:5} {seed:2} repeat={repeat}", flush=True
            )
    rows.sort(
        key=lambda row: (row["dataset"], row["seed"], row["repeat"], row["model"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


def main():
    parser = argparse.ArgumentParser(
        description="Recheck fit time in randomized, paired blocks."
    )
    parser.add_argument("--cache", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/optimization/timing_runs.csv")
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or len(set(args.datasets)) != len(args.datasets):
        parser.error("use a positive repeat count and unique datasets")
    run(args)


if __name__ == "__main__":
    main()
