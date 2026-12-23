import argparse
import tempfile
from pathlib import Path

import numpy as np

from optimization_study import fit_case, write_csv
from study_data import SEEDS, load_table, save_splits, split_rows


def run(args):
    source = load_table("sgemm", args.cache)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        save_splits(folder, args.cache, ["sgemm"])
        for seed in SEEDS:
            X, y, _, test = split_rows("sgemm", source, seed)
            groups = X.iloc[test][["MWG", "NWG"]].reset_index(drop=True)
            actual = y.iloc[test].to_numpy()
            for model in ("subtract1", "lightgbm1"):
                predictions = folder / "predictions.npy"
                fit_case(folder / f"sgemm_{seed}.npz", seed, model, predictions)
                predicted = np.load(predictions)
                if not np.isfinite(predicted).all():
                    raise ValueError("nonfinite SGEMM predictions")
                for (mwg, nwg), group in groups.groupby(["MWG", "NWG"], sort=True):
                    scores = predicted[group.index]
                    target = actual[group.index]
                    rows.append(
                        {
                            "seed": seed,
                            "model": model,
                            "MWG": mwg,
                            "NWG": nwg,
                            "test_rows": len(group),
                            "rmse": float(np.sqrt(np.mean((scores - target) ** 2))),
                            "mean_prediction": float(scores.mean()),
                            "prediction_std": float(scores.std()),
                            "mean_target": float(target.mean()),
                        }
                    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audit SGEMM error by held-out tile family."
    )
    parser.add_argument("--cache", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/optimization/sgemm_slices.csv")
    )
    run(parser.parse_args())
