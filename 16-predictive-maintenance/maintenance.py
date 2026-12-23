"""C-MAPSS ingestion, causal sensor features, and the first-alert policy."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

SOURCE = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
COLUMNS = (
    ["engine", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def load_fd001(path):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with (
            urlopen(SOURCE, timeout=90) as response,
            NamedTemporaryFile(dir=path.parent, delete=False) as temporary,
        ):
            copyfileobj(response, temporary)
        Path(temporary.name).replace(path)
    contents = path.read_bytes()
    with ZipFile(BytesIO(contents)) as archive:
        train = read_trajectory(archive, "train_FD001.txt")
        test = read_trajectory(archive, "test_FD001.txt")
        member = next(
            name for name in archive.namelist() if name.endswith("RUL_FD001.txt")
        )
        offsets = pd.read_csv(archive.open(member), header=None).iloc[:, 0]
    if len(train) != 20631 or len(test) != 13096:
        raise ValueError("The archive does not match the published FD001 row counts.")
    test_engines = sorted(test.engine.unique())
    if len(offsets) != len(test_engines) or offsets.lt(0).any():
        raise ValueError("The RUL file does not match the test engines.")
    train["rul"] = train.groupby("engine").cycle.transform("max") - train.cycle
    extension = pd.Series(offsets.to_numpy(), index=test_engines)
    test["rul"] = (
        test.groupby("engine").cycle.transform("max")
        + test.engine.map(extension)
        - test.cycle
    )
    return train, test, sha256(contents).hexdigest()


def read_trajectory(archive, filename):
    member = next(name for name in archive.namelist() if name.endswith(filename))
    data = pd.read_csv(archive.open(member), sep=r"\s+", header=None)
    if data.shape[1] != len(COLUMNS) or not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"Unexpected column schema in {filename}.")
    data.columns = COLUMNS
    data = data.sort_values(["engine", "cycle"], ignore_index=True)
    expected_cycle = data.groupby("engine").cumcount() + 1
    if not data.cycle.eq(expected_cycle).all():
        raise ValueError(f"Engine cycles are missing or repeated in {filename}.")
    return data


def sensor_features(rows, sensors, window):
    """Compute current readings, trailing means and trailing changes by engine."""
    grouped = rows.groupby("engine", sort=False)[sensors]
    means = grouped.transform(lambda values: values.rolling(window).mean())
    changes = rows[sensors] - grouped.shift(window - 1)
    features = pd.concat(
        [
            rows[["cycle", *sensors]],
            means.add_suffix("_mean"),
            changes.add_suffix("_change"),
        ],
        axis=1,
    )
    return features.loc[rows.cycle.ge(window)]


def effective_scores(scored, streak):
    """A threshold on the trailing minimum requires a consecutive score streak."""
    return scored.groupby("engine", sort=False).score.transform(
        lambda series: series.rolling(streak).min()
    )


def first_alerts(scored, threshold, horizon, minimum_lead, streak=1):
    eligible = scored.rul.between(minimum_lead, horizon)
    opportunities = eligible.groupby(scored.engine).any()
    effective = effective_scores(scored, streak)
    first = scored.loc[effective.ge(threshold)].drop_duplicates("engine")
    runs = first.set_index("engine")[["cycle", "rul"]].reindex(opportunities.index)
    runs["opportunity"] = opportunities
    runs["status"] = np.select(
        [
            runs.rul.gt(horizon),
            runs.rul.between(minimum_lead, horizon),
            runs.rul.lt(minimum_lead),
        ],
        ["premature", "useful", "late"],
        default="no alert",
    )
    return runs


def choose_threshold(scored, budget, horizon, minimum_lead, streak=1):
    """Maximize useful first alerts under an engine-level premature-alert cap."""
    effective = effective_scores(scored, streak)
    thresholds = np.r_[np.inf, np.unique(effective.dropna())[::-1]]
    useful = np.zeros(len(thresholds), dtype=int)
    premature = np.zeros(len(thresholds), dtype=int)
    engine_count = scored.engine.nunique()
    for _, rows in scored.groupby("engine", sort=False):
        scores = effective.loc[rows.index].to_numpy()
        hits = scores[None, :] >= thresholds[:, None]
        alerted = hits.any(axis=1)
        first_rul = rows.rul.to_numpy()[hits.argmax(axis=1)]
        useful += alerted & (first_rul >= minimum_lead) & (first_rul <= horizon)
        premature += alerted & (first_rul > horizon)

    allowed = np.flatnonzero(premature <= int(np.floor(budget * engine_count)))
    best = min(allowed, key=lambda i: (-useful[i], premature[i], i))
    return float(thresholds[best])


def summarize(runs):
    counts = runs.status.value_counts()
    useful_rows = runs.loc[runs.status.eq("useful"), "rul"]
    return {
        "engines": len(runs),
        "opportunity": int(runs.opportunity.sum()),
        "premature": int(counts.get("premature", 0)),
        "useful": int(counts.get("useful", 0)),
        "late": int(counts.get("late", 0)),
        "no alert": int(counts.get("no alert", 0)),
        "median useful lead": float(useful_rows.median()) if len(useful_rows) else None,
    }


def paired_useful_interval(reference, candidate, seed):
    """Resample engines while keeping the two policies paired."""
    delta = (
        candidate.status.eq("useful").astype(int) - reference.status.eq("useful")
    ).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.choice(delta, size=(2000, len(delta)), replace=True)
    return np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()
