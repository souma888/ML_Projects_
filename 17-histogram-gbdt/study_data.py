import hashlib
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

UCI = "https://archive.ics.uci.edu/static/public"
ARCHIVES = {
    "bike": (
        "275/bike+sharing+dataset.zip",
        "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
        "hour.csv",
    ),
    "news": (
        "332/online+news+popularity.zip",
        "dba2ae526f62ccef6f2f8efb53b0268319f4d0d2719bb98d88958cfe31d58a22",
        "OnlineNewsPopularity/OnlineNewsPopularity.csv",
    ),
    "sgemm": (
        "440/sgemm+gpu+kernel+performance.zip",
        "8d3ee0d82708df11b54debc6a4fbade77c604a047f019fa7940413032eb7b096",
        "sgemm_product.csv",
    ),
}
SEEDS = (17, 29, 43)
BIKE_CUTOFFS = dict(zip(SEEDS, ("2012-04-01", "2012-07-01", "2012-10-01")))
NEWS_CUTOFFS = dict(zip(SEEDS, (365, 275, 185)))
MASK_COLUMNS = {
    "news": ("n_tokens_content", "num_hrefs", "global_subjectivity"),
    "sgemm": ("MWG", "NWG", "KWI"),
}
MASK_RATE = 0.20


def load_table(name, cache):
    endpoint, expected, member = ARCHIVES[name]
    path = cache / f"{name}.zip"
    if not path.exists():
        with urlopen(f"{UCI}/{endpoint}", timeout=60) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(archive)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    with ZipFile(path) as archive, archive.open(member) as file:
        return pd.read_csv(file, skipinitialspace=True)


def split_rows(name, frame, seed):
    if name == "bike":
        cutoff = pd.Timestamp(BIKE_CUTOFFS[seed])
        dates = pd.to_datetime(frame["dteday"])
        train = dates < cutoff
        test = (dates >= cutoff) & (dates < cutoff + pd.Timedelta(days=56))
        X = frame.drop(columns=["cnt", "casual", "registered", "dteday", "instant"])
        y = frame["cnt"]
        return X, y, np.flatnonzero(train), np.flatnonzero(test)

    if name == "news":
        cutoff = NEWS_CUTOFFS[seed]
        age = frame["timedelta"]
        train = age > cutoff
        test = (age <= cutoff) & (age > cutoff - 70)
        X = frame.drop(columns=["shares", "url", "timedelta"])
        y = np.log1p(frame["shares"])
        return X, y, np.flatnonzero(train), np.flatnonzero(test)

    runtime = [column for column in frame if column.startswith("Run")]
    X = frame.drop(columns=runtime)
    y = np.log1p(frame[runtime].median(axis=1))
    groups = pd.factorize(pd.MultiIndex.from_frame(X[["MWG", "NWG"]]))[0]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    train, test = next(split.split(X, y, groups=groups))
    if np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("SGEMM tile family crossed the train/test boundary")
    return X, y, train, test


def save_splits(folder, cache, datasets):
    for name in datasets:
        frame = load_table(name, cache)
        for seed in SEEDS:
            X, y, train, test = split_rows(name, frame, seed)
            if not train.size or not test.size or np.intersect1d(train, test).size:
                raise ValueError(f"Invalid split for {name} seed {seed}")
            features = X.to_numpy(dtype=np.float64)
            target = y.to_numpy(dtype=np.float64)
            X_train = np.ascontiguousarray(features[train])
            X_test = np.ascontiguousarray(features[test])
            path = folder / f"{name}_{seed}.npz"
            np.savez(
                path,
                X_train=X_train,
                X_test=X_test,
                y_train=target[train],
                y_test=target[test],
            )
            if name not in MASK_COLUMNS:
                continue
            columns = [X.columns.get_loc(column) for column in MASK_COLUMNS[name]]
            rng = np.random.default_rng(seed)
            for data in (X_train, X_test):
                for col in columns:
                    data[rng.random(data.shape[0]) < MASK_RATE, col] = np.nan
            np.savez(
                folder / f"{name}_{seed}_masked.npz",
                X_train=X_train,
                X_test=X_test,
                y_train=target[train],
                y_test=target[test],
            )
