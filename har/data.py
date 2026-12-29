from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data/A_DeviceMotion_data")
CLASSES = ["walking", "stairs", "running", "sitting", "standing"]
CODE_TO_CLASS = {"wlk": 0, "dws": 1, "ups": 1, "jog": 2, "sit": 3, "std": 4}
AXES = ["x", "y", "z"]


def load_trial(path):
    df = pd.read_csv(path)
    acc = (
        df[[f"userAcceleration.{a}" for a in AXES]].to_numpy()
        + df[[f"gravity.{a}" for a in AXES]].to_numpy()
    )
    gyro = df[[f"rotationRate.{a}" for a in AXES]].to_numpy()
    return np.concatenate([acc, gyro], axis=1).astype(np.float32)


def load_all(data_dir=DATA_DIR):
    trials = []
    for path in sorted(Path(data_dir).glob("*/sub_*.csv")):
        code = path.parent.name.split("_")[0]
        subject = int(path.stem.split("_")[1])
        trials.append((load_trial(path), CODE_TO_CLASS[code], subject))
    if not trials:
        raise FileNotFoundError(f"No data in {data_dir}")
    return trials


def split_subjects(subjects, seed=42, n_val=4, n_test=4):
    ids = np.array(sorted(set(subjects)))
    np.random.default_rng(seed).shuffle(ids)
    test = {int(i) for i in ids[:n_test]}
    val = {int(i) for i in ids[n_test : n_test + n_val]}
    train = {int(i) for i in ids[n_test + n_val :]}
    return train, val, test


def make_windows(trials, subjects, window=128, step=64):
    X, y = [], []
    for signal, label, subject in trials:
        if subject not in subjects:
            continue
        for start in range(0, len(signal) - window + 1, step):
            X.append(signal[start : start + window].T)
            y.append(label)
    return np.stack(X), np.array(y, dtype=np.int64)


def fit_normalizer(X_train):
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8
    return mean, std


def get_splits(window=128, step=64, seed=42):
    trials = load_all()
    groups = split_subjects([s for _, _, s in trials], seed=seed)
    splits = [make_windows(trials, g, window, step) for g in groups]
    mean, std = fit_normalizer(splits[0][0])
    splits = [((X - mean) / std, y) for X, y in splits]
    return splits, mean, std
