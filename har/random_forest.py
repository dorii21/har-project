import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score

from har.data import CLASSES, get_splits


def features(X):
    return np.concatenate(
        [
            X.mean(axis=2),
            X.std(axis=2),
            X.min(axis=2),
            X.max(axis=2),
            np.abs(np.diff(X, axis=2)).mean(axis=2),
        ],
        axis=1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--test", action="store_true", help="only at the end")
    args = parser.parse_args()

    (train, val, test), _, _ = get_splits(args.window, args.window // 2)
    X_eval, y_eval = test if args.test else val
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(features(train[0]), train[1])
    pred = model.predict(features(X_eval))
    print(classification_report(y_eval, pred, target_names=CLASSES, digits=3))
    print(f"macro F1: {f1_score(y_eval,pred,average='macro'):.4f}")


if __name__ == "__main__":
    main()
