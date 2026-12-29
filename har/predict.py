import numpy as np
import torch
from har.data import load_trial


def classify(path_or_file, model, ckpt):
    signal = load_trial(path_or_file)
    window = ckpt["args"]["window"]
    step = window // 2
    if len(signal) < window:
        raise ValueError(
            f"At least {window} samples are needed, there are only {len(signal)} samples."
        )
    X = np.stack(
        [signal[s : s + window].T for s in range(0, len(signal) - window + 1, step)]
    )
    X = (torch.from_numpy(X) - ckpt["mean"]) / ckpt["std"]
    with torch.no_grad():
        return torch.softmax(model(X), dim=1).numpy()
