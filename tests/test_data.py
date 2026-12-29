import numpy as np

from har.data import make_windows, split_subjects
from har.model import HarCNN


def test_split_is_disjoint():
    train, val, test = split_subjects(range(1, 25))
    assert not (train & val or train & test or val & test)
    assert len(train | val | test) == 24


def test_window_shapes():
    trials = [(np.zeros((300, 6), dtype=np.float32), 2, 1)]
    X, y = make_windows(trials, {1}, window=128, step=64)
    assert X.shape == (3, 6, 128)
    assert (y == 2).all()


def test_model_output_shape():
    import torch

    out = HarCNN()(torch.zeros(4, 6, 128))
    assert out.shape == (4, 5)
