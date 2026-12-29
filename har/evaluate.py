import sys

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from har.data import CLASSES, get_splits
from har.model import HarCNN
from har.train import make_loader, predict


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    a = ckpt["args"]
    model = HarCNN(len(ckpt["classes"]), a["width"], a["dropout"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def main():
    model, ckpt = load_model(sys.argv[1])
    window = ckpt["args"]["window"]
    (_, _, test), _, _ = get_splits(window, window // 2)
    y_true, y_pred = predict(model, make_loader(test, 256, False), "cpu")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=CLASSES,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
    )
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)


if __name__ == "__main__":
    main()
