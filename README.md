# Human Activity Recognition from IMU Data (PyTorch)

A 1D CNN that classifies five activities (walking, stairs, running, sitting, standing) from smartphone accelerometer and gyroscope signals, compared against a Random Forest baseline. Includes a Streamlit demo.

## Goal

The goal was to examine whether a neural network clearly outperforms a
Random Forest with simple hand-crafted features, or whether there are cases
where it adds little.

## Findings

Overall, the CNN was slightly better (macro F1 0.913 vs. 0.878), but the gain
depended on the activity:

- It helped most on walking (F1 0.70 → 0.84) and running (0.92 → 0.97).
- It added little on stairs (0.77 → 0.79).
- It added nothing on sitting (both 1.00) and was worse on standing
  (0.96 vs. 1.00).

So on this dataset, a neural network is not automatically better: for static
activities, simple features are already enough. These results come from one
dataset, one seed and 4 test subjects, and only the CNN used augmentation.

| Model | Macro F1 |
|------------------------------|----------|
| Random Forest (window 256) | 0.878 |
| 1D CNN (+ augmentation, 256) | 0.913 |

![Confusion matrix](docs/confusion_matrix.png)

## Approach

- **Input:** 6 channels (total acceleration and rotation rate) at 50 Hz. Gravity is kept, because it carries information about phone orientation.
- **Split:** by person (16 train, 4 validation, 4 test), so no one appears in more than one set.
- **Windows:** 50% overlap. The final model uses 256 samples (5.12 s).
- **Normalization:** mean and standard deviation from the training data only.
- **Model:** three convolutional blocks, global average pooling, dropout and a linear layer.
- **Augmentation:** random per-channel scaling and Gaussian noise.
- **Model selection:** on validation macro F1, comparing settings over several random seeds.

## Overfitting

Train macro F1 is close to 1.0, while validation F1 is lower and unstable between epochs. The gap remains visible with augmentation and a longer window, so the model generalizes less well to unseen people. With only 4 validation subjects, single epochs and single runs are noisy.

| Baseline setup | Final setup |
|---|---|
| ![Baseline learning curve](docs/learning_curve.png) | ![Final learning curve](docs/final_curve.png) |
The CNN's main gain over the baseline is on walking (F1 0.70 → 0.84).

## Limitations

Walking and stairs are the most often confused classes.

## How to run

Tested on Windows 11 with Python 3.13. CPU is enough. Run all commands from the project root (PowerShell).

```powershell
# environment
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# data
git clone --depth 1 https://github.com/mmalekzadeh/motion-sense.git data/motion-sense
Expand-Archive data/motion-sense/data/A_DeviceMotion_data.zip -DestinationPath data

# train the final model (saved to runs/final.pt)
python -m har.train --name final --window 256 --augment

# evaluate on the test set
python -m har.evaluate runs/final.pt
python -m har.random_forest --window 256 --test

# demo and unit tests
streamlit run app.py
python -m pytest -q
```

Exact scores can differ slightly between machines and runs.

## Project structure

```
har/      data.py  random_forest.py  model.py  train.py  evaluate.py  predict.py
scripts/  explore.py  sanity.py
tests/    test_data.py
app.py    Streamlit demo
docs/     figures used in this README
```

## Limitations

- Trained on data from 24 people with an iPhone in the front trouser pocket. Other positions or devices will likely perform worse.
- A prediction needs at least 5.12 s of data.
- A single fixed validation split gives noisy estimates.

## Possible improvements

- Subject-wise cross-validation
- Rotation augmentation to reduce sensitivity to phone orientation
## Demo

A Streamlit app for exploring the model's predictions on a single recording:

- pick a recording from a test subject, or upload a MotionSense-formatted CSV
- see the most frequent activity and, for test subjects, the true label
- view the acceleration signal, class probabilities over time and the
  activity distribution
- adjust smoothing, play the predictions window by window, and download
  the results as CSV

Run it with `streamlit run app.py` (requires a trained `runs/final.pt`).

<p>
  <img src="docs/demo1.png" width="32%" alt="Selecting a recording">
  <img src="docs/demo2.png" width="32%" alt="Probabilities over time">
  <img src="docs/demo3.png" width="32%" alt="Activity distribution">
</p>

## Data

[MotionSense](https://github.com/mmalekzadeh/motion-sense) by Malekzadeh et al., *Mobile Sensor Data Anonymization*, IoTDI 2019 (MIT license).
