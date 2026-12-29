import matplotlib.pyplot as plt

from har.data import CLASSES, load_all

trials = load_all()
seconds = [0, 0] * len(CLASSES)
for signal, label, _ in trials:
    seconds[label] += len(signal) / 50
for name, s in zip(CLASSES, seconds):
    print(f"{name:8s} {s/60:6.1f} minutes")

fig, axes = plt.subplots(len(CLASSES), 2, figsize=(10, 10), sharex=True)
for label, name in enumerate(CLASSES):
    signal = next(s for s, l, subj in trials if l == label and subj == 1)
    part = signal[200:456]  # ~5 sec
    axes[label, 0].plot(part[:, :3])
    axes[label, 0].set_title(f"{name} - acceleration (g)")
    axes[label, 1].plot(part[:, 3:])
    axes[label, 1].set_title(f"{name} - gyroscope (rad/s)")
plt.tight_layout()
plt.savefig("signals.png", dpi=120)
