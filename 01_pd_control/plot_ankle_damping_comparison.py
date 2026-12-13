from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

results_dir = Path(__file__).resolve().parent.parent / "results"
fig, (pitch_ax, com_ax) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

for kd in (2, 10):
    filename = f"stand_kp80_kd{kd}_f+20_ep1.csv"
    path = (results_dir / "data") / filename
    data = np.genfromtxt(path, delimiter=",", names=True)
    pitch_ax.plot(data["time_s"], data["pitch_deg"], label=f"Kd = {kd}")
    com_ax.plot(data["time_s"], data["com_shift_cm"], label=f"Kd = {kd}")

pitch_ax.set_ylabel("Torso pitch (deg)")
com_ax.set_ylabel("CoM shift (cm)")
com_ax.set_xlabel("Time (s)")

for ax in (pitch_ax, com_ax):
    ax.axvspan(2.0, 2.1, color="gray", alpha=0.2)
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.legend()

fig.tight_layout()
(results_dir / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(results_dir / "figures" / "ankle_kd_comparison.png", dpi=160)
plt.show()
