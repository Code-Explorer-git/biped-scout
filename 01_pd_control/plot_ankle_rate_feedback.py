from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from summarize_push_recovery import measure_recovery

results_dir = Path(__file__).resolve().parent.parent / "results"
fig, (pitch_ax, com_ax) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
pitch_ax.axhspan(-1.0, 1.0, color="green", alpha=0.08)

for prefix, label in (
    ("stand", "Fixed ankle target"),
    ("ankle_feedback", "Pitch feedback"),
    ("ankle_rate_feedback", "Pitch + rate feedback"),
):
    force_suffix = "_f+20" if prefix in ("stand", "ankle_rate_feedback") else ""
    path = results_dir / "data" / f"{prefix}_kp80_kd10{force_suffix}_ep1.csv"
    data = np.genfromtxt(path, delimiter=",", names=True)
    line, = pitch_ax.plot(data["time_s"], data["pitch_deg"], label=label)
    com_ax.plot(data["time_s"], data["com_shift_cm"], label=label)

    recovery = measure_recovery(data)
    if recovery is not None:
        pitch_ax.axvline(
            2.10 + recovery, color=line.get_color(), linestyle="--", alpha=0.7
        )

pitch_ax.set_ylabel("Torso pitch (deg)")
com_ax.set_ylabel("CoM shift (cm)")
com_ax.set_xlabel("Time (s)")

for ax in (pitch_ax, com_ax):
    ax.axvspan(2.0, 2.1, color="gray", alpha=0.2)
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.legend()

fig.tight_layout()
(results_dir / "figures").mkdir(parents=True, exist_ok=True)
fig.savefig(results_dir / "figures" / "ankle_rate_recovery_comparison.png", dpi=160)
plt.show()
