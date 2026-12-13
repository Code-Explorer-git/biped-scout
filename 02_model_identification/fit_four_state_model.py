from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
path = root / "results" / "data" / "ankle_response_ep1.csv"
data = np.genfromtxt(path, delimiter=",", names = True)

t = data["time_s"]
com_x = data["com_x_m"]
reference_index = np.argmin(np.abs(t - 2.0))
com_shift = com_x - com_x[reference_index]
com_speed = np.r_[0.0, np.diff(com_x) / np.diff(t)]

x = np.column_stack((
    data["pitch_rad"],
    data["pitch_rate_rad_s"],
    com_shift,
    com_speed,
))

u = data["ankle_target_rad"]

features = np.column_stack((x[:-1],u[:-1],np.ones(len(x)-1)))
labels = x[1:]

eps = 1e-9
train = (t[:-1] >= 2.0 - eps) & (t[1:] < 3.2 - eps)
test = (t[:-1] >= 3.2 - eps) & (t[1:] < 4.4 + eps)

weight = np.linalg.lstsq(features[train], labels[train], rcond=None)[0]
prediction = features[test] @ weight
hold = x[:-1][test]

for name, estimate in (("四状态模型", prediction), ("沿用当前状态", hold)):
    mae = np.mean(np.abs(estimate - labels[test]), axis=0)
    pitch_mae, rate_mae = np.rad2deg(mae[:2])
    print(f"{name} | 倾角误差 {pitch_mae:.5f}° | 角速度误差 {rate_mae:.5f}°/s")