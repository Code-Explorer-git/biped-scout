from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent.parent
path = root / "results" / "data" / "ankle_response_ep1.csv"
data = np.genfromtxt(path, delimiter=",", names = True)

t = data["time_s"]
x = np.column_stack((data["pitch_rad"], data["pitch_rate_rad_s"]))
u = data["ankle_target_rad"]

features = np.column_stack((x[:-1],u[:-1],np.ones(len(x)-1)))
labels = x[1:]

eps = 1e-9
train = (t[:-1] >= 2.0 - eps) & (t[1:] < 3.2 - eps)
test = (t[:-1] >= 3.2 - eps) & (t[1:] < 4.4 + eps)

weight = np.linalg.lstsq(features[train], labels[train], rcond=None)[0]
prediction = features[test] @ weight
hold = x[:-1][test]

for name, estimate in (("拟合模型", prediction),("沿用当前状态", hold)):
    mae = np.rad2deg(np.mean(np.abs(estimate - labels[test]), axis = 0))
    print(f"{name} | 倾角误差 {mae[0]:.5f}° | 角速度误差 {mae[1]:.5f}°/s")
