from pathlib import Path
from scipy.linalg import solve_discrete_are
import numpy as np

data_dir = Path(__file__).resolve().parent.parent / "results" / "data"


def load_states(filename):
    data = np.genfromtxt(data_dir / filename, delimiter=",", names=True)
    t = data["time_s"]
    com_x = data["com_x_m"]
    reference = np.argmin(np.abs(t - 2.0))
    com_shift = com_x - com_x[reference]
    com_speed = np.r_[0.0, np.diff(com_x) / np.diff(t)]

    x = np.column_stack((
        data["pitch_rad"],
        data["pitch_rate_rad_s"],
        com_shift,
        com_speed,
    ))
    return t, x, data["ankle_target_rad"]

#x:状态矩阵（n x 4） u:控制矩阵(n x 1) 再加上Bias 一共六列，x[1:][train]为labels为n x 4 
#所以 n x 4 = (n x 6) * weight  得到A,B,bias
#故weight为6 x 4矩阵，前四行为A，第五行为B，第六行为bias
t, x, u = load_states("ankle_response_ep1.csv")
train = (t[:-1] >= 2.0 - 1e-9) & (t[1:] < 4.4 - 1e-9)
features = np.column_stack((x[:-1], u[:-1], np.ones(len(x) - 1)))
weights = np.linalg.lstsq(features[train], x[1:][train], rcond=None)[0]

# weight为 6x4矩阵,前四行为A,第五行为B,第六行为bias
A = weights[:4].T
B = weights[4:5].T
bias = weights[5].T

#x_t+1 = A * x_t + B * u_t + bias 平衡状态为 x_t+1 = x_t = x_eq
#当u = 0时，x_t+1 = A * x_t + bias = x_t => (I - A) * x_t = bias => x_eq = (I - A)^-1 * bias
x_eq = np.linalg.solve(np.eye(4) - A, bias)
residual = np.max(np.abs(A @ x_eq + bias - x_eq))

print("A、B、bias 的形状", A.shape, B.shape, bias.shape)
print(f"平衡点倾角 {np.rad2deg(x_eq[0]):+.3f}°")
print(f"平衡点重心偏移 {100 * x_eq[2]:+.3f} cm")
print(f"平衡点残差 {residual:.2e}")

#Bryson 法则
state_scales = np.array([np.deg2rad(3.0), np.deg2rad(30.0), 0.03, 0.20])
Q = np.diag(1.0 / state_scales**2)

limit = np.deg2rad(2.0)
R = np.diag([[1.0/ limit**2]])

P = solve_discrete_are(A, B, Q, R)
K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
np.savez(
    data_dir / "ankle_lqr.npz",
    K=K,
    x_eq=x_eq,
    limit=limit,
    A=A,
    B=B,
    Q=Q,
    R=R,
)

print("LQR K =", K)
print("线性闭环最大特征值模 =", np.max(np.abs(np.linalg.eigvals(A - B @ K))))

for pitch_deg, rate_deg_s, com_m, speed_m_s in(
    (0.0, 0.0, 0.0, 0.0),
    (2.0, 0.0, 0.0, 0.0),
    (2.0, 10.0, 0.02, 0.10),
):
    state_error = np.array([
        np.deg2rad(pitch_deg),
        np.deg2rad(rate_deg_s),
        com_m,
        speed_m_s,
    ])
    raw = -(K @ state_error).item()
    command = np.clip(raw, -limit, limit)
    print(f"原始修正 {np.rad2deg(raw):+.2f}° | 限幅后 {np.rad2deg(command):+.2f}°")

t_val, x_val, u_val = load_states("ankle_response_validation_ep1.csv")
starts = np.flatnonzero((t_val >= 2.0 - 1e-9) & (t_val <= 4.2 + 1e-9))
initial = x_val[starts]

for horizon in (1,10,25):
    prediction = initial.copy()
    for offset in range(horizon):
        input = np.column_stack((prediction, u_val[starts + offset], np.ones(len(starts))))
        prediction = input @ weights

    truth = x_val[starts + horizon]
    for name, estimate in (("四状态模型", prediction), ("保持初始状态", initial)):
        mae = np.mean(np.abs(estimate - truth), axis=0)
        print(
            f"{horizon:2d} 步 | {name} | "
            f"倾角 {np.rad2deg(mae[0]):.4f}° | "
            f"角速度 {np.rad2deg(mae[1]):.3f}°/s | "
            f"重心 {100 * mae[2]:.4f} cm"
        )