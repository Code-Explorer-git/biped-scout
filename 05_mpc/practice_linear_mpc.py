from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, minimize

import osqp
from scipy import sparse

path = Path(__file__).resolve().parents[1] / "results" / "data" / "ankle_lqr.npz"
with np.load(path) as params:
    A = params["A"]
    B = params["B"][:,0]
    Q = params["Q"]
    R = params["R"].item()

z = np.array([np.deg2rad(2.0), np.deg2rad(10.0), 0.02, 0.10])
previous_deg = 1.0
max_change_deg = 0.15

def predict_states(initial_state, commands_deg):
    state = initial_state.copy()
    predictions = []

    for command_rad in np.deg2rad(commands_deg):
        state = A @ state + B * command_rad
        predictions.append(state)

    return np.array(predictions)

def build_prediction_matrices(horizon):
    state_size = A.shape[0]
    F = np.zeros((horizon * state_size, state_size))
    G = np.zeros((horizon* state_size, horizon))
    for i in range(horizon):
        rows = slice(i * state_size, (i+1) * state_size)
        F[rows] = np.linalg.matrix_power(A, i+1)
        for j in range(i+1):
            G[rows, j] = np.linalg.matrix_power(A, i- j) @ B
    return F, G

def build_cost_matrices(horizon):
    F, G = build_prediction_matrices(horizon)
    Q_bar = np.kron(np.eye(horizon), Q)
    R_bar = R *np.eye(horizon)

    H = 2 * (G.T @ Q_bar @ G + R_bar)
    return H, F, G, Q_bar

def quadratic_cost(commands_deg, state, H, F, G, Q_bar):
    commands_rad = np.deg2rad(commands_deg)
    free_prediction = F @ state
    q = 2 * G.T @ Q_bar @ free_prediction
    c = free_prediction @ Q_bar @ free_prediction

    return 0.5 * commands_rad @ H @ commands_rad + q @ commands_rad + c

def cost(commands_deg, state):
    predictions = predict_states(state, commands_deg)
    state_cost = np.sum((predictions @ Q) * predictions)
    commands_rad = np.deg2rad(commands_deg)
    action_cost = R * np.sum(commands_rad ** 2)
    return state_cost + action_cost

def build_rate_constraint(horizon, last_command_deg, max_change_deg):
    difference = np.eye(horizon) - np.eye(horizon, k=-1)
    lower = np.full(horizon, -max_change_deg)
    upper = np.full(horizon, max_change_deg)

    lower[0] +=  last_command_deg
    upper[0] += last_command_deg

    return LinearConstraint(difference, lower, upper)

def solve_plan(state, last_command_deg, horizon):
    rate = build_rate_constraint(horizon, last_command_deg, max_change_deg)

    result = minimize(
        cost,
        x0=np.full(horizon, last_command_deg),
        args = (state,),
        method = "SLSQP",
        bounds = [(-2.0, 2.0)] * horizon,
        constraints = [rate],
        options = {"ftol": 1e-12}
    )

    if not result.success:
        raise RuntimeError(result.message)
    return result

state = z.copy()
last_command_deg = previous_deg
fail_step = 4

commands_reg = [0.85, 0.70, 0.55]
predictions = predict_states(z, commands_reg)

z1 = A @ z + B * np.deg2rad(commands_reg[0])
z2 = A @ z1 + B * np.deg2rad(commands_reg[1])
np.testing.assert_allclose(predictions[:2], np.array([z1, z2]))

print("三步预测形状", predictions.shape)
print("前两拍与原公式一致")
horizon_check = len(commands_reg)
F, G = build_prediction_matrices(horizon_check)
stacked = F @ z + G @ np.deg2rad(commands_reg)
np.testing.assert_allclose(stacked.reshape(horizon_check, 4), predictions)
print("Matrix prediction matches:", F.shape, G.shape)
H, F_cost, G_cost, Q_bar = build_cost_matrices(horizon_check)
old_cost = cost(commands_reg, z)
new_cost = quadratic_cost(
    commands_reg, z, H, F_cost, G_cost, Q_bar
)
print(f"原代价 {old_cost:.9f} | 矩阵代价 {new_cost:.9f}")
np.testing.assert_allclose(new_cost, old_cost, rtol=1e-10, atol=1e-12)
print(f"已知两步计划代价 {cost([0.85, 0.70], z):.4f}")

rate = build_rate_constraint(3, last_command_deg, max_change_deg)
values = rate.A @ np.array([0.85, 0.70, 0.55])

print("约束左侧", values)
print("下界", rate.lb)
print("上界", rate.ub)

assert np.all(values >= rate.lb - 1e-9)
assert np.all(values <= rate.ub + 1e-9)

print("通用求解器的两步计划", solve_plan(z, previous_deg, 2).x)
print("通用求解器的三步计划", solve_plan(z, previous_deg, 3).x)

n_qp = 3
H_qp, F_qp, G_qp, Q_bar_qp = build_cost_matrices(n_qp)
q_qp = 2 * G_qp.T @ Q_bar_qp @ (F_qp @ z)

limit_rad = np.deg2rad(2.0)
rate = build_rate_constraint(
    n_qp, np.deg2rad(previous_deg), np.deg2rad(max_change_deg)
)
M = sparse.csc_matrix(np.vstack((np.eye(n_qp), rate.A)))
lower = np.r_[np.full(n_qp, -limit_rad), rate.lb]
upper = np.r_[np.full(n_qp, limit_rad), rate.ub]

solver = osqp.OSQP()
solver.setup(
    P=sparse.triu(sparse.csc_matrix(H_qp), format="csc"),
    q=q_qp,
    A=M,
    l=lower,
    u=upper,
    verbose=False,
    eps_abs=1e-9,
    eps_rel=1e-9,
)
solution = solver.solve()
if solution.info.status != "solved":
    raise RuntimeError(solution.info.status)

plan_osqp_deg = np.rad2deg(solution.x)
plan_slsqp_deg = solve_plan(z, previous_deg, n_qp).x
cost_osqp = cost(plan_osqp_deg, z)
cost_slsqp = cost(plan_slsqp_deg, z)

constraint_values = M @ solution.x
assert np.all(constraint_values >= lower - 1e-8)
assert np.all(constraint_values <= upper + 1e-8)
np.testing.assert_allclose(plan_osqp_deg, plan_slsqp_deg, atol=1e-6, rtol=0)
np.testing.assert_allclose(cost_osqp, cost_slsqp, atol=1e-8, rtol=0)

print("OSQP plan (deg): ", plan_osqp_deg)
print("SLSQP plan (deg):", plan_slsqp_deg)
print(f"Full cost: {cost_osqp:.9f} vs {cost_slsqp:.9f}")

for horizon in (2, 10, 20, 40):
    plan = solve_plan(z, last_command_deg = 0.0, horizon = horizon)
    print(f"预测 {horizon:2d} 步 | 首拍 {plan.x[0]:+.4f}°")

for step in range(1, 13):
    try:
        if step == fail_step:
            raise RuntimeError("模拟失败")
        result = solve_plan(state, last_command_deg, horizon=3)
        u0_deg = result.x[0]
        plan_text = " → ".join(f"{command:+.2f}°" for command in result.x)
        print(f"第 {step} 轮计划 {plan_text}")
    except RuntimeError as error:
        print(f"第 {step} 轮求解失败，保持上一拍指令：{error}")
        u0_deg = last_command_deg 

    change_deg = u0_deg - last_command_deg

    if abs(change_deg) > max_change_deg + 1e-8:
        raise RuntimeError(f"第 {step} 轮实际指令超限：{change_deg:+.9f}°")

    print(f"实际发送 {u0_deg:+.2f}° | 相对上一拍变化 {change_deg:+.2f}°")

    state = A @ state + B * np.deg2rad(u0_deg)
    last_command_deg = u0_deg
