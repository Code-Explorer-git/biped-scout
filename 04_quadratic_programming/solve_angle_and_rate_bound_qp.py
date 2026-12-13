import numpy as np
from scipy.optimize import minimize

previous = 1.0
angle_limit = 2.0
max_change = 0.3

for u_ref in (2.23, 2.23, 2.23, 2.23, -3.0, -3.0):
    lower = max(-angle_limit, previous - max_change)
    upper = min(angle_limit, previous + max_change)
    result = minimize(
        fun = lambda u: 0.5 * (u[0] - u_ref) ** 2,
        x0 = [previous],
        jac = lambda u: np.array([u[0] - u_ref]),
        bounds = [(lower, upper)],
        method = "L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"优化失败: {result.message}")
    
    command = result.x[0].item()
    print(
        f"上一帧 {previous:+.2f}° | 原始目标 {u_ref:+.2f}° | "
        f"允许 [{lower:+.2f}°, {upper:+.2f}°] | 实际指令 {command:+.2f}°"
    )
    previous = command