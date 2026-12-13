import numpy as np
from scipy.optimize import minimize

for u_ref in (2.23, 0.64, -3.0):
    result = minimize(
        fun = lambda u: 0.5 * (u[0] - u_ref) ** 2,
        x0 = [0.0],
        jac = lambda u: np.array([u[0] - u_ref]),
        bounds = [(-2.0, 2.0)],
        method = "L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"优化失败: {result.message}")
    print(f"原始目标 {u_ref:+.2f}° | QP 解 {result.x[0]:+.2f}°")