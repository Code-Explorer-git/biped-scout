import numpy as np

def predict_two_steps(A, B, z, u0, u1):
    b = B[:, 0]
    z1 = A @ z + b * u0
    z2 = A @ z1 + b * u1
    return z1, z2

def two_step_cost(A, B, z, u0, u1, Q, P, r):
    z1, z2 = predict_two_steps(A, B, z, u0, u1)
    first_state_cost = z1 @ Q @ z1
    second_state_cost = z2 @ P @ z2
    action_cost = r * (u0**2 + u1**2)
    return first_state_cost + second_state_cost + action_cost

A = np.array([[1.0, 1.0], [0.0, 1.0]])
B = np.array([[0.0], [1.0]])
z = np.array([1.0, 2.0])

z1, z2 = predict_two_steps(A, B, z, u0=0.5, u1=-0.25)
print("z1 =", z1)
print("z2 =", z2)
Q = np.diag([1.0, 2.0])
P = np.eye(2)
r = 1.0

cost = two_step_cost(A, B, z, u0=0.5, u1=-0.25, Q=Q, P=P, r=r)
print("J =", cost)