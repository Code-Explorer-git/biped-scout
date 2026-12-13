"""Solve and check one WBC QP with left support and right swing."""

from pathlib import Path

import mujoco
import numpy as np

from solve_whole_body_qp import solve_wbc


def make_single_support_frame():
    """Prepare a left-support test pose and a fixed right-foot target."""
    model_path = Path(__file__).resolve().parents[1] / "models" / "biped_scout.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    data.joint("rootz").qpos[0] -= 0.020
    data.joint("right_hip").qpos[0] = 0.15
    data.joint("right_knee").qpos[0] = 0.60
    mujoco.mj_forward(model, data)

    support_pair = {model.geom("floor").id, model.geom("left_sole_contact").id}
    assert data.ncon == 4
    assert all(set(contact.geom) == support_pair for contact in data.contact)

    foot_id = model.geom("right_sole_contact").id
    target_position = data.geom_xpos[foot_id].copy()
    target_position[2] += 0.04
    return model, data, foot_id, target_position


def main():
    model, data, foot_id, target_position = make_single_support_frame()
    result = solve_wbc(model, data, foot_id, target_position)

    print("Left-foot contacts:", data.ncon)
    print("WBC QP:", result.status)
    print("Right-foot acceleration (m/s^2):", result.swing_foot_acceleration)
    print(f"Total vertical force: {result.contact_forces_xz[:, 1].sum():.3f} N")
    print(f"Max dynamics residual: {np.max(np.abs(result.dynamics_residual)):.3e}")
    print(f"Max support acceleration: {np.max(np.abs(result.support_acceleration)):.3e}")
    print(f"Max constraint violation: {result.max_constraint_violation:.3e}")

    np.testing.assert_allclose(
        result.swing_foot_acceleration, [0.0, 0.0, 1.0], atol=1e-5, rtol=0
    )
    np.testing.assert_allclose(result.dynamics_residual, 0.0, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.support_acceleration, 0.0, atol=1e-6, rtol=0)
    assert result.max_constraint_violation <= 1e-6


if __name__ == "__main__":
    main()
