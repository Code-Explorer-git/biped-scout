"""Single-frame inverse-dynamics WBC QP for the planar Biped-Scout model."""

from dataclasses import dataclass

import mujoco
import numpy as np
import osqp
from scipy import sparse

from inspect_actuation_and_dynamics import build_actuator_map


@dataclass
class WBCResult:
    status: str
    generalized_acceleration: np.ndarray
    joint_torques: np.ndarray
    contact_forces_xz: np.ndarray
    swing_foot_acceleration: np.ndarray
    support_acceleration: np.ndarray
    dynamics_residual: np.ndarray
    max_constraint_violation: float


def solve_wbc(model, data, swing_foot_geom, target_position,
              kp=25.0, kd=10.0, task_weight=1.0, friction_coefficient=0.5,
              *, support_foot=None, support_weight=None, posture=None):
    """Solve one inverse-dynamics QP at the current state.

    Refresh data with mj_forward before calling. Current floor contacts
    define the support points, optionally filtered to a scheduled foot.
    A support weight turns the support acceleration equality into a soft task.
    This model assumes no external applied forces.
    Decision order is [qacc, joint torques, contact fx/fz pairs].
    Contacts are represented as planar point forces in world X/Z.
    """
    floor_id = model.geom("floor").id
    contacts = [
        contact for contact in data.contact
        if support_foot is None or set(contact.geom) == {floor_id, support_foot}
    ]
    nv, nu, contact_count = model.nv, model.nu, len(contacts)
    support_geom_ids = set()
    support_jacobian_rows = []
    support_bias_values = []
    if contact_count == 0:
        raise ValueError("WBC support QP requires at least one ground contact")

    mass_matrix = np.zeros((nv, nv))
    mujoco.mj_fullM(model, data, mass_matrix)

    actuator_map = build_actuator_map(model)

    contact_map = np.zeros((nv, 2 * contact_count))
    jac_linear = np.zeros((3, nv))
    jac_dot = np.zeros((3, nv))
    for contact_id, contact in enumerate(contacts):
        geom1, geom2 = contact.geom
        if floor_id not in (geom1, geom2):
            raise ValueError("This teaching QP currently expects floor contacts")

        foot_geom = geom2 if geom1 == floor_id else geom1
        body_id = int(model.geom_bodyid[foot_geom])
        mujoco.mj_jac(model, data, jac_linear, None, contact.pos, body_id)

        rows_xz = jac_linear[[0, 2], :]
        force_columns = slice(2 * contact_id, 2 * contact_id + 2)
        contact_map[:, force_columns] = rows_xz.T

        if foot_geom not in support_geom_ids:
            support_geom_ids.add(foot_geom)
            mujoco.mj_jacDot(model, data, jac_dot, None, contact.pos, body_id)
            support_jacobian_rows.append(rows_xz)
            support_bias_values.append((jac_dot @ data.qvel)[[0, 2]])

    support_jacobian = np.vstack(support_jacobian_rows)
    support_bias = np.concatenate(support_bias_values)
    size = nv + nu + 2 * contact_count
    dynamics = np.hstack((mass_matrix, -actuator_map, -contact_map))
    dynamics_target = data.qfrc_passive - data.qfrc_bias

    support_matrix = np.zeros((support_jacobian.shape[0], size))
    support_matrix[:, :nv] = support_jacobian
    support_target = -support_bias

    friction_block = np.kron(
        np.eye(contact_count),
        np.array([[1.0, -friction_coefficient],
                  [-1.0, -friction_coefficient]]),
    )
    friction_rows = np.zeros((2 * contact_count, size))
    friction_rows[:, nv + nu:] = friction_block

    torque_limit = np.abs(model.actuator_gear[:, 0])
    variable_lower = np.r_[np.full(nv, -np.inf), -torque_limit,
                           np.tile([-np.inf, 0.0], contact_count)]
    variable_upper = np.r_[np.full(nv, np.inf), torque_limit,
                           np.full(2 * contact_count, np.inf)]
    equalities = dynamics
    equality_target = dynamics_target
    if support_weight is None:
        equalities = np.vstack((dynamics, support_matrix))
        equality_target = np.r_[dynamics_target, support_target]
    constraint_matrix = sparse.csc_matrix(np.vstack((
        equalities, np.eye(size), friction_rows,
    )))
    lower = np.r_[equality_target, variable_lower,
                  np.full(2 * contact_count, -np.inf)]
    upper = np.r_[equality_target, variable_upper,
                  np.zeros(2 * contact_count)]

    foot_jacobian = np.zeros((3, nv))
    foot_jacobian_dot = np.zeros((3, nv))
    mujoco.mj_jacGeom(model, data, foot_jacobian, None, swing_foot_geom)
    foot_body = int(model.geom_bodyid[swing_foot_geom])
    mujoco.mj_jacDot(model, data, foot_jacobian_dot, None,
                     data.geom_xpos[swing_foot_geom], foot_body)
    foot_bias = foot_jacobian_dot @ data.qvel
    foot_velocity = foot_jacobian @ data.qvel
    desired_acceleration = kp * (target_position - data.geom_xpos[swing_foot_geom]) - kd * foot_velocity
    task_rhs = desired_acceleration - foot_bias

    task_matrix = np.zeros((3, size))
    task_matrix[:, :nv] = foot_jacobian
    hessian = task_weight * (task_matrix.T @ task_matrix)
    hessian += 1e-8 * np.eye(size)
    linear_cost = -task_weight * task_matrix.T @ task_rhs

    pitch = data.joint("pitch")
    pitch_dof = model.joint("pitch").dofadr[0]
    pitch_acc = -80 * pitch.qpos[0] - 18.0 * pitch.qvel[0]
    pitch_weight = 0.1

    hessian[pitch_dof, pitch_dof] += pitch_weight
    linear_cost[pitch_dof] -= pitch_weight * pitch_acc

    if support_weight is not None:
        hessian += support_weight * support_matrix.T @ support_matrix
        linear_cost -= support_weight * support_matrix.T @ support_target

    if posture is not None:
        # All Biped-Scout joints are scalar. This PD task damps free motion
        # that the foot and pitch tasks leave unconstrained.
        posture_weight = 0.001
        posture_acc = 100.0 * (posture - data.qpos) - 20.0 * data.qvel
        hessian[:nv, :nv] += posture_weight * np.eye(nv)
        linear_cost[:nv] -= posture_weight * posture_acc

    absolute_tolerance = 1e-8 if support_weight is None else 1e-6
    relative_tolerance = 1e-8 if support_weight is None else 1e-7
    solver = osqp.OSQP()
    solver.setup(P=sparse.triu(sparse.csc_matrix(hessian), format="csc"),
                 q=linear_cost, A=constraint_matrix, l=lower, u=upper,
                 verbose=False, eps_abs=absolute_tolerance,
                 eps_rel=relative_tolerance, max_iter=12000)
    solution = solver.solve(raise_error=False)
    if solution.info.status != "solved":
        raise RuntimeError(f"WBC QP failed: {solution.info.status}")

    decision = solution.x
    qacc = decision[:nv]
    torques = decision[nv:nv + nu]
    forces = decision[nv + nu:].reshape(contact_count, 2)
    dynamics_residual = dynamics @ decision - dynamics_target
    support_acceleration = support_jacobian @ qacc + support_bias
    task_acceleration = foot_jacobian @ qacc + foot_bias
    values = constraint_matrix @ decision
    violation = max(float(np.max(lower - values)), float(np.max(values - upper)), 0.0)

    return WBCResult(solution.info.status, qacc, torques, forces,
                     task_acceleration, support_acceleration,
                     dynamics_residual, violation)
