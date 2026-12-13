"""Check foot kinematics and the task-space PD objective."""

from pathlib import Path

import mujoco
import numpy as np


def main():
    model_path = Path(__file__).resolve().parents[1] / "models" / "biped_scout.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    #按名字找到右脚底的盒子，再取它的数字编号 foot_id。后面用这个编号从几何物体数组里取数据。
    foot_id = model.geom("right_sole_contact").id
    #建一个 3×9 的零矩阵。三行对应世界 X、Y、Z 的速度，九列对应九个自由度的速度。
    jac_pos = np.zeros((3,model.nv))
    #算脚底盒子中心的雅可比，直接把结果写进 jac_pos。这个 API 还能同时输出描述旋转的雅可比。这里传 None，只取描述平移的那份。
    mujoco.mj_jacGeom(model, data, jac_pos, None, foot_id)
    #单独造一个 9 格的试验速度，先全部填零。
    velocity = np.zeros(model.nv)
    #按名字找关节。.dofadr[0] 是它的速度在全身速度表中的下标，这里是 0。往该格写 1.0，表示躯干沿 X 以 1 m/s 向前。
    velocity[model.joint("rootx").dofadr[0]] = 1.0
    velocity[model.joint("right_hip").dofadr[0]] = 0.2

    predicted = jac_pos @ velocity
    #取右脚底盒子中心的世界坐标。.copy() 把这三个数存成独立快照。后面 mj_forward 会更新
    position_before = data.geom_xpos[foot_id].copy()
    dt = 1e-6
    #按试验速度把位置挪一丁点，直接修改 data.qpos。这个模型的关节是滑动或转动关节，可以把这行理解为，每个位置或角度加上「对应速度 × 极短时间」。
    mujoco.mj_integratePos(model, data.qpos, velocity, dt)
    mujoco.mj_forward(model, data)
    #用极短时间的位移估算速度，叫有限差分。日常理解就是“走了多远，除以花了多久”。三条坐标轴分别算一次。
    finite_difference = (data.geom_xpos[foot_id] - position_before) / dt

    print("J shape:", jac_pos.shape)
    print("J @ v:  ", predicted)
    print("FD:     ", finite_difference)
    np.testing.assert_allclose(predicted, finite_difference, atol=1e-6, rtol=0)

    # Task-space PD.
    #恢复到初始状态
    mujoco.mj_resetData(model, data)
    #找到 rootz 的下标，把躯干竖直速度设成 0.05 m/s，即每秒向上 5 厘米。腿各关节的速度还是零。
    data.qvel[model.joint("rootz").dofadr[0]] = 0.05
    #用新状态刷新 MuJoCo 的计算结果。
    mujoco.mj_forward(model, data)
    #取右脚底盒子中心的位置，复制到 foot_pos，也就是“脚现在在哪”。
    foot_pos = data.geom_xpos[foot_id].copy()
    #重新算当前姿态的雅可比
    mujoco.mj_jacGeom(model, data, jac_pos, None, foot_id)
    #把全身速度换成脚底中心速度。
    foot_vel = jac_pos @ data.qvel
    #在当前位置上加 [0, 0, 0.04]。目标的 X、Y 和当前相同，Z 高 0.04 m，也就是 4 厘米。
    target_pos = foot_pos + np.array([0.0, 0.0, 0.04])
    kp, kd = 25.0, 10.0
    #PD 形式的任务指令。
    desired_acc = kp * (target_pos - foot_pos) - kd * foot_vel

    print("Foot velocity (m/s):", foot_vel)
    print("Desired acceleration (m/s^2):", desired_acc)
    np.testing.assert_allclose(desired_acc, [0.0, 0.0, 0.5], atol=1e-9)

    # Jdot @ v and the task-only acceleration solve.
    mujoco.mj_resetData(model, data)
    data.joint("rootz").qpos[0] -= 0.020
    data.qvel[model.joint("right_hip").dofadr[0]] = 0.5
    mujoco.mj_forward(model, data)

    v = data.qvel.copy()
    foot_body = int(model.geom_bodyid[foot_id])
    jac_now = np.zeros((3, model.nv))
    jac_next = np.zeros_like(jac_now)
    jac_dot = np.zeros_like(jac_now)

    mujoco.mj_jacGeom(model, data, jac_now, None, foot_id)
    mujoco.mj_jacDot(
        model, data, jac_dot, None, data.geom_xpos[foot_id], foot_body
    )
    jacobian_bias = jac_dot @ v
    foot_pos = data.geom_xpos[foot_id].copy()

    dt = 1e-6
    mujoco.mj_integratePos(model, data.qpos, v, dt)
    mujoco.mj_forward(model, data)
    mujoco.mj_jacGeom(model, data, jac_next, None, foot_id)
    bias_fd = ((jac_next - jac_now) @ v) /dt

    print("Jdot @ v:", jacobian_bias)
    print("FD bias: ", bias_fd)
    np.testing.assert_allclose(jacobian_bias, bias_fd, atol=1e-6, rtol=0)

    foot_vel = jac_now @ v
    target_pos = foot_pos + np.array([0.0, 0.0, 0.04])

    desired_acc = 25.0 * (target_pos - foot_pos) - 10.0 * foot_vel
    task_rhs = desired_acc - jacobian_bias

    print("Foot velocity:", foot_vel)
    print("Desired acceleration:", desired_acc)
    print("Jdot @ v:", jacobian_bias)
    print("Swing task RHS:", task_rhs)

    np.testing.assert_allclose(
        task_rhs + jacobian_bias, desired_acc, atol=1e-12, rtol=0
    )

    qacc_task, _, _, _ = np.linalg.lstsq(jac_now, task_rhs, rcond=None)
    foot_acc_check = jac_now @ qacc_task + jacobian_bias

    print("Task-only qacc shape:", qacc_task.shape)
    print("Reconstructed foot acceleration:", foot_acc_check)

    np.testing.assert_allclose(
        foot_acc_check, desired_acc, atol=1e-10, rtol=0
    )

    task_weight = 1.0
    P_task = task_weight * (jac_now.T @ jac_now)
    q_task = -task_weight * (jac_now.T @ task_rhs)

    qacc_from_qp = np.linalg.solve(
        P_task + 1e-10 * np.eye(model.nv),
        -q_task
    )

    task_acc_from_qp = jac_now @ qacc_from_qp + jacobian_bias

    print("Task QP matrix shape:", P_task.shape)
    print("Task QP acceleration:", task_acc_from_qp)
    np.testing.assert_allclose(
        task_acc_from_qp, desired_acc, atol=1e-6, rtol=0
    )

if __name__ == "__main__":
    main()
