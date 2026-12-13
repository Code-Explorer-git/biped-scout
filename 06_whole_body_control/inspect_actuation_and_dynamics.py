"""Check rigid-body dynamics, contact wrenches and motor torques."""

from pathlib import Path

import mujoco
import numpy as np


def build_actuator_map(model):
    actuator_map = np.zeros((model.nv, model.nu))
    #actuator_id：0，1，2，3，4，5。
    #model.actuator_trnid找到每一个电机驱动的关节id
    #model.jnt_dofadr查找某个关节在全局中的位置作为行，actuator_id作为列
    for actuator_id in range(model.nu):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        actuator_map[model.jnt_dofadr[joint_id], actuator_id] = 1.0
    return actuator_map


def main():
    model_path = Path(__file__).resolve().parents[1] / "models" / "biped_scout.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)
    #找到 rootz 的位置，在原值上减 0.020 m。躯干和腿整体往下挪 2 厘米，脚底因此压进地面，制造接触场景。
    data.joint("rootz").qpos[0] -= 0.020
    data.joint("right_hip").qpos[0] = 0.15
    data.joint("right_knee").qpos[0] = 0.60
    mujoco.mj_forward(model, data)

    mass_matrix = np.zeros((model.nv, model.nv))
    #把 MuJoCo 内部存的质量矩阵写成完整的二维数组。它描述的是这套连杆在当前姿态下的惯性。
    mujoco.mj_fullM(model, data, mass_matrix)

    residual = ( mass_matrix @ data.qacc + data.qfrc_bias - data.qfrc_actuator - data.qfrc_passive - data.qfrc_constraint)

    print("Mass matrix shape:", mass_matrix.shape)
    print("Contact count:", data.ncon)
    rootz_dof = model.joint("rootz").dofadr[0]
    print(f"Contact generalized force on rootz: {data.qfrc_constraint[rootz_dof]:.2f} N")
    assert data.ncon > 0

    left_sole_id  = model.geom("left_sole_contact").id
    floor_geom_id = model.geom("floor").id

    assert all(
        set(contact.geom) == {floor_geom_id, left_sole_id}
        for contact in data.contact
    )

    print(f"Max dynamics residual: {np.max(np.abs(residual)):.3e}")
    np.testing.assert_allclose(residual, 0.0, atol=1e-8, rtol=0)

    #jacobi矩阵J能把全身速度换成点的速度。同一张表转置以后，能把点上受的力换成全身的广义力
    #找名为 floor 的地面几何物体编号
    floor_id = model.geom("floor").id
    #是 9 格的累加器，保存所有脚底接触贡献的广义力总和。
    contact_force = np.zeros(model.nv)
    #接收接触点的平移雅可比
    jac_linear = np.zeros((3, model.nv))
    #接收刚体的角速度雅可比。地面若直接施加接触力矩，就用它来换算。
    jac_angular = np.zeros((3, model.nv))
    #前三格装力，后三格装力矩。
    wrench_local = np.zeros(6)

    for contact_id in range(data.ncon):
        #取出本次接触的记录。里面有两个几何体编号、接触位置、接触坐标轴等。
        contact = data.contact[contact_id]
        #把两个编号拆开存入两个变量。
        geom1, geom2 = contact.geom
        #检查这对几何体里有地板。
        assert floor_id in (geom1, geom2)

        foot_geom = geom2 if geom1 == floor_id else geom1
        #接触双方受力大小相同、方向相反。保证最后拿到的是作用在机器人脚上的力。
        sign = 1 if floor_id == geom1 else -1
        #查这个脚底盒子挂在哪个刚体上
        foot_body = int(model.geom_bodyid[foot_geom])
        #把这个接触点的 6 个力和力矩分量写进 wrench_local
        mujoco.mj_contactForce(model, data, contact_id, wrench_local)
        #contact.frame 中有三条接触坐标轴的方向。reshape(3, 3) 把 9 个数排成 3 行 3 列，每行是一条轴在世界中的方向。.T 转置后，每列是一条轴，乘以局部分量就能把三条轴方向按分量加起来。
        to_world = contact.frame.reshape(3,3).T
        force_world = sign * (to_world @ wrench_local[:3])
        torque_world = sign * (to_world @ wrench_local[3:])
        #在这个脚刚体的实际接触点上算两份雅可比
        mujoco.mj_jac(model, data, jac_linear, jac_angular, contact.pos, foot_body)
        #jac_linear.T @ force_world 把接触力变成 9 格广义力。jac_angular.T @ torque_world 对接触力矩做同样的事。
        contact_force += jac_linear.T @ force_world + jac_angular.T @ torque_world

    print(f"Max contact mapping error: {np.max(np.abs(contact_force - data.qfrc_constraint)):.3e}")
    np.testing.assert_allclose(contact_force, data.qfrc_constraint, atol=1e-8, rtol=0)

    #六个电机的出力，怎么排进九个自由度？有六个电机，但全身方程有九行。比如右膝电机的力矩应该放到右膝那行，rootx、rootz 和 pitch 的三个位置留零。actuator_map 就负责这件事。
    #把六个测试指令写进已有的控制数组
    data.ctrl[:] = [0.1, -0.2, 0.3, -0.1, 0.2, -0.3]
    mujoco.mj_forward(model, data)

    #得到自由度和电机数（9，6），每一行对应一个全身自由度，每一列对应一个电机。
    actuator_map = build_actuator_map(model)
    #关节力矩 = 电机力 × 齿轮比。
    #(9, 6) 的映射矩阵 乘(6,) 的电机力矩向量 = (9,) 的全局广义力。
    joint_torques = model.actuator_gear[:, 0] * data.actuator_force
    generalized_actuator_force = actuator_map @ joint_torques

    print("Actuator map shape:", actuator_map.shape)
    print("Mapped actuator force:", generalized_actuator_force)
    np.testing.assert_allclose(
        generalized_actuator_force, data.qfrc_actuator, atol=1e-8, rtol=0
    )

    mujoco.mj_fullM(model, data, mass_matrix)
    contact_map = np.zeros((model.nv, 6 * data.ncon))
    contact_wrenches = np.zeros(6 * data.ncon)

    for i in range(data.ncon):
        contact = data.contact[i]
        geom1, geom2 = contact.geom
        foot_geom = geom2 if geom1 == floor_id else geom1
        sign = 1 if geom1 == floor_id else -1
        foot_body = int(model.geom_bodyid[foot_geom])

        mujoco.mj_jac(model, data, jac_linear, jac_angular, contact.pos, foot_body)
        mujoco.mj_contactForce(model, data, i, wrench_local)
        to_world = contact.frame.reshape(3,3).T

        columns = slice(6*i, 6*(i+1))
        contact_map[:,columns] = np.hstack((jac_linear.T, jac_angular.T))
        contact_wrenches[columns] = sign * np.r_[
            to_world @ wrench_local[:3],
            to_world @ wrench_local[3:],
        ]
    #A_eq [9x9,9x6,9x48]=[9x63]
    A_eq = np.hstack((mass_matrix, -actuator_map, -contact_map))
    b_eq = data.qfrc_passive - data.qfrc_bias
    reference = np.r_[data.qacc, joint_torques, contact_wrenches]
    eq_error = A_eq @ reference - b_eq

    print("Dynamics equality shape:", A_eq.shape)
    print(f"Max equality error: {np.max(np.abs(eq_error)):.3e}")
    np.testing.assert_allclose(eq_error, 0.0, atol=1e-8, rtol=0)

if __name__ == "__main__":
    main()
