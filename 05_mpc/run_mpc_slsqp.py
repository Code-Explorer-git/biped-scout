"""Run a basic simulation of biped_scout.xml with zero or random motor inputs."""
import argparse
import csv
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, sleep

import mujoco
import mujoco.viewer
import numpy as np
from scipy.optimize import LinearConstraint, minimize

def foot_contacts(data, floor_id, foot_ids):
    touching = set()
    for contact in data.contact:
        if contact.geom1 == floor_id:
            touching.add(contact.geom2)
        elif contact.geom2 == floor_id:
            touching.add(contact.geom1)
    return tuple("接地" if foot in touching else "离地" for foot in foot_ids)


def run(args):
    model_path = Path(__file__).resolve().parent.parent / "models" / "biped_scout.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    params_path = Path(__file__).resolve().parent.parent / "results" / "data" / "ankle_lqr.npz"
    with np.load(params_path) as params:
        K = params["K"]
        x_eq = params["x_eq"]
        limit = params["limit"].item()
        A = params["A"]
        B = params["B"][:,0]
        Q = params["Q"]
        R = params["R"].item()
    torso_id = model.body("torso").id
    rng = np.random.default_rng(args.seed)
    floor_id = model.geom("floor").id
    foot_ids = tuple(model.geom(side + "_sole_contact").id for side in ("left", "right"))
    physics_steps = 4
    control_dt = model.opt.timestep * physics_steps
    horizon = args.horizon
    difference = np.eye(horizon) - np.eye(horizon, k=-1)
    viewer_context = nullcontext() if args.headless else mujoco.viewer.launch_passive(model, data)

    print(f"模型：{model_path.name} | 电机：{model.nu} | 控制周期：{control_dt * 1000:g} ms")
    print(f"控制模式：{args.mode} | 观测顺序：左脚、右脚")
    with viewer_context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.lookat[:] = [0, 0, 0.6]
                viewer.cam.distance = 2.6
                viewer.cam.azimuth = 143
                viewer.cam.elevation = -12

        for episode in range(1, args.episodes + 1):
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            print(f"\n第 {episode} 回合")
            reason = "达到步数上限"

            com_x_before_push = None
            com_shift_cm = 0.0
            peak_com_shift_cm = 0.0
            rows = []
            solve_times = []
            previous_target = 0.0
            max_change = np.deg2rad(0.15)
            previous_com_x = float(data.subtree_com[torso_id, 0])

            for step in range(1, args.steps + 1):
                start = perf_counter()
                if viewer is not None and not viewer.is_running():
                    return

                ankle_target = 0.0
                current_com_x = float(data.subtree_com[torso_id, 0])
                com_speed = (current_com_x - previous_com_x) / control_dt
                previous_com_x = current_com_x

                if args.mode == "stand" and com_x_before_push is not None:
                    pitch_joint = data.joint("pitch")
                    x_now = np.array([
                        pitch_joint.qpos[0],
                        pitch_joint.qvel[0],
                        current_com_x - com_x_before_push,
                        com_speed,
                    ])
                    z = x_now - x_eq
                    if step == 251:
                        print(f"首次外环读数 t={data.time:.3f}s | z.shape={z.shape} | z={z}")
                    def cost(commands_deg):
                        commands_rad = np.deg2rad(commands_deg)
                        predicted_state = z
                        total = R * np.sum(commands_rad ** 2)
                        for command_rad in commands_rad:
                            predicted_state = A @ predicted_state + B * command_rad
                            total += predicted_state @ Q @ predicted_state
                        return total

                    last_deg = np.rad2deg(previous_target)
                    rate_deg = np.rad2deg(max_change)
                    limit_deg = np.rad2deg(limit)
                    lower = np.full(horizon, -rate_deg)
                    upper = np.full(horizon, rate_deg)
                    lower[0] += last_deg
                    upper[0] += last_deg

                    solve_start = perf_counter()
                    plan = minimize(
                        cost,
                        x0=np.full(horizon, last_deg),
                        method="SLSQP",
                        bounds=[(-limit_deg, limit_deg)] * horizon,
                        constraints=[LinearConstraint(difference, lower, upper)],
                        options={"ftol": 1e-12},
                    )
                    solve_ms = (perf_counter() - solve_start) * 1000
                    solve_times.append(solve_ms)
                    if step <= 253 or solve_ms > 8.0:
                        print(f"第 {step} 拍 | SLSQP {solve_ms:.3f} ms")
                    if plan.success:
                        ankle_target = np.deg2rad(plan.x[0])
                        if step <= 253:
                            print(f"第 {step} 拍 | N={plan.x.size} | 发送 {plan.x[0]:+.6f}°")
                    else:
                        ankle_target = previous_target
                        print(f"第 {step} 拍求解失败，保持上一拍目标：{plan.message}")
                    
                previous_target = ankle_target
                if args.mode == "random":
                    # Small normalized commands. MuJoCo maps them through the actuator gears.
                    data.ctrl[:] = rng.uniform(-0.12, 0.12, size=model.nu)
                elif args.mode == "knee":
                    data.ctrl[:] = 0.0
                    knee_motor_id = model.actuator("right_knee_motor").id
                    data.ctrl[knee_motor_id] = 0.02 if data.time < 0.20 else 0.0
                elif args.mode == "stand":
                    for side in ("right", "left"):
                        for part in ("hip", "knee", "ankle"):
                            name = f"{side}_{part}"
                            joint = data.joint(name)
                            motor = model.actuator(f"{name}_motor")

                            angle = joint.qpos[0]
                            angular_velocity = joint.qvel[0]
                            target = ankle_target if part == "ankle" else 0.0
                            
                            error = target - angle
                            kp = args.ankle_kp if part == "ankle" else 80.0
                            kd = args.ankle_kd if part == "ankle" else 5.0
                            torque = kp * error - kd * angular_velocity

                            data.ctrl[motor.id] = np.clip(torque / motor.gear[0], -1.0, 1.0)
                else:
                    data.ctrl[:] = 0.0
                for substep in range(physics_steps):
                    physics_step = (step - 1) * physics_steps + substep
                    push_active = args.mode == "stand" and 1000 <= physics_step < 1050
                    data.xfrc_applied[torso_id,0] = args.push_force if push_active else 0.0
                    mujoco.mj_step(model, data)

                mujoco.mj_forward(model, data)

                if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()):
                    raise RuntimeError("仿真状态出现无效数值。")
                right_knee = float(data.joint("right_knee").qpos[0])
                knee_dof = model.joint("right_knee").dofadr[0]
                knee_torque = float(data.qfrc_actuator[knee_dof])
                height = float(data.body("torso").xpos[2])
                pitch = float(data.joint("pitch").qpos[0])
                speed = float(data.joint("rootx").qvel[0])
                fallen = height < 0.55 or abs(pitch) > np.deg2rad(55)

                com_x = float(data.subtree_com[torso_id,0])
                if args.mode == "stand" and step == 250:
                    com_x_before_push = com_x
                if com_x_before_push is not None:
                    com_shift_cm = 100 * (com_x - com_x_before_push)
                    peak_com_shift_cm = max(peak_com_shift_cm, abs(com_shift_cm))

                rows.append((data.time, np.rad2deg(pitch), com_shift_cm, np.rad2deg(ankle_target)))

                if step == 1 or step % 25 == 0 or fallen:
                    left, right = foot_contacts(data, floor_id, foot_ids)
                    print(
                        f"{step:4d} 步 | {data.time:5.2f} s | "
                        f"速度 {speed:+.2f} m/s | 高度 {height:.2f} m | "
                        f"重心前后偏移 {com_shift_cm:+.2f} cm | "
                        f"右膝 {np.rad2deg(right_knee):+.1f}° | "
                        f"右膝电机力矩 {knee_torque:+.2f} N·m | "
                        f"倾角 {np.rad2deg(pitch):+.1f}° | 左脚 {left} / 右脚 {right}"
                    )

                if viewer is not None:
                    # Refresh at about half the control frequency.
                    if step % 2 == 0 or step == 1 or fallen:
                        with viewer.lock():
                            viewer.cam.lookat[0] = data.body("torso").xpos[0]
                        viewer.sync()
                    remaining = control_dt - (perf_counter() - start)
                    if remaining > 0:
                        sleep(remaining)

                if fallen:
                    reason = "触发跌倒判定"
                    break

            if com_x_before_push is not None:
                print(f"受推后最大重心偏移 {peak_com_shift_cm:.2f} cm")
            print(f"回合结束：{reason}")
            if solve_times:
                times = np.array(solve_times)
                print(f"Mean: {np.mean(times):.3f} ms")
                print(f"P95:  {np.percentile(times, 95):.3f} ms")
                print(f"Max:  {np.max(times):.3f} ms")
                print(f"Over 8 ms: {np.sum(times > 8)}/{len(times)}")

            if args.mode == "stand":
                csv_path = Path(__file__).resolve().parent.parent / "results" / "data" / (
                f"ankle_mpc_n{horizon}_steps{args.steps}_{args.ankle_kp:g}_kd{args.ankle_kd:g}_f{args.push_force:+g}_ep{episode}.csv"
                )
                csv_path.parent.mkdir(parents=True, exist_ok=True)
                with csv_path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(("time_s", "pitch_deg", "com_shift_cm", "ankle_target_deg"))
                    writer.writerows(rows)
                print(f"数据已保存：{csv_path}")
            
            if viewer is not None and viewer.is_running():
                sleep(0.5)
        if viewer is not None and viewer.is_running():
            print("调试完成。可以拖动视角查看最后一帧，关闭窗口退出。")
            while viewer.is_running():
                viewer.sync()
                sleep(0.03)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("random", "zero","knee","stand"), default="random")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true", help="运行仿真但不打开窗口")
    parser.add_argument("--ankle-kp", type=float, default=80.0, help="双踝刚度")
    parser.add_argument("--ankle-kd", type=float, default=5.0, help="双踝阻尼")
    parser.add_argument("--push-force", type=float, default=20.0,help="躯干 X 方向推力（N）")
    parser.add_argument("--horizon", type=int, default=2) 
    options = parser.parse_args()
    if options.horizon < 1:
        parser.error("--horizon 必须是正整数")
    if options.episodes < 1 or options.steps < 1:
        parser.error("--episodes 和 --steps 必须是正整数")
    try:
        run(options)
    except KeyboardInterrupt:
        print("\n已停止调试。")

