"""Run the double-support to right-foot lift WBC demonstration."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter, sleep

import mujoco
import mujoco.viewer
import numpy as np
from collections import deque

from solve_whole_body_qp import solve_wbc


def make_standing_pose(torso_mass_scale=1.0):
    path = Path(__file__).resolve().parents[1] / "models" / "biped_scout.xml"
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    if torso_mass_scale != 1.0:
        torso_id = model.body("torso").id
        model.body_mass[torso_id] *= torso_mass_scale
        model.body_inertia[torso_id] *= torso_mass_scale
        mujoco.mj_setConst(model, data)

    # Bent knees leave room for both the support and swing tasks.
    for side in ("left", "right"):
        data.joint(f"{side}_hip").qpos[0] = -0.45
        data.joint(f"{side}_knee").qpos[0] = 0.90
        data.joint(f"{side}_ankle").qpos[0] = -0.45
    mujoco.mj_forward(model, data)

    foot_id = model.geom("right_sole_contact").id
    sole_bottom = data.geom_xpos[foot_id, 2] - model.geom_size[foot_id, 2]
    data.joint("rootz").qpos[0] -= sole_bottom + 0.001
    mujoco.mj_forward(model, data)
    return model, data


def run(headless=False, torso_mass_scale = 1.0, nominal_wbc=False, friction_scale=1.0, delay_steps=0, push_force=0.0):
    model, data = make_standing_pose(torso_mass_scale)
    for name in ("floor", "left_sole_contact", "right_sole_contact"):
        geom_id = model.geom(name).id
        model.geom_friction[geom_id, 0] *= friction_scale
    mujoco.mj_forward(model, data)
    controller_model, controller_data = model, data
    if nominal_wbc:
        controller_model, controller_data = make_standing_pose()
    elif delay_steps > 0:
        controller_data = mujoco.MjData(controller_model)
    state_history = deque(maxlen=delay_steps +1)
    floor = model.geom("floor").id
    left = model.geom("left_sole_contact").id
    right = model.geom("right_sole_contact").id
    torso_id = model.body("torso").id
    gear = model.actuator_gear[:, 0]
    posture = data.qpos.copy()
    right_start = data.geom_xpos[right].copy()
    left_start_x = data.geom_xpos[left, 0]
    lift_start, lift_duration, lift_height = 0.5, 0.8, 0.04
    duration = 5.0
    substeps = 4
    control_dt = substeps * model.opt.timestep
    step_count = round(duration / control_dt)
    hold_step_count = round(1.0 / control_dt)
    peak_pitch = peak_slip = max_violation = 0.0
    held_steps = 0
    lift = 0.0
    stop_reason = "completed"
    lift_off_time = None
    starting_contacts = [set(contact.geom) for contact in data.contact]
    if {floor, left} not in starting_contacts or {floor, right} not in starting_contacts:
        raise RuntimeError("The demonstration must start with both soles on the ground.")

    viewer_context = nullcontext() if headless else mujoco.viewer.launch_passive(model, data)
    with viewer_context as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.0, 0.0, 0.55]
                viewer.cam.distance = 2.6
                viewer.cam.azimuth = 143
                viewer.cam.elevation = -12
            viewer.sync()

        for step in range(step_count):
            start = perf_counter()
            if viewer is not None and not viewer.is_running():
                stop_reason = "viewer_closed"
                break

            # Plan the support switch at 0.5 s and lift with a smooth target.
            lifting = step * control_dt >= lift_start
            progress = np.clip((step * control_dt - lift_start) / lift_duration, 0.0, 1.0)
            target = right_start.copy()
            target[2] += lift_height * progress**2 * (3 - 2 * progress)
            if controller_data is not data:
                state_history.append((data.qpos.copy(), data.qvel.copy()))
                qpos_observed, qvel_observed = state_history[0]
                controller_data.qpos[:] = qpos_observed
                controller_data.qvel[:] = qvel_observed
                mujoco.mj_forward(controller_model, controller_data)
            try:
                result = solve_wbc(
                    controller_model, controller_data, right, target, kp=250.0, kd=32.0,
                    support_foot=left if lifting else None,
                    support_weight=10.0, posture=posture,
                )
            except (RuntimeError, ValueError) as error:
                stop_reason = f"wbc_error: {error}"
                print(f"Stopped at t={data.time:.3f} s | {error}")
                break

            data.ctrl[:] = result.joint_torques / gear
            for substep in range(substeps):
                physics_step = step * substeps + substep
                push_active = 1000 <= physics_step < 1050
                data.xfrc_applied[torso_id, 0] = push_force if push_active else 0.0
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)

            contact_pairs = [set(contact.geom) for contact in data.contact]
            left_contacts = contact_pairs.count({floor, left})
            right_contacts = contact_pairs.count({floor, right})
            lift = data.geom_xpos[right, 2] - right_start[2]
            slip = data.geom_xpos[left, 0] - left_start_x
            pitch = np.rad2deg(data.joint("pitch").qpos[0])
            peak_slip = max(peak_slip, abs(slip))
            peak_pitch = max(peak_pitch, abs(pitch))
            max_violation = max(max_violation, result.max_constraint_violation)
            if lifting and left_contacts > 0 and right_contacts == 0 and lift_off_time is None:
                lift_off_time = data.time
                print(f"Right foot lifted off at t={lift_off_time:.3f} s")
            if step >= step_count - hold_step_count:
                held_steps += int(left_contacts > 0 and right_contacts == 0
                                  and abs(lift - lift_height) <= 0.005)

            if step % 25 == 0 or step == step_count - 1:
                print(
                    f"t={data.time:.3f}s | contacts L/R={left_contacts}/{right_contacts}"
                    f" | lift={lift * 100:.2f} cm | pitch={pitch:+.2f} deg | QP={result.status}"
                )
            if left_contacts == 0:
                stop_reason = "lost_left_support"
                print(f"Lost left support at t={data.time:.3f} s")
                break
            if viewer is not None:
                viewer.sync()
                sleep(max(0.0, control_dt - (perf_counter() - start)))

        passed = (
            data.time >= duration - 1e-9
            and lift_off_time is not None
            and held_steps == hold_step_count
            and peak_pitch <= 2.0
            and peak_slip <= 0.005
            and max_violation <= 1e-4
        )
        print(
            f"{'PASS' if passed else 'FAIL'} | t={data.time:.3f}s"
            f" | peak pitch={peak_pitch:.3f} deg | peak left slip={peak_slip * 1000:.3f} mm"
            f" | max QP violation={max_violation:.2e} | hold samples={held_steps}/{hold_step_count}"
        )
        if viewer is not None and viewer.is_running():
            print("Close the viewer to exit.")
            while viewer.is_running():
                viewer.sync()
                sleep(0.02)
        return {
            "passed": passed,
            "stop_reason": stop_reason,
            "end_time_s": float(data.time),
            "lift_cm": float(lift * 100),
            "peak_pitch_deg": float(peak_pitch),
            "peak_left_slip_mm": float(peak_slip * 1000),
            "held_steps": held_steps,
            "hold_step_count": hold_step_count,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--torso-mass-scale", type=float, default=1.0)
    parser.add_argument("--nominal-wbc", action="store_true")
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument("--delay-steps", type=int, default=0)
    parser.add_argument("--push-force", type=float, default=0.0)
    args = parser.parse_args()
    if not np.isfinite(args.torso_mass_scale) or args.torso_mass_scale <= 0:
        parser.error("--torso-mass-scale must be finite and positive")
    if args.delay_steps < 0:
        parser.error("--delay-steps must be nonnegative")
    result = run(
        args.headless, args.torso_mass_scale, args.nominal_wbc,
        friction_scale=args.friction_scale,
        delay_steps=args.delay_steps,
        push_force=args.push_force,
    )