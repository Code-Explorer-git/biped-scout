import argparse
from contextlib import nullcontext
import math
from pathlib import Path
from time import perf_counter, sleep

import mujoco
import mujoco.viewer

xml = """
<mujoco>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <camera name="side" pos="-0.055 -0.85 0.025" xyaxes="1 0 0 0 0 1" fovy="39"/>
    <site type="capsule" fromto="0 0 0 0 0 0.18" size="0.022" rgba="0.55 0.60 0.68 1"/>
    <site type="capsule" fromto="0 0.035 0 -0.125 0.035 -0.216506" size="0.007" rgba="1 0.66 0.16 1"/>
    <body name="shin">
      <joint name="right_knee" type="hinge" axis="0 1 0" damping="0.08"/>
      <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="1" rgba="0.22 0.66 0.94 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="right_knee" gear="75" ctrlrange="-1 1"/>
  </actuator>
</mujoco>
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="只输出角度")
    parser.add_argument("--gif", type=Path, help="离屏录制 GIF 到指定路径")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    knee = data.joint("right_knee")
    target = math.radians(30)
    knee.qpos[0] = target
    kd = 0.0

    peak_angle = 0.0
    peak_error_deg = 0.0
    inside_since = None
    recovery_time = None
    frames = []
    frame_interval = 0.08  # 每帧推进 0.02 秒物理时间，按四分之一速度播放。

    show_viewer = not args.headless and args.gif is None
    viewer_context = mujoco.viewer.launch_passive(model, data) if show_viewer else nullcontext()
    render_context = mujoco.Renderer(model, height=360, width=480) if args.gif else nullcontext()
    mujoco.mj_forward(model, data)

    with viewer_context as viewer, render_context as renderer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = model.camera("side").id
            viewer.sync()
            sleep(0.75)
        if renderer is not None:
            renderer.update_scene(data, camera="side")
            frames.append(renderer.render().copy())

        for step in range(1, 1001):
            if viewer is not None and not viewer.is_running():
                return
            frame_start = perf_counter() if step % 10 == 1 else frame_start

            angle = knee.qpos[0]
            error = target - angle
            angular_velocity = knee.qvel[0]
            torque = 4.0 * error - kd * angular_velocity
            data.ctrl[0] = torque / 75.0
            push_active = 500 < step <= 550
            data.qfrc_applied[0] = 2.0 if push_active else 0.0
            mujoco.mj_step(model, data)

            angle_deg = math.degrees(knee.qpos[0])
            peak_angle = max(peak_angle, angle_deg)
            error_deg = abs(angle_deg - math.degrees(target))

            if step > 500:
                peak_error_deg = max(peak_error_deg, error_deg)

            if step >= 550 and recovery_time is None:
                if error_deg <= 1.0:
                    if inside_since is None:
                        inside_since = step
                    if step - inside_since >= 100:
                        recovery_time = (inside_since - 550) * model.opt.timestep
                else:
                    inside_since = None


            if step % 100 == 0:
                print(f"{data.time:.2f} s | 目标 30.0° | 实际 {angle_deg:.1f}°")

            if step % 10 == 0 and (viewer is not None or renderer is not None):
                mujoco.mj_forward(model, data)
                if renderer is not None:
                    renderer.update_scene(data, camera="side")
                    frames.append(renderer.render().copy())
                if viewer is not None:
                    viewer.sync()
                    sleep(max(0.0, frame_interval - (perf_counter() - frame_start)))

        print(f"最大角度 {peak_angle:.1f}°")
        print(f"受扰后最大偏差 {peak_error_deg:.1f}°")
        if recovery_time is None:
            print("本轮未确认恢复")
        else:
            print(f"恢复时间 {recovery_time:.3f} s")
        if viewer is not None:
            print("演示结束。关闭 MuJoCo 窗口退出。")
            while viewer.is_running():
                viewer.sync()
                sleep(0.03)

    if args.gif:
        import imageio.v3 as iio

        iio.imwrite(args.gif, frames, duration=round(1000 * frame_interval), loop=0)


if __name__ == "__main__":
    main()
