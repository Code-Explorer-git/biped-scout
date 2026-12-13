from pathlib import Path

import numpy as np

data_dir = Path(__file__).resolve().parent.parent / "results" / "data"

cases = (
    ("前推", "固定踝角", "stand_kp80_kd10_f+20_ep1.csv"),
    ("前推", "双踝反馈", "ankle_rate_feedback_kp80_kd10_f+20_ep1.csv"),
    ("后推", "固定踝角", "stand_kp80_kd10_f-20_ep1.csv"),
    ("后推", "双踝反馈", "ankle_rate_feedback_kp80_kd10_f-20_ep1.csv"),
    ("前推", "LQR", "ankle_lqr_80_kd10_f+20_ep1.csv"),
    ("后推", "LQR", "ankle_lqr_80_kd10_f-20_ep1.csv"),
    ("后推", "LQR + 限速", "ankle_lqr_rate_limit_80_kd10_f-20_ep1.csv"),
)

def measure_recovery(data):
    entered_at = None

    for row in data:
        t = float(row["time_s"])
        if t < 2.10:
            continue
        if abs(row["pitch_deg"]) > 1.0:
            entered_at = None
            continue
        if entered_at is None:
            entered_at = t
        if t - entered_at >= 0.50:
            return entered_at - 2.10

    return None


def main():
    for direction, controller, filename in cases:
        data = np.genfromtxt(data_dir / filename, delimiter=",", names=True)

        after_push_start = data[data["time_s"] > 2.0 + 1e-9]
        peak_pitch = np.max(np.abs(after_push_start["pitch_deg"]))
        peak_com = np.max(np.abs(after_push_start["com_shift_cm"]))

        print(f"{direction} | {controller} | 峰值倾角 {peak_pitch:.2f}° | 最大重心偏移 {peak_com:.2f} cm")
        recovery = measure_recovery(data)
        if recovery is None:
            print("  仿真结束前未确认姿态恢复")
        else:
            print(f"  姿态恢复时间 {recovery:.3f} s")

        if "ankle_target_deg" in data.dtype.names:
            at_limit = np.isclose(
                np.abs(after_push_start["ankle_target_deg"]),
                2.0,
                atol = 1e-8,
                rtol = 0.0
            )
            print(f"  踝角目标触限 {np.count_nonzero(at_limit)} 个控制周期")
            peak_step_deg = np.max(np.abs(np.diff(data["ankle_target_deg"])))
            print(f"  最大单步踝角目标变化 {peak_step_deg:.3f}°")

if __name__ == "__main__":
    main()
