# Biped-Scout 学习记录

所有命令从仓库根目录执行。模型为 [biped_scout.xml](../models/biped_scout.xml)，历史曲线和数据见 [results](../results)。站立实验是矢状面双足模型，WBC 演示为一次抬脚和保持。

## 01 · 从单膝到双踝反馈

先读 [膝关节 P/PD 对照](../01_pd_control/compare_knee_p_pd.py) 中的位置误差项和速度反馈项，再读 [六关节站立](../01_pd_control/run_biped_standing.py) 的关节目标与施力窗口。最后对比 [倾角反馈](../01_pd_control/run_ankle_pitch_feedback.py) 和 [倾角加角速度反馈](../01_pd_control/run_ankle_pitch_rate_feedback.py)。

```powershell
python -B 01_pd_control/compare_knee_p_pd.py --headless
python -B 01_pd_control/summarize_push_recovery.py
```

## 02–03 · 从实验数据到 LQR

[辨识与验证入口](../02_model_identification/validate_four_state_and_export_lqr.py)用输入与前后相邻状态拟合离散模型，计算平衡点和 LQR 增益，用独立指令验证 1、10、25 步预测。状态依次是躯干倾角、角速度、重心前后位移和速度。对比 [LQR](../03_lqr/run_lqr.py) 和 [限速 LQR](../03_lqr/run_rate_limited_lqr.py)，找出状态误差、角度裁剪、每拍变化裁剪三段代码。

```powershell
python -B 02_model_identification/validate_four_state_and_export_lqr.py
python -B 03_lqr/run_rate_limited_lqr.py --headless --mode stand --episodes 1 --steps 625 --ankle-kd 10 --push-force -20
```

辨识命令会重新生成 `results/data/ankle_lqr.npz`，仿真复跑会覆盖对应工况的 CSV。

## 04–05 · 从 QP 约束到滚动优化

先看 [标量 QP](../04_quadratic_programming/solve_angle_and_rate_bound_qp.py) 怎样用上一拍角度构造单步变化区间。再看 [两步预测](../05_mpc/predict_two_steps.py) 和 [线性 MPC 练习](../05_mpc/practice_linear_mpc.py)，用同一初始状态对拍逐步预测和堆叠预测，再比较两个求解器的计划与完整代价。闭环每拍执行计划的第一项，然后读取新状态重新求解。

```powershell
python -B 05_mpc/practice_linear_mpc.py
python -B 05_mpc/run_mpc_osqp.py --headless --mode stand --episodes 1 --steps 625 --ankle-kd 10 --push-force -20 --horizon 20
```

## 06 · 动力学、支撑约束与闭环 WBC

按 [运动学](../06_whole_body_control/inspect_foot_kinematics.py)、[动力学](../06_whole_body_control/inspect_actuation_and_dynamics.py)、[单帧 QP 验收](../06_whole_body_control/check_single_frame_qp.py)、[求解器](../06_whole_body_control/solve_whole_body_qp.py)、[抬脚演示](../06_whole_body_control/run_foot_lift.py) 的顺序读。着重追踪 `J @ qacc + Jdot @ qvel`、浮动基动力学和实际接触点如何进入 QP。

```powershell
python -B 06_whole_body_control/check_single_frame_qp.py
python -B 06_whole_body_control/check_baseline_regression.py
python -B 06_whole_body_control/run_robustness_cases.py
```

`stop=completed` 表示跑到设定时长，`PASS` 同时要求发生离地、保持时间达标、俯仰与滑移受控、QP 约束残差达标。失败工况通过 `REPLAY` 命令查看实际动作。

## 早期实验笔记

- [早期交接笔记](early_course_notes.md)保留早期实验数据和当时遇到的问题。
