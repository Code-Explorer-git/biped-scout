# Biped-Scout 早期实验记录

> 这里记录早期实验的配置和测量结果。复盘顺序请看 [学习路线](learning_journey.md)。


## 项目与进度

- 已完成单膝 P/PD、六关节阻抗站立、双踝刚度与阻尼比较、双踝倾角及角速度反馈、双向 ±20 N 推扰和恢复曲线。固定踝角 → 双踝倾角与角速度反馈，前推最大重心偏移 3.13 → 2.29 cm、姿态恢复 1.108 → 0.380 s；后推 5.36 → 4.33 cm、1.332 → 0.740 s。施力 2.00–2.10 s，姿态恢复按撤力后进入 ±1° 并保持 0.50 s 判定。
- 已有 `results\data\ankle_response_ep1.csv`，由 `02_model_identification/collect_training_response.py` 导出，共 750 行，控制周期 8 ms。第 k 行是施加指令前的状态和本周期的双踝目标，第 k+1 行给下一状态。
- 两状态拟合已修正，四状态独立验证已跑通。入口为 `02_model_identification/validate_four_state_and_export_lqr.py`，另有 `results\data\ankle_response_validation_ep1.csv`。状态顺序是躯干倾角（rad）、躯干角速度（rad/s）、重心相对 2.00 s 位置的 X 偏移（m）、重心前后速度（m/s，后向差分）。模型为 `x_next = A @ x + B[:, 0] * u + bias`，其中 `u` 是两踝共用的目标角修正（rad）。独立指令下 25 步预测的倾角和重心平均绝对误差约 0.091°、0.044 cm。零输入模型平衡点由 `solve(I - A, bias)` 求得。
- LQR 已接入 `03_lqr/run_lqr.py`，参数文件为 `results\data\ankle_lqr.npz`，现有导出只包含 `K`、`x_eq` 和 `limit`。在线执行 `u = clip(-(K @ (x_now - x_eq)).item(), -limit, limit)`，限幅 ±2°。六关节均有 PD 内环，外环只改双踝目标，髋膝目标为 0°。双踝内环 Kp=80、Kd=10。0 N 和 +5 N 已验证。±20 N 的 LQR 数据分别为 `ankle_lqr_80_kd10_f+20_ep1.csv` 和 `ankle_lqr_80_kd10_f-20_ep1.csv`，统计入口是 `01_pd_control/summarize_push_recovery.py`。
- 在 +20 N／−20 N 下，手调倾角和角速度反馈的重心峰值是 2.29／4.33 cm，恢复时间 0.380／0.740 s。LQR 分别是 1.93／4.11 cm 和 0.348／0.732 s，踝角目标触限 9／38 个控制周期。后推恢复时间只差一个 8 ms 控制周期。
- 已讲完标量 QP 的绝对角度与单步变化量约束。当前最接近 LQR 原始指令的可行解是两个区间取交集后做 `np.clip`。最新一课要求另存 `03_lqr/run_rate_limited_lqr.py`，限制每 8 ms 目标最多改 0.15°，文件名前缀用 `ankle_lqr_rate_limit_`。截至交接只在临时代码中验证过，磁盘上尚无该脚本和对应 CSV。−20 N 下，原版最大单步变化 0.279°、最大重心偏移 4.11 cm、姿态恢复 0.732 s。限速版是 0.150°、4.43 cm、0.780 s。0.30°/步在这组工况未触限。
