# Biped-Scout · MuJoCo 双足控制练习

一个从单关节 P/PD 逐步做到全身控制（WBC）的仿真实验项目。代码、模型、实验数据和课程笔记可一起复盘。目前的闭环演示包含双足站立、踝关节推扰恢复和单脚抬起保持。

![Biped-Scout 仿真模型](assets/biped_scout.png)

## 学习顺序

| 阶段 | 实现与验证 |
| --- | --- |
| [01 P/PD 与站立](01_pd_control) | 单膝 P/PD 对比、六关节站立、双踝倾角和角速度反馈 |
| [02 模型辨识](02_model_identification) | 采集踝关节输入和状态，拟合两状态与四状态模型，用独立数据比较多步预测误差 |
| [03 LQR](03_lqr) | 求离散 Riccati 方程、接入闭环，对比原版和限幅限速版本 |
| [04 二次规划](04_quadratic_programming) | 在标量 QP 中加入踝角幅值与相邻指令变化约束 |
| [05 线性 MPC](05_mpc) | 从两步预测做到滚动优化，对拍 SLSQP 与 OSQP 求解结果 |
| [06 全身控制](06_whole_body_control) | 检查足端雅可比和动力学，将末端任务、支撑约束和执行器约束放入同一 QP，运行单脚抬起演示和五工况对比 |

[详细学习记录](docs/learning_journey.md) · [原文件与新文件对应表](docs/file_mapping.csv) · [原始实验数据](results/data)

## 快速运行

在仓库根目录使用 PowerShell 和 Python 3.11。下面用仓库内的虚拟环境安装冻结的实验依赖。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B 06_whole_body_control/check_baseline_regression.py
python -B 06_whole_body_control/run_foot_lift.py
```

基线预期输出 `BASELINE REGRESSION: PASS`。第二条实验命令打开 MuJoCo 观察左脚支撑与右脚抬起。运行 `python -B 06_whole_body_control/run_robustness_cases.py` 可以批测基线、质量失配、低摩擦、观测延迟和推扰，并生成逐组回放命令。

## 实验记录

- [25 步预测误差图](results/figures/ankle_25_step_model_error.png)对应四状态模型的独立验证。课程记录中，25 步预测的平均绝对误差约为倾角 0.091°、重心前后位置 0.044 cm。
- [踝反馈恢复对比](results/figures/ankle_rate_recovery_comparison.png)和原始 CSV 保留了站立推扰实验。LQR 限速版将每个 8 ms 控制周期的目标角变化限制在 0.15°。
- [WBC 五工况复跑记录](docs/wbc_experiment_results.md)展示了基线与四个压力工况的结果。跑完仿真与通过验收各有独立的输出字段。
