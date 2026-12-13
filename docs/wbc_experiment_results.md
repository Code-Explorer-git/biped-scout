# WBC 五工况复跑记录

使用 Python 3.11.9、MuJoCo 4.0.1 和 OSQP 1.1.3。运行命令为：

~~~powershell
python -B 06_whole_body_control/run_robustness_cases.py
~~~

| 工况 | 验收 | 停止原因 | 结束时间 | 末时刻右脚高度变化 | 保持拍数 |
| --- | --- | --- | ---: | ---: | ---: |
| 基线 | PASS | completed | 5.000 s | 3.89 cm | 125/125 |
| 躯干质量失配 +50% | FAIL | completed | 5.000 s | 3.39 cm | 0/125 |
| 低摩擦 | FAIL | completed | 5.000 s | 3.89 cm | 125/125 |
| 观测延迟 80 ms | FAIL | lost_left_support | 1.648 s | 2.15 cm | 0/125 |
| −10 N 推扰 | FAIL | lost_left_support | 3.360 s | 7.00 cm | 0/125 |

基线峰值俯仰角 0.231°，左脚峰值滑移 0.077 mm。低摩擦工况抬脚保持通过，整体仍受左足滑移验收项限制。高度列为停止时刻相对起点的变化，保持列才反映目标高度区间内的保持情况。复跑会打印每个工况的可视化命令。
