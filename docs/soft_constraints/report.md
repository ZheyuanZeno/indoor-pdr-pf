# 地图软约束对比实验报告

2026-12-28。实验方案见 [protocol.md](protocol.md)，完整数字见 [summary.md](../../outputs/soft_constraints/summary.md)。

## 结论

**在这个系统里，加软约束没有让定位更准，推荐只用硬约束（PF-Hard）。**

1. 地图本身很有用：只加“不能穿墙”，平均误差就从 4.62 米降到 3.32 米，降低 28%。
2. 三种新的软约束，调到最合适的强度后，和 PF-Hard 的差别都在 0.02 米以内，分不出好坏。
3. 约束一旦加强就会变差：方向 +0.08 米，走廊中线 +0.34 米，前方可走距离 +0.76 米。
4. 原来的离墙距离软约束确实有害：误差增加 0.26 米（7.8%），8 个测试楼层里有 7 个变差。
5. 在新方法里，**方向软约束相对最好**：加强后变差最少，调好后与“前方可走距离”并列最低。但它没有带来可以证实的改善。

## 测了哪些方法

| 方法 | 思路 | 来源 |
|---|---|---|
| Distance | 离墙太近就降权（项目原有） | HuMoLiRe，Ghaoui 等，2023 |
| Direction | 沿走廊方向走更可能；路口和开阔处自动失效 | 小组讨论；相关思路见 Bao 和 Wong，2014 |
| Visibility | 前方可走距离越长的朝向越可能 | 简化自 Kaiser 等的 angular PDF，2011 |
| Centerline | 越靠近走廊中线越可能 | 参考 Harder 等按到路线图的距离加权，2022 |

三种新方法是调研后按“只需要平面图、能直接放进粒子滤波、彼此思路不同”选的。它们是按论文思路重新实现的简化版，不是原论文代码的复现。Kaiser 的论文只读到了摘要。

## 怎么测的

- **数据**：官方数据集全部 14 个楼层、1095 条轨迹，比原来的 8 条多得多。
- **调参和测试分开**：6 个楼层（384 条可用轨迹）只用来调参，另外 8 个楼层（576 条）只用来测试。
- **排除**：共 135 条，因为路标少于 3 个、步数少于 20，或路标落在地图可走区域外。排除时不看定位结果。
- **公平**：每种方法只有一个强度参数，粒子数、随机种子和 PDR 输入都相同。测试时每条轨迹重复 10 次。

## 测试结果

| 方法 | 平均误差 (m) | 比 PF-Hard | 95% 置信区间 | 2 米内命中率 | 变好的楼层 |
|---|---|---|---|---|---|
| Pure PDR | 4.62 | +1.30 | — | 23.6% | — |
| **PF-Hard** | **3.32** | 基线 | — | 42.5% | — |
| Distance（原版） | 3.58 | +0.26 | +0.14 到 +0.40 | 41.2% | 1/8 |
| Distance（调过） | 3.34 | +0.03 | −0.04 到 +0.11 | 42.4% | 2/8 |
| Direction（调过） | 3.30 | −0.01 | −0.06 到 +0.03 | 42.4% | 4/8 |
| Visibility（调过） | 3.30 | −0.01 | −0.07 到 +0.05 | 42.5% | 4/8 |
| Centerline（调过） | 3.31 | −0.00 | −0.05 到 +0.04 | 42.3% | 4/8 |
| Direction + Visibility | 3.33 | +0.01 | −0.06 到 +0.09 | 42.5% | 3/8 |
| Direction（强度 1） | 3.40 | +0.08 | +0.01 到 +0.16 | 41.9% | 2/8 |
| Visibility（强度 1） | 4.07 | +0.76 | +0.47 到 +1.07 | 37.4% | 0/8 |
| Centerline（强度 1） | 3.66 | +0.34 | +0.21 到 +0.47 | 38.9% | 1/8 |

![各方法与 PF-Hard 的差别](../../outputs/soft_constraints/differences.png)

置信区间跨过 0，就表示看不出差别。从区间看，这几种调好的软约束即使真有好处，也大约不超过 0.07 米。

逐条轨迹的 Wilcoxon 检验里，Distance（调过）和 Centerline（调过）也显著（Holm 校正后 p = 0.033 和 p < 0.001），但方向是**变差**：多数轨迹略微变差，幅度很小，平均值几乎不变。

**组合方法**：Direction + Visibility 在调参时比 PF-Hard 低 0.06 米，到测试时这个优势消失了（+0.01 米）。这说明调参时的好成绩只是挑选带来的运气，也说明分开调参和测试是必要的。

## 强度的影响

![强度与误差](../../outputs/soft_constraints/tuning.png)

四种约束的规律相同：强度越大误差越大，最优强度都接近 0。

## 为什么软约束没用

1. **它们管的方向不对。** 在直走廊里，PF-Hard 剩下的误差约 71% 是沿着走廊的（走多了或走少了），横向偏差的中位数只有 0.76 米。离墙距离、中线和方向主要约束横向，而横向已经被墙限制住了。
2. **人不按假设走路。** 约 28% 的真实路标离墙不到 0.8 米，会被离墙距离约束错误地降权。真实位置也常常比估计位置更偏离中线。
3. **误差会累积。** 软约束每走一步都乘一次。朝向类约束平均来说是有信息的（有 82% 的轨迹，Visibility 给真实位置的分数高于估计位置），但它不是每一步都对，反复相乘后滤波器会过于自信，可能锁定到错误的走廊。这一条是我们的解释，没有单独验证。

前两条的数字来自调参楼层，见 [diagnosis.json](../../outputs/soft_constraints/diagnosis.json)。

## 结论稳不稳

- 把朝向噪声降到原来的 1/2 和 1/4、把粒子数加到 3000，在调参楼层上重测：没有一种软约束有可以证实的改善。
- 朝向类约束另外试了归一化的写法，也没有变好。
- 换一套独立写的统计代码重算，各方法的差值一致；用新代码重跑一条旧轨迹，与之前公布的结果完全一致。

## 下一步该改什么

**改步长，比改软约束更值得。** 在调参楼层上，如果把每条轨迹的总步行距离修正到真实值，PF-Hard 的平均误差会从 2.80 米降到 2.13 米（约 24%）。这用到了真实答案，所以是理想情况，不是现在能达到的成绩。可以考虑的做法是让每个粒子自己估计步长比例，在转弯处由地图来校正。

## 局限

- 数据来自两个商场，结论不一定适用于办公楼等走廊更窄的场所。
- 每种思路只测了一种实现，不能排除更复杂的写法（例如平滑或回溯）会有用。
- 步长系数 0.48 是用 8 条样例轨迹调的，它们都在调参楼层里，不影响测试的公平性。
- 误差只在路标处计算，起点和初始朝向取自前两个路标。

## 怎么复现

```powershell
.venv\Scripts\python scripts\download_full_data.py
.venv\Scripts\python scripts\prepare_full_data.py
.venv\Scripts\python scripts\compare_soft_constraints.py test --methods configs\soft_constraints\test.json --name test --workers 8
.venv\Scripts\python scripts\analyze_soft_constraints.py
.venv\Scripts\python scripts\diagnose_soft_constraints.py
```

正式测试约需 20 分钟，下载约 2.2 GB。`analyze_soft_constraints.py` 还需要三轮调参的结果，用同一个脚本的 `tune` 模式和 `configs/soft_constraints/tune_*.json` 生成，`--name` 与文件名相同。

## 参考文献

- M. A. Ghaoui, B. Vincke, R. Reynaud. [Human Motion Likelihood Representation Map-Aided PDR Particle Filter](https://doi.org/10.1109/JSEN.2022.3222639). IEEE Sensors Journal, 2023.
- S. Kaiser, M. Khider, P. Robertson. [A Maps-Based Angular PDF for Navigation Systems in Indoor and Outdoor Environments](https://elib.dlr.de/70011/). IPIN, 2011.
- H. Bao, W.-C. Wong. [A Novel Map-Based Dead-Reckoning Algorithm for Indoor Localization](https://mdpi.com/2224-2708/3/1/44). J. Sens. Actuator Netw., 2014.
- D. Harder, H. Shoushtari, H. Sternberg. [Real-Time Map Matching with a Backtracking Particle Filter Using Geospatial Analysis](https://www.mdpi.com/1424-8220/22/9/3289). Sensors, 2022.
