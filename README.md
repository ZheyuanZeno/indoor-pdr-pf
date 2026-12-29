# 离线地图约束 PDR 粒子滤波室内定位

用手机的加速度计和陀螺仪推算行人轨迹（PDR），再用商场平面图里的墙体约束，通过粒子滤波修正累计漂移。

## 结果

8 条真实轨迹、42 个路标，粒子滤波每条运行 10 次取平均：

| 方法 | 平均误差 (m) | 中位误差 (m) | P95 (m) | 每条轨迹穿墙次数 |
|---|---|---|---|---|
| Pure PDR | 3.06 | 2.91 | 5.89 | 2.12 |
| PF-Hard | 2.41 | 1.73 | 6.18 | 0 |
| PF-Hard+Soft | 2.54 | 1.77 | 6.44 | 0 |

![轨迹对比示例](docs/trajectory_example.png)

全部结果：[每条轨迹的误差](outputs/summary.md)、[详细指标](outputs/metrics.csv)、[17 张图](outputs/figures)。

## 软约束对比实验

用官方数据集全部 14 个楼层重新检验了软约束，另外测了方向、前方可走距离和走廊中线三种。在 576 条测试轨迹上，没有一种比 PF-Hard 有可以证实的改善，原来的离墙距离软约束会让误差增加 0.26 米。详见[实验报告](docs/soft_constraints/report.md)。

## 环境配置

需要 Python 3.12（在 3.12.10、Windows 11 上测试过）。在本文件夹打开 PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
```

`requirements-lock.txt` 是得到上述结果的确切版本，`requirements.txt` 只列最低版本。

## 怎么运行

先下载样例数据（约 11 MB，仓库里不含数据），再运行实验：

```powershell
.venv\Scripts\python scripts\download_data.py
.venv\Scripts\python scripts\run_experiment.py
```

运行测试：

```powershell
.venv\Scripts\python -m pytest
```

只跑一条轨迹时，加 `--trace <轨迹.txt> --floor-dir <楼层文件夹>`。参数都在 `configs/default.yaml`。

## 输出（`outputs/`）

| 文件 | 内容 |
|---|---|
| `summary.md` | 三种方法的误差汇总 |
| `metrics.csv` | 每条轨迹、每种方法的全部指标 |
| `figures/error_cdf.png` | 误差累计分布图 |
| `figures/<轨迹>_trajectories.png` | 三种方法与真值路标的轨迹对比 |
| `figures/<轨迹>_map.png` | 地图、软约束热力图与路标的对齐检查 |
| `results/*.npz` | 粒子滤波原始结果（第一个随机种子），不上传，运行后生成 |

对比的三种方法：**Pure PDR**（不用地图）、**PF-Hard**（粒子不能穿墙）、**PF-Hard+Soft**（再加上离墙越近权重越低）。

## 代码结构

| 模块 | 位置 | 作用 |
|---|---|---|
| A 数据与地图 | `src/map_data/` | 解析轨迹、统一到 50 Hz；由平面图生成墙体和离墙距离场 |
| A 评估 | `src/evaluation/` | 误差指标与画图 |
| B PDR | `src/pdr/` | 姿态解算、检步、步长、开环轨迹 |
| C 粒子滤波 | `src/pf/` | 运动模型、重采样、地图约束、粒子全灭恢复 |
| 软约束实验 | `src/map_data/soft_constraints.py`、`scripts/*_soft_constraints.py` | 四种软约束、调参与测试、统计和画图 |

## 需要知道的几点

- 误差在真值路标处计算，不含第一个路标，因为它用作起点。
- 初始航向取自前两个路标的连线（接口约定），其余路标只用于评估。
- 步长系数 `weinberg_gain = 0.48` 是参照这 8 条轨迹的总路程调的，不是在独立数据上标定的，因此误差会略偏乐观。
- 商铺内部视为不可通行，所以这套地图只适合走廊里的轨迹。
- `survival_flag = False` 表示粒子曾全部失效，重试也没救回来，只能重新撒点。

## 数据与参考

- 数据：[Indoor Location Competition 2.0 样例](https://github.com/location-competition/indoor-location-competition-20)（MIT），取 site1/F1 与 site2/F3 各 4 条轨迹。
- 思路参考：HuMoLiRe（Ghaoui 等，IEEE Sensors Journal, 2023，doi:10.1109/JSEN.2022.3222639，CC BY 4.0）与 [Realtime-PDR](https://github.com/Yuyyyuuu/Realtime-PDR)。代码为重新编写。
