# 二维 LiDAR 连续轨迹重建与运动畸变补偿

A 组使用解析轨迹与静态几何生成单帧样例和多帧仿真数据，B 组从低频节点重建位姿，C 组将逐束回波统一到各帧中点的雷达坐标系。小车位置、航向和障碍物参数见 `robot_model.py` 与 `room_scene.py`。

## 模型和参数

- `robot_model.py` 提供世界系下的连续位姿 `robot_pose(t) = [x, y, theta]` 及一、二阶解析导数。仿真使用 `0–12 s`，航向逆时针为正，保留连续角度。小车由解析位姿描述。
- `room_scene.py` 定义 `14 m × 12 m` 的房间，包含外墙、矩形、L 形障碍物、圆形障碍物与隔断。障碍物静止，雷达原点和正向与小车坐标系一致。
- 样帧沿用旧实验的第一帧起点 `2.13 s`、`0.18 s` 扫描时长和 `360` 束设置。测距上限 `20 m` 取自房间模型的 `raycast` 默认值。每束使用对应时刻的解析位姿，取前方最近可见交点，采用理想无噪声测距。

## 单帧接口

用帧序号 `frame_id` 和束序号 `beam_id` 标识回波，两者均从 0 开始。第 `j` 束的时间为 `t_start_s + scan_duration_s * j / 360`，局部方位角为 `2πj / 360`。因此间隔为 `0.0005 s`，最后一束在扫描结束前 `0.0005 s` 发射。参考时刻取扫描窗口中点。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `frame_id` | 标量 | 帧序号，默认样例为 0 |
| `t_start_s`, `scan_duration_s`, `t_ref_s` | 标量 | 起扫、扫描时长、参考时刻，单位 s |
| `beam_id` | `(360,)` | 帧内束号 |
| `t_beam_s`, `azimuth_rad`, `range_m` | `(360,)` | 逐束时间 s、局部方位角 rad、最近交点距离 m |
| `q_lidar` | `(360, 2)` | 逐束时刻的局部雷达坐标，单位 m |
| `q_world` | `(360, 2)` | 真实障碍物交点的世界坐标，单位 m |
| `q_ref_truth` | `(360, 2)` | `q_world` 用帧中真值位姿逆变换所得，单位 m |

C 组可用 `t_beam_s`、`q_lidar`、`t_ref_s` 和低频位姿做补偿。`q_world` 与 `q_ref_truth` 用于交叉验收和计算误差。

## 生成与验收

在本目录运行，需要 NumPy 和 Matplotlib（房间模型导入绘图模块）。

```powershell
python make_sample_scan.py
python check_scan_walls.py
```

样例保存在 `data/sample_scan.npz`。验收脚本用二元线性方程组独立求射线与线段的交点，用圆心投影和勾股关系求圆形交点，再选最近回波，同时复核时刻、回波编号和参考帧坐标。默认几何容差为 `1e-9 m`。

手算例可从 `(4, 3) m` 沿世界 `+x` 方向发射。第一个交点是隔断上的 `(9.5, 3) m`，距离 `9.5 − 4 = 5.5 m`。另两个算例分别验证外墙和圆形障碍物回波。

## 多帧联合仿真

```powershell
python run_joint_simulation.py
```

联合仿真结束后默认生成帧号 `6` 的房间坐标系对照图。可以用 `python plot_joint_scan.py --frame 0` 单独查看其他帧。

从 `2.13 s` 到 `9.63 s` 每隔 `0.5 s` 启动一帧，每帧扫描 `0.18 s`，共生成 `16 × 360 = 5760` 个点。每束射线在自己的发射时刻获得位置和方向；把一帧内这些瞬时雷达坐标直接拼在一起，即得到原始畸变点云 `q_lidar`。解析真值 `q_ref_truth` 则将同一批世界交点统一变换到扫描窗口中点的雷达坐标系。结果为二维点云，每个点有两个坐标分量。

文件保存在 `data/experiment/`，NPZ 可用 `np.load(path)` 读取，索引从 0 开始。

| 文件 | 数据与用途 |
| --- | --- |
| `lidar_scans.npz` | 16 帧观测。`frame_id`、`t_start_s`、`t_ref_s` 为 `(16,)`，公共 `beam_id`、`azimuth_rad` 为 `(360,)`，`scan_duration_s` 为标量。`t_beam_s`、`range_m` 为 `(16,360)`，`q_lidar` 为 `(16,360,2)`。保持单帧接口的时间、角度与长度单位。 |
| `pose_samples.npz` | B 组的插值输入。16 Hz 母网格 `times_s` 形状 `(193,)`，`pose_clean` 形状 `(193,3)`，24 组 `pose_noisy` 形状 `(24,193,3)`。每个位姿为 `[x (m), y (m), theta (rad)]`，`trial_seed` 保存每次试验的随机种子。 |
| `ground_truth.npz` | 与观测用 `(frame_id, beam_id)` 对齐。`q_world`、`q_ref_truth` 为 `(16,360,2)`；`pose_at_beam` 为 `(16,360,3)`，`pose_at_ref` 为 `(16,3)`。此外保存 200 Hz 的 `times_s`、`pose` 及解析导数 `pose_d1`、`pose_d2`，速度和加速度的单位分别为 m/s、rad/s 和 m/s²、rad/s²。 |
| `settings.json`、`checks.json` | 扫描及噪声设置、独立射线交点复算、真值坐标闭环、静止对照及未补偿点云 RMSE。 |
| `raw_distortion_frame_06.svg` | 帧号 6 的点云叠加到 `room_scene.py` 的房间地图上。真值点直接使用 `q_world`，未补偿点用同一个帧中位姿作刚体变换后显示，保留帧内畸变。 |

### 选取位姿频率与噪声工况

采样率 `2、4、8、16 Hz` 相对 16 Hz 母网格的取点步长依次为 `8、4、2、1`。例如，下面取第 0 组含噪位姿的 4 Hz 节点，换用 `pose_clean` 可做无噪声实验。

```python
import numpy as np

with np.load("data/experiment/pose_samples.npz") as data:
    stride = int(data["sample_rate_hz"]) // 4
    knot_times = data["times_s"][::stride]
    knots = data["pose_noisy"][0, ::stride, :]
```

位姿噪声沿用原实验设定，`x、y` 各加标准差 `0.015 m` 的独立零均值高斯噪声，航向添加标准差 `0.3°` 的噪声并换算成 rad。每个种子先生成一份 16 Hz 含噪位姿，不同采样率共享同批噪声中的公共节点。雷达测距保持理想值，以分离位姿观测误差和运动畸变。

`checks.json` 中的未补偿点云 RMSE 按同一束回波的 `q_lidar` 与 `q_ref_truth` 的二维欧氏距离计算。静止对照把扫描全过程固定在首帧起点位姿，再比较这两个字段。真值闭环则使用逐束解析位姿将原始点变换到世界，再变换到帧中坐标，与同束交点的 `q_ref_truth` 比较。

## B 组位姿插值

`pose_interpolation.py` 提供分段线性（`linear`）、局部四点 Lagrange（`lagrange`）、自然样条（`natural`）和夹持样条（`clamped`）。两种样条共用追赶法。`fit_pose_interpolator(times_s, poses, method)` 返回 `pose_at(t_query)`，输入标量或数组，输出形状为 `t_query.shape + (3,)`，末维是 `[x (m), y (m), theta (rad)]`。可查询首末节点之间的时刻，包含端点。夹持默认用两端各至多四个样本估计斜率，可通过 `endpoint_derivatives` 传入 `(2, 3)` 的起止一阶导数。

在工程目录运行以下命令做数值自测、导出位姿和复算报告数据。

```powershell
python -m unittest -v test_pose_interpolation
python run_pose_interpolation.py export --method natural --rate 4
python run_pose_interpolation.py evaluate
```

`export` 输出 `data/interpolation/estimated_poses.npz`，包含与原扫描对齐的 `frame_id`、`beam_id`、`t_beam_s`、`t_ref_s`，以及估计的 `pose_at_beam` `(16,360,3)`、`pose_at_ref` `(16,3)`。输出还记录方法、采样率和试验编号，含噪工况保存 `trial_seed`。采样率可取 2、4、8、16 Hz，传入 `--trial 0` 可选第 0 组含噪数据，缺省使用干净样本。

`evaluate` 输出 `data/interpolation/pose_errors.csv`。`full` 和 `beam` 分别表示 200 Hz 全轨迹和逐束真值查询。`trial_id=-1` 表示无噪声。4 Hz 和 8 Hz 的含噪对照使用同一对试验种子。夹持样条的 `estimated` 斜率来自低频节点，`analytic` 斜率只用于无噪参考对照。位置和航向误差分别使用 m 和 rad。

报告的扩展对比使用全部 24 个种子和 4 档采样率。`python build_pose_comparison.py` 生成 `data/interpolation/pose_errors_noisy_24.csv` 的 384 条逐种子记录，以及 `report/pose_error_comparison.pdf`。

## C 组运动畸变补偿与集成

`deskew.py` 对每束原始点执行局部系到世界系、再到帧中雷达系的变换。`run_deskew.py` 复用 B 的 `select_knots` 和 `fit_pose_interpolator`，用同一个预测器查询逐束和帧中位姿。输出包含未补偿、线性、局部三次 Lagrange、自然三次样条和真值位姿闭环五组点云，均按原来的帧号和束号配对。

### 环境与复跑

当前项目由 Python 3.14、NumPy 和 Matplotlib 组成，依赖版本锁定在 `uv.lock`。从工程根目录运行以下命令。

```bash
uv sync --locked
uv run --locked python make_sample_scan.py
uv run --locked python check_scan_walls.py
uv run --locked python run_joint_simulation.py
uv run --locked python -m unittest -v test_pose_interpolation test_deskew
```

Git 忽略 `*.npz`，因此新克隆的仓库需要生成 A 的输入。若默认输入目录中的三个 NPZ 全部缺失，直接执行 C 的命令也可自动在本次输出目录的 `inputs/` 下完整生成它们。若部分输入缺失，或指定了不完整的 `--data-dir`，程序会列出缺失项及完整重建命令。提交数据包时请把生成的 NPZ 一并打包。

```bash
uv run --locked python run_deskew.py --suite smoke --out results/c/smoke
uv run --locked python run_deskew.py --suite core --out results/c/core
uv run --locked python run_deskew.py --suite full --out results/c/full
uv run --locked python run_deskew.py --suite core --rate 8 --trial 0 --frame 6 --out results/c/noisy
```

三档范围均执行 E0 手算、静止和真值闭环检查，以及 E4 点云误差统计。默认配置来自 `configs/default.json`。

| 范围 | 默认工况 | 有效回波数 | CSV 数据行数 |
| --- | --- | ---: | ---: |
| `smoke` | 4 Hz，无噪声，帧号 10 | 360 | 10 |
| `core`（默认） | 4 Hz，无噪声，全部 16 帧 | 5760 | 85 |
| `full` | 2、4、8、16 Hz，无噪声，全部 16 帧 | 每工况 5760 | 340 |

`--config` 可替换配置。`--frame` 改变出图帧号，在 `smoke` 下同时限制计算帧。`--rate` 覆盖 `smoke/core` 的采样率。`--trial 0` 至 `--trial 23` 选用 A 已生成的含噪节点，各方法和采样率共用对应种子。显式传入含噪试验、且省略 `--out` 时，输出放在例如 `results/c/core_trial_00/`。上述范围仅指 C 的几何验收和点云实验，使用当前固定的 0～12 s 轨迹。

### 结果与绘图

默认 `core` 的结果目录包含以下文件。

```text
results/c/core/
├── manifest.json
├── checks.json
├── metrics.csv
└── clean_04hz/
    ├── clouds.npz
    └── overlay_frame_10.pdf
```

- `clouds.npz` 保留 `frame_id (F,)`、`beam_id (J,)`、`t_beam_s (F,J)`、`t_ref_s (F,)` 及布尔掩码 `valid (F,J)`。`q_raw`、`q_linear`、`q_lagrange`、`q_natural`、`q_truth_pose`、`q_ref_truth` 都是 `(F,J,2)`，坐标单位为 m。
- `metrics.csv` 每方法、每帧和全场景分别一行。RMSE、最大点误差和 P95 使用 m，改善率以百分数保存，允许负值。全场景统计合并所有有效点后计算。原始 RMSE 接近零时改善率为 `NA`。
- `checks.json` 保存 E0 的最大欧氏距离误差，验收阈值为 `1e-10 m`。`manifest.json` 保存配置、输入路径及哈希、代码版本信息、软件版本和输出索引。复跑同一目录会覆盖本次结果文件。

D 组可直接调用 `from run_deskew import run_case, score_cloud`。`run_case(scans, samples, truth, rate_hz=4, trial=None)` 接受 A 的三个 NPZ 对应的数据映射，返回与 `clouds.npz` 一致的字典。`score_cloud(est, truth, valid)` 返回有效点数、RMSE、最大距离和 P95。

仅凭保存的点云也能生成论文图。以下命令生成合并报告需要的帧号 10 图件。

```bash
uv run --locked python plot_deskew.py --clouds results/c/core/clean_04hz/clouds.npz --frame 10 --output report/deskew_frame_10.pdf
```

更多接口、数学公式和验收标准见 [C 部分开发计划](docs/C部分开发计划.md)。实际复跑结果与交接清单见 [C 部分开发与验证记录](docs/C部分开发与验证记录.md)。

## 课程设计报告

`report/design_report_a.tex` 依次引入 A、B、C 的正文，`report/design_report_a.pdf` 为合并版。若要重新生成图件和编译报告，从工程目录使用以下命令。

```powershell
python plot_joint_scan.py --frame 6 --output data/experiment/raw_distortion_frame_06.pdf
python run_pose_interpolation.py evaluate
python build_pose_comparison.py
python run_deskew.py --suite core --out results/c/core
python plot_deskew.py --clouds results/c/core/clean_04hz/clouds.npz --frame 10 --output report/deskew_frame_10.pdf
Set-Location report
xelatex design_report_a.tex
xelatex design_report_a.tex
```

macOS / Linux 进入报告目录可用 `cd report`，安装了 XeLaTeX 时执行同样的两条编译命令。装有 Tectonic 的环境也可以在报告目录执行 `tectonic design_report_a.tex`，由其自动处理交叉引用。
