# handtracking-core

[![tests](https://github.com/wangchegan/handtracking-core/actions/workflows/ci.yml/badge.svg)](https://github.com/wangchegan/handtracking-core/actions/workflows/ci.yml)

> **它是什么**：在 RDK X5（地平线 Bayes-e NPU）上跑通的双手姿态端侧管线——双目接入、三模型异构调度、C++/pybind11 推理接口、CPU 几何根求解。
> **一条命令**：`python -m unittest discover -s tests -v`——53 项测试，不需要板卡、模型权重或厂商 SDK。
> **预期**：`OK`，约 8 秒。另可跑 DFL 后处理微基准：`python -m runtime.perf_pipeline.yolo_post`。

RDK X5 上的双手姿态端侧推理管线：双目接入、三模型异构调度、C++/pybind11 推理接口、CPU 几何求解。

A CPU/BPU pipelined hand-pose inference runtime for the D-Robotics RDK X5 (Bayes-e NPU),
with stereo capture, asynchronous model engines, admission control and a CPU rigid-root solver.

> 仓库仅包含代码与测试。模型权重、真实双目帧、相机标定参数、预编译 `.so` 与板端环境快照均不随仓库分发，需自行准备。

## 1. 单帧负载与瓶颈

一帧完整双手输入包含五次 NPU 推理调用：两次 YOLO 检测、一次双目深度、两次手部姿态回归；此外每手还有两次完整 MANO 前向，以及一次固定三次迭代的双目刚体根位姿求解。上述调用在 8 核 Cortex-A55 上串行执行时，吞吐仅为个位数 FPS。瓶颈不在 NPU 算力，而在调用等待与 CPU 侧处理。下面五项改造针对同一目标，即令可重叠的调用重叠执行：

- 两路相机各配独立读取线程与每相机独立缓冲锁，取帧由严格串行改为并行；
- 深度推理每帧仅执行一次，两手共享同一幅整帧深度图，ROI 内按需局部解码；
- 在检测等待窗口内提前准备并提交深度输入，使 CPU 预处理与 NPU 推理重叠；
- 三个模型各自封装为异步引擎，提交与等待分离，等待期间释放 GIL；
- 采用有界准入与令牌记账，缓冲仅由持有者释放，退出时 `pending=0`。

## 2. 目录结构

```
runtime/
  run_hand_pipeline_perf.py    主编排：线程、准入、调用合同、指标落盘
  perf_pipeline/
    admission.py               有界帧门 + 引擎令牌记账（所有权 / 重复完成 / 首因保留）
    cpu_budget.py              cgroup CPU 预算采样（缺样本返回原因而不是数字）
    geometry.py                双目刚体根位姿求解：v1 / v2 / 参考实现三份并存
    native_geometry.py         几何计算的 C++ 后端适配
    model_adapters.py          三个模型的输入打包与输出反量化（含 int8 平面打包）
    mano_cpu.py                NumPy 版 MANO 前向（LBS + 关节回归）
    preview.py                 网页预览：容量 1 的最新帧槽、脱离流水线存储
    telemetry.py               半开窗口计数、分位数分辨率、溢出标记
    yolo_post.py               DFL / NMS 解码（纯 NumPy，附微基准）
    preview.html               前端画布
  run_pipeline.py              带默认参数的入口包装
sources/
  imax219_bridge.c             双路 IMX219 采集桥（厂商 VIO/ISP 通路，ctypes 加载）
  hbrt_engine_perf.cpp         pybind11 异步推理引擎（令牌、隔离、GIL 释放）
  geometry_native.cpp          几何热点的 C++ 实现
support/
  capture_calib_frames.py      双目取帧 / 录包 / 网页预览
  run_yolo_headsplit_live.py   YOLO head-split 现场跑测与后处理验证
  online_matching.py           左右目在线匹配 + 因果跟踪 + 视差先验
  roi_center_depth.py          ROI 中心深度采样
tests/                         53 项 unittest（31 项回归 + 6 项回放包契约 + 16 项 DFL/NMS 解码），无板卡无 SDK 可跑
tools/                         四核启动器、预览自检、安装校验
config/epipolar_prior.json     视差先验（示例值＝代码默认值，请换成你自己的标定）
docs/                          输出字段定义、实测数据、已知边界
```

## 3. 快速开始（不需要板卡）

本节步骤不需要板卡、SDK、模型权重或预编译 `.so`。测试内置假引擎与自造数据：

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

预期 53 项全部通过，耗时约 8 秒：其中 31 项为原有回归集，6 项为回放包字段契约，16 项为 `runtime/perf_pipeline/yolo_post.py` 的 DFL/NMS 解码测试。测试在临时目录内生成 `anchors.npz` 与 `replay.npz`，并以 `FakeEngine` 替代厂商推理引擎。1 项测试依赖 OpenCV 编解码，在未安装 OpenCV 的环境中跳过。

在无真实素材的条件下，回放通路仍可验证。生成器可构造结构一致的双目数据包，画面为几何占位内容，不含真实拍摄图像：

```bash
python tools/make_synthetic_bundle.py --out /tmp/bundle_synthetic.npz --frames 16
python run_pipeline.py --source replay --replay-bundle /tmp/bundle_synthetic.npz
```

DFL 后处理微基准，对比「全量 anchor 做 softmax」与「只算过阈值的候选」：

```bash
python -m runtime.perf_pipeline.yolo_post
```

参考输出（本机 CPU / numpy 1.26）：8400 anchor 全量约 4 ms，仅候选约 0.26 ms，相差约 15 倍。板端 Cortex-A55 上对应的是 37.8 ms → 0.5\~1.4 ms。平台不同，可复现的是倍差而不是绝对值。

## 4. 在 RDK X5 上运行

板端需具备 Horizon DNN / VIO 运行库（`hb_dnn`、`hb_sys`、`sp_vio`、`sp_sys`）与 aarch64 原生编译环境。共三步。

a. 编译原生库（板端本地 g++，无交叉工具链）：

```bash
g++ -O2 -std=c++14 -fPIC -shared sources/hbrt_engine_perf.cpp \
    $(python3-config --includes) -I/usr/include/dnn -o native/hbrt_engine_perf$(python3-config --extension-suffix) -ldnn -lpthread
g++ -O3 -std=c++14 -fPIC -shared sources/geometry_native.cpp \
    $(python3-config --includes) -o native/geometry_native$(python3-config --extension-suffix)
gcc -O3 -Wall -Wextra -fPIC -shared sources/imax219_bridge.c -o native/libimax219_bridge.so -lspcdev -lm -lpthread
```

b. 放置模型（不随仓库分发）：`models/yolo/`、`models/depth/`、`models/hand/`、`models/mano/`，文件名见 `runtime/perf_pipeline/model_adapters.py` 顶部注释。INT8 `.bin` 的转换目标须为 `bayes-e`（X5 的 BPU 架构）；与板端运行库不匹配时将在加载阶段失败。

c. 运行：

```bash
python run_pipeline.py --source live --duration-seconds 30
python run_pipeline.py --source replay --replay-bundle data/bundle_twohand.npz --duration-seconds 30
```

四核预算加严格 `window=2` 的推荐启动方式见 `tools/cpu4_launch.py`。

## 5. 实测结果与边界

- 实测数据（吞吐、延迟、分阶段墙钟、588 手重投影误差）：[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md)
- 已知边界与未完成项（含精度未验收、收敛标记、UAF 规避策略）：[docs/LIMITATIONS.md](docs/LIMITATIONS.md)

以下说明上述数字的适用范围。

1. 数据来自固定双手回放，非实时相机的长时间运行。单次 45 秒、重复三次，仅表征片段内的重复性。
2. 相机采用未标定的假设针孔模型（`fx=fy=600`、基线 0.06 m），`metric_valid=false`，米制精度不成立。输出可用于相对姿态与可视化，不可作为测量值。
3. 588 个手结果的根求解重投影 RMS 平均 124.8 px，误差主要来自右目（左 50~52 px，右 166~178 px）。收敛标记 0/588 并非迭代发散，而是末步范数判据在 124 px 量级残差下不具备可达性。

## 6. 需自行准备的资产

| 资产 | 说明 |
|---|---|
| YOLO 手部检测 INT8 bin | 自行训练并转换；本仓库只做推理与后处理 |
| 双目深度模型 INT8 bin | 默认 `dstereo` 后端；`--depth-backend lightstereo` 可切换 |
| 手部姿态模型 INT8 bin | 输出 39 维参数（pose / shape / root / trans） |
| MANO 参数资产 | `mano_right.npz`、`mano_mapping.npz`。MANO 模型由 Max Planck 发布，须自行取得授权，本仓库不附带 |
| 相机标定 | 内外参、畸变、基线；`config/epipolar_prior.json` 的示例值不是任何真实相机的标定结果 |

## 7. 许可

自有代码以 MIT 许可发布，见 [LICENSE](LICENSE)。第三方组件与模型另有条款，见 [NOTICE](NOTICE)：MANO 与部分双目模型仅限非商业科研用途且禁止再分发，故不随仓库分发。