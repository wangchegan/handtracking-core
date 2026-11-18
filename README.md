# handtracking-core

RDK X5 上的双手姿态端侧推理管线：双目接入、三模型异构调度、C++/pybind11 推理接口、CPU 几何求解。

A CPU/BPU pipelined hand-pose inference runtime for the D-Robotics RDK X5 (Bayes-e NPU),
with stereo capture, asynchronous model engines, admission control and a CPU rigid-root solver.

> 本仓库只包含代码与测试。模型权重、真实双目帧、相机标定参数、预编译 `.so`、板端环境快照
> 均不随仓库分发，需自行准备（见下文「需要你自己准备的东西」）。

---

## 1. 它解决什么问题

一条完整双手帧要跑 **2 次 YOLO 检测 + 1 次双目深度 + 2 次手部姿态回归**，外加每手两次完整 MANO
前向和一次固定 3 次迭代的双目刚体根位姿求解。在 8 核 A55 上串行执行只有个位数 FPS，
本项目的目标是把这些调用**编排成流水线**，并把 CPU 侧开销压到不抢推理预算：

- 两路相机各自一个读取线程、每相机独立缓冲锁，取帧从严格串行变成真并行；
- 深度推理**每帧只做一次**，两手共享同一张整帧深度图，ROI 内按需局部解码；
- 检测等待窗口内提前准备并提交深度输入，让 CPU 预处理与 NPU 推理重叠；
- 三个模型各自一个异步引擎封装，提交与等待分离，等待期间释放 GIL；
- 有界准入 + 令牌记账，保证「缓冲只被持有者释放」，退出时 `pending=0`。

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
tests/                         31 项 unittest，无板卡无 SDK 可跑
tools/                         四核启动器、预览自检、安装校验
config/epipolar_prior.json     视差先验（示例值＝代码默认值，请换成你自己的标定）
docs/                          输出字段定义、实测数据、已知边界
```

## 3. 快速开始（不需要板卡）

测试用假引擎和自造数据，**不需要板卡、SDK、模型权重或预编译 `.so`**：

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

预期 **37 项**全部通过（约 8 秒）：原有回归集 31 项 + 回放包接口约定测试 6 项。
测试会在临时目录里自造 `anchors.npz` / `replay.npz`，并注入一个 `FakeEngine` 顶替厂商推理引擎；
其中 1 项依赖 OpenCV 编解码的用例在缺少 OpenCV 的精简环境会自动跳过。

没有真实素材也能跑回放——用合成包生成器造一个同结构的双目包（不含真实拍摄内容）：

```bash
python tools/make_synthetic_bundle.py --out /tmp/bundle_synthetic.npz --frames 16
python run_pipeline.py --source replay --replay-bundle /tmp/bundle_synthetic.npz
```

## 4. 在 RDK X5 上运行

需要板端已有的 Horizon DNN / VIO 系统库（`hb_dnn`、`hb_sys`、`sp_vio`、`sp_sys`）
与 aarch64 原生编译环境。三步：

**a. 编译原生库**（板端本地 g++，无交叉工具链）：

```bash
g++ -O2 -std=c++14 -fPIC -shared sources/hbrt_engine_perf.cpp \
    $(python3-config --includes) -I/usr/include/dnn -o native/hbrt_engine_perf$(python3-config --extension-suffix) -ldnn -lpthread
g++ -O3 -std=c++14 -fPIC -shared sources/geometry_native.cpp \
    $(python3-config --includes) -o native/geometry_native$(python3-config --extension-suffix)
gcc -O3 -Wall -Wextra -fPIC -shared sources/imax219_bridge.c -o native/libimax219_bridge.so -lspcdev -lm -lpthread
```

**b. 放置模型**（不随仓库分发）：`models/yolo/`、`models/depth/`、`models/hand/`、`models/mano/`，
文件名见 `runtime/perf_pipeline/model_adapters.py` 顶部注释。INT8 `.bin` 需与 `--march bayes-e` 匹配。

**c. 跑起来**：

```bash
python run_pipeline.py --source live --duration-seconds 30
python run_pipeline.py --source replay --replay-bundle data/bundle_twohand.npz --duration-seconds 30
```

四核预算 + 严格 `window=2` 的推荐启动方式见 `tools/cpu4_launch.py`。

## 5. 实测结果与边界

- 实测数据（吞吐、延迟、分阶段墙钟、588 手重投影误差）：[docs/MEASUREMENTS.md](docs/MEASUREMENTS.md)
- 已知边界与未完成项（含精度未验收、收敛标记、UAF 规避策略）：[docs/LIMITATIONS.md](docs/LIMITATIONS.md)

**必须说清楚的三件事**：

1. 这些数字来自**固定双手回放**，不是实时相机的长期运行；每次 45 秒、三次重复，只表征片段内重复性。
2. 相机是**未标定的假设针孔模型**（`fx=fy=600`、基线 0.06 m），所以 `metric_valid=false`，
   米制精度不成立；输出可用于相对姿态与可视化，不能当测量值用。
3. 588 个手结果的根求解重投影 RMS 平均 124.8 px，几乎全由右目贡献（左 50~52 px、右 166~178 px）；
   收敛标记 0/588 是因为 3 次迭代走不完单步限幅，不代表迭代发散。**链路跑通不等于精度达标。**

## 6. 需要你自己准备的东西

| 资产 | 说明 |
|---|---|
| YOLO 手部检测 INT8 bin | 自行训练并转换；本仓库只做推理与后处理 |
| 双目深度模型 INT8 bin | 默认 `dstereo` 后端；`--depth-backend lightstereo` 可切 |
| 手部姿态模型 INT8 bin | 输出 39 维参数（pose / shape / root / trans） |
| MANO 参数资产 | `mano_right.npz`、`mano_mapping.npz`。MANO 模型由 Max Planck 发布，**需自行取得授权**，本仓库不附带 |
| 相机标定 | 内外参、畸变、基线；`config/epipolar_prior.json` 的示例值不是任何真实相机的标定结果 |

## 7. 许可

本仓库自有代码以 MIT 许可发布，见 [LICENSE](LICENSE)。第三方组件与模型的许可见 [NOTICE](NOTICE)——
注意 MANO 与部分双目/立体模型**仅限非商业科研用途且禁止再分发**，本仓库不包含它们。
