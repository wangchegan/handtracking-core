# 已知边界与未完成项

本文件记录已定位但尚未修复的缺陷、未验证的假设与范围边界，用途限于判断某项数字是否可以引用。每条均附可复核的代码位置。执行成功与结果正确是两件事，下表多数条目处于两者之间。四类问题中，C1 与 C4 涉及内存与设备缓冲安全，其余为精度、性能与范围问题。

## 精度

| 编号 | 问题 | 代码位置 | 判定标准 |
|---|---|---|---|
| A1 | 真实精度未验收，`metric_valid=false`。历史 588 手根求解重投影 RMS 平均 124.784 px，收敛标记 0/588 | `runtime/perf_pipeline/geometry.py`、[实测数据](MEASUREMENTS.md) | 需真实标定与独立真值；执行成功率不可替代 |
| A2 | 右目投影误差 166–178 px，显著高于左目的 50–52 px。根因尚未定位；裁剪偏移、基线符号翻转、内参共用三种解释已排除 | `support/online_matching.py`、主编排的坐标恢复 | 同帧逐点、同手配对复核；修复前后分别记录左右目误差与有效点数 |
| A3 | 深度采样当前使用掌心聚合点；框中心方案尚未整体实施，代码、日志与注释之间存在不一致 | `runtime/run_hand_pipeline_perf.py` 的 `centers` / `depth_sample_source` / `bbox_centers` | 先确认采样合同；若变更需统一代码、日志与反投影定义 |
| A4 | 相机采用未标定的假设针孔模型（`fx=fy=600`、`cx=479.5`、`cy=269.5`、基线 0.06 m、无畸变），`stereo_geometry_valid=false` | `runtime/perf_pipeline/geometry.py` 的 `DEFAULT_CAMERA` | 完成标定并做极线误差检查，再讨论米制精度 |

## 性能

| 编号 | 问题 | 代码位置 | 判定标准 |
|---|---|---|---|
| B1 | 10 FPS 是项目自设的性能目标（用于探索该配置能达到的最高吞吐），不是外部验收合同。当前最高测得 9.815 FPS（无预览、三次 45 s 固定双手回放，均值 9.8148），平均完成间隔距 10 FPS 差约 1.9 ms。已执行的 600 秒长测针对旧四核基线（8.47 FPS），既非当前候选配置，也不构成稳定 10 FPS 的证据 | `runtime/run_hand_pipeline_perf.py` | 自设目标：三次完整工作量短测均 ≥10 FPS 后再做 600 s，且每 10 秒区间 ≥9.5 FPS |
| B2 | 四核 CPU 范围已验证；3.8 核硬配额未通过验证；历史 live 运行曾出现 4.082 核采样尖峰 | `tools/cpu4_launch.py`、`runtime/perf_pipeline/cpu_budget.py` | 若配额为需求，须确认系统实际生效并独立验证；原始采样应保留，不得裁剪超限值 |
| B3 | 持续双手 live 并开启预览时，长期资源与精度均未验证；此前的空手 live 运行不构成该项证据 | `runtime/perf_pipeline/preview.py` | 固定场景与持续双手分开测试，记录 FPS、处理延迟、源帧年龄、CPU、RSS、退出与重启 |
| B4 | 持续运行下的内存有界性未获证明：缺少长期 RSS 趋势证据 | `runtime/perf_pipeline/telemetry.py`、主编排的延迟数组 | 需长期 RSS 趋势与分项内存证据；短测或分箱改造均不足以判定无增长 |
| B5 | `--close-force-timeout` 注入面已备，仓库内没有对应测试 | `runtime/run_hand_pipeline_perf.py`、`sources/hbrt_engine_perf.cpp` | 补一条关闭超时用例，验证所有权保留与进程隔离行为 |

## 正确性与所有权

| 编号 | 问题 | 代码位置 | 判定标准 |
|---|---|---|---|
| C1 | `imax219_close()` 只持全局锁即调用 `cleanup_locked()` 释放 raw 缓冲，未取每相机缓冲锁；此时读线程可能仍在 `sp_vio_get_yuv`，两者之间存在 UAF 窗口，且 `close()` 仍返回 0。该文件属厂商桥接层既有实现，本仓库未作修改。当前处置为读线程 `join` 3 秒失败即不 `close`，属隔离而非修复 | `sources/imax219_bridge.c` 的 `imax219_close()` / `cleanup_locked()`；`runtime/run_hand_pipeline_perf.py` 的关闭路径 | 上游修复：`close()` 必须与读线程互斥且不得返回成功状态；本仓库侧补 close-while-reading 并发测试 |
| C2 | SDK 的输入清零、重复写入与整块输出复制三处仍待核查 | `sources/hbrt_engine_perf.cpp`、`model_adapters.py` | 在当前重叠配置下重新采样关键路径，修改前后验证布局、数值、DMA 所有权与完整负载收益 |
| C3 | 原生几何数值已验证，但未取得最高全链路吞吐；频率相关性未完成因果隔离 | `sources/geometry_native.cpp`、`runtime/perf_pipeline/native_geometry.py` | 固定输入与窗口做单因素对照，记录频率与主机负载；低 CPU 不能自动认定高吞吐 |
| C4 | 异常与超时均有测试覆盖，但无法保证每一种真实 DMA 故障均可安全恢复；模拟超时仅证明分支行为与所有权保留 | `runtime/perf_pipeline/admission.py`、`sources/hbrt_engine_perf.cpp` | 新故障保留日志、所有权与退出账；未确认设备停止时不释放仍在使用的缓存 |
| C5 | 三套几何求解器并存：`v1` 保留三处已修正的数学错误作为对照，`v2` 为当前实现，另有 C++ 版与参考实现。调用关系由 `--solver-impl` 选择，默认 `v2` | `runtime/perf_pipeline/geometry.py` 的 `solve_rigid_root` / `solve_rigid_root_v2` / `solve_rigid_root_ref` | 若需长期维护，应将 v1 移出主路径或明确标注为历史对照 |

## 范围边界

| 编号 | 说明 |
|---|---|
| D1 | 未融合世界 head pose；未实现完整碰撞检测与接触求解 |
| D2 | MobileHand / DStereo 为端侧代理方案，效果与离线原模型（HaMeR / Fast-FoundationStereo）不具可比性 |
| D3 | 浏览器端完整交互的视觉签收缺少独立记录；HTTP/JPEG 结构检查已完成（`tools/check_preview.py`） |
| D4 | CI 仅执行无需板卡且可复现的部分（`.github/workflows/ci.yml`）；通过状态不代表精度或板端可用性 |