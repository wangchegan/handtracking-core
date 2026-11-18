# 已知边界与未完成项

本文件集中记录当前实现的**已知问题**，包括已经定位但未修复的缺陷、未验证的假设和范围边界。
记录这些不是自我否定，而是让使用者知道哪些数字可以信、哪些不能。

约定：**执行成功不等于结果正确**。下文每一条都给出可复核的代码位置。

## 精度

| 编号 | 问题 | 代码位置 | 判定标准 |
|---|---|---|---|
| A1 | 真实精度未验收，`metric_valid=false`。历史 588 手根求解重投影 RMS 平均 124.784 px，收敛标记 0/588 | `runtime/perf_pipeline/geometry.py`、[实测数据](MEASUREMENTS.md) | 需要真实标定 + 独立真值，不能用执行成功率替代 |
| A2 | 右目投影误差约 166–178 px，明显高于左目约 50–52 px；根因未确认（已排除裁剪偏移、基线符号翻转、内参共用三种解释） | `support/online_matching.py`、主编排的坐标恢复 | 同帧逐点、同手配对复核；修复前后分别记录左右目误差与有效点数 |
| A3 | 深度实际使用**掌心聚合点**；bbox 中心方向尚未整体实施，附近注释与实际使用存在差异 | `runtime/run_hand_pipeline_perf.py` 的 `centers` / `depth_sample_source` / `bbox_centers` | 先确认采样合同；若变更需统一代码、日志与反投影定义 |
| A4 | 相机是未标定的假设针孔模型（`fx=fy=600`、`cx=479.5`、`cy=269.5`、基线 0.06 m、无畸变），`stereo_geometry_valid=false` | `runtime/perf_pipeline/geometry.py` 的 `DEFAULT_CAMERA` | 完成标定并做极线误差检查，再谈米制精度 |

## 性能

| 编号 | 问题 | 代码位置 | 判定标准 |
|---|---|---|---|
| B1 | 稳定 10 FPS 未达标：无预览三次 45 s 均值约 9.81 FPS；600 秒达标长测跑的是旧基线（8.47 FPS），不是当前候选 | `runtime/run_hand_pipeline_perf.py` | 三次完整工作量短测均 ≥10 FPS 后再做 600 s，且每 10 秒区间 ≥9.5 FPS |
| B2 | 四核 CPU 范围已验证；3.8 核硬配额未验证通过；历史 live 曾有 4.082 核采样尖峰 | `tools/cpu4_launch.py`、`runtime/perf_pipeline/cpu_budget.py` | 配额若为需求，需确认系统实际生效并独立验证；保留原始采样，不裁剪超限值 |
| B3 | 持续双手 live + 开启预览的长期资源与精度未完成；历史空手 live 不能替代 | `runtime/perf_pipeline/preview.py` | 固定场景与持续双手分开测试，记录 FPS、处理延迟、源帧年龄、CPU、RSS、退出与重启 |
| B4 | 统计与样本数组的**无限期**内存有界性未证明 | `runtime/perf_pipeline/telemetry.py`、主编排的延迟数组 | 长期 RSS 趋势与分项内存证据；不能只凭短测或分箱改造宣布无增长 |
| B5 | `--close-force-timeout` 注入面已备，但仓库内没有对应测试 | `runtime/run_hand_pipeline_perf.py`、`sources/hbrt_engine_perf.cpp` | 补一条「关闭超时」用例，验证所有权保留与进程隔离行为 |

## 正确性与所有权

| 编号 | 问题 | 代码位置 | 判定标准 |
|---|---|---|---|
| C1 | 采集桥 `close()` 只持全局锁就释放 raw 缓冲，不持每相机缓冲锁；与读线程取帧存在 UAF 窗口，且 `close()` 仍返回 0。**这是厂商桥接层既有缺陷，未在本仓库修复**；当前规避策略是读线程 `join` 3 秒失败即不 `close`，把问题隔离而不是修好 | `sources/imax219_bridge.c` 的 `imax219_close()` / `cleanup_locked()`；`runtime/run_hand_pipeline_perf.py` 的关闭路径 | 上游修复：`close()` 必须与读线程互斥且不得返回成功状态；本仓库侧补 close-while-reading 并发测试 |
| C2 | SDK 输入清零、重复写入、整块输出复制仍是待查项 | `sources/hbrt_engine_perf.cpp`、`model_adapters.py` | 在当前重叠配置下重新采样关键路径，修改前后验证布局、数值、DMA 所有权与完整负载收益 |
| C3 | 原生几何数值已验证，但当前没有取得最高全链路吞吐；频率相关性未做完整因果隔离 | `sources/geometry_native.cpp`、`runtime/perf_pipeline/native_geometry.py` | 固定输入与窗口做单因素对照，记录频率与主机负载；不以低 CPU 自动认定高吞吐 |
| C4 | 异常/超时已有测试覆盖，但不保证所有真实 DMA 故障都能安全恢复（模拟超时只证明分支行为与所有权保留） | `runtime/perf_pipeline/admission.py`、`sources/hbrt_engine_perf.cpp` | 新故障保留日志、所有权与退出账；未确认设备停止时不释放仍在使用的缓存 |
| C5 | 三套几何求解器并存（`v1` 保留着三处已修正的数学错误作为对照、`v2` 为当前实现、另有 C++ 版与参考实现）；调用关系靠 `--solver-impl` 选择，默认 `v2` | `runtime/perf_pipeline/geometry.py` 的 `solve_rigid_root` / `solve_rigid_root_v2` / `solve_rigid_root_ref` | 若要长期维护，应把 v1 移出主路径或明确标注为历史对照 |

## 范围边界

| 编号 | 说明 |
|---|---|
| D1 | 未融合世界 head pose；未执行完整碰撞检测与接触求解 |
| D2 | MobileHand / DStereo 是端侧代理方案，**不是**离线原模型（HaMeR / Fast-FoundationStereo）的效果 |
| D3 | 浏览器完整交互视觉签收缺少独立记录；HTTP/JPEG 结构检查已做（`tools/check_preview.py`） |
| D4 | 仓库无 CI 历史；`.github/workflows/ci.yml` 只跑无板卡可复现的那部分 |
