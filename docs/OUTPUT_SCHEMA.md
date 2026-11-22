# 输出字段、坐标与真实样例

日期：2026-11-03。适用于本包 `x5_simplified_v2`。本文档描述当前代码的接口，不构成额外的稳定性承诺；下游接入应记录代码与模型哈希。

## 1. 数据入口及样例来源

| 数据 | 用途 | 样例形态 |
|---|---|---|
| `results/<run>/events.jsonl` 的 `kind=frame` 行 | 每帧手结果、参数和求解诊断 | 单行 JSON，字段见第 3、4 节 |
| HTTP `/frame.json` | 同帧图像、21 关节、双目观测和投影 | JSON，图像以 base64 内联 |
| `summary.json` | 本次运行的窗口、计数、资源与退出账 | JSON，字段见第 6 节 |

本节所述样例取自 2026-10-29 真实 X5 回放 `run_20261029_175621`。事件与预览匹配 `pair_id=3`，属预热样本，`in_window=false`，不得用于计算正式窗口 FPS。样例文件包含真实场景图像与运行记录，未随仓库分发；如需引用，应自行采集并记录来源与哈希。

事件默认不保存全部 21 个最终三维关节与 778 顶点数组；预览保存最终关节，不传输完整网格。完整网格仅在 CPU 端内部计算，不进入任何输出接口。球与胶囊在事件中仅记录数量与执行标记；需要完整几何的下游应另行提出接口需求。

## 2. 坐标、单位、关节顺序

- 三维坐标均位于 `geometry.REFERENCE_FRAME = perf_left_camera` 参考系，即性能相机代理的左目：x 指向图像右，y 指向图像下，z 指向相机前方。`wrist_world` 为历史命名，不代表已融合 SDK head pose 的真实世界坐标。
- 三维数值以米为单位记录，但未标定，米制长度与距离不可信：`metric_valid=false`、`stereo_geometry_valid=false`、`geometry_mode=uncalibrated_perf`。
- 最终三维点按行向量计算 `P_final = P_local @ root_rotation.T + root_translation_filtered`。局部点须遵循腕相对与左手恢复约定，避免根旋转被反射两次。
- 以下参数分属不同层级，不可互相替代：`root_rotation` 是 3×3 旋转矩阵，原始 `rvec` 是弧度轴角；`betas` 是 10 维形状系数；`raw_params.ang` 是 23 维姿态参数，不是 21 个三维关节。
- 二维量使用另一套坐标。`uv_l/uv_r` 观测位于每目 960×540 原图上；网页缩放至 480×270 时须乘 0.5，右目显示还需再横移 480 像素。
- 时间字段为单调时钟纳秒数。`snapshot_ns`、`published_ns` 及各类 `*_ns` 仅可在同一次启动内作差，既不是 Unix 时间戳，也不可跨机器相减。

| 关节编号 | 顺序 |
|---|---|
| 0 | 腕 |
| 1–4 | 拇指根到指尖，具体标签沿用 `JOINT_NAMES` 的 mcp/pip/dip/tip |
| 5–8 | 食指 mcp/pip/dip/tip |
| 9–12 | 中指 mcp/pip/dip/tip |
| 13–16 | 无名指 mcp/pip/dip/tip |
| 17–20 | 小指 mcp/pip/dip/tip |

骨架每根手指从腕出发连接 4 段，共 20 条边；实际顺序见 [mano_cpu.py](../runtime/perf_pipeline/mano_cpu.py) 的 `JOINT_NAMES` 与 [geometry.py](../runtime/perf_pipeline/geometry.py) 的 `SKELETON_EDGES`。

## 3. 帧事件

| 字段 | 类型 / 单位 | 含义 |
|---|---|---|
| `kind` | string | `frame` 表示帧事件；文件中还存在资源等其他事件类型，解析前须先筛选 |
| `pair_id` | int | 本次进程中的双目帧任务编号，不能跨运行视为唯一 |
| `t_admit_ns`、`admit_ns` | int / ns | 帧准入相关记录；延迟以实际 `admit_ns` 为基准 |
| `sched_ns` | int 或 null / ns | 固定回放计划供帧时刻；有值时可计算源帧年龄 |
| `read_end_l/r` | int / ns | 输入读取相关时刻；不是已验证的两目曝光时间 |
| `t_emit_ns` | int / ns | 结果事件发布时刻 |
| `in_window` | bool | 准入是否属于正式测量批次；为 true 的帧可能在停止准入后才排空完成 |
| `lat_admit_ms` | number / ms，可缺省 | 正式批次准入到发布的处理延迟 |
| `lat_source_ms` | number / ms，可缺省 | 有计划供帧时刻时的源帧年龄 |
| `n_hands` | int | 该帧计划处理的有效手数 |
| `n_hands_ok` | int | 成功完成链路的手数，不可解释为识别准确的手数 |
| `hands` | array | 成功手记录；失败手不会以伪造结果补满 |
| `hand_failures` | array，可缺省 | 失败手的 `tid` 和 `reason` |

## 4. 每手记录

| 字段组 | 定义 |
|---|---|
| `tid`、`is_right`、`pair_id` | 跟踪 ID、手性（1 右 / 0 左）、所属帧；tid 不保证跨进程或重捕获稳定 |
| `planned/submitted/completed/success` | 任务规划、提交、完成与执行成功标志；精度、收敛状态另看专用字段 |
| `window_l/r` | `[x0,y0,side]`，每目原图像素中的实际正方形裁剪窗口 |
| `depth_sample_source` | 当前为 `palm_center`；观测不足时中心函数可回退到 bbox 中心 |
| `depth_sample_px_in_image`、`palm_center_px_in_image`、`bbox_center_px_in_image` | 每目原图尺度的采样点与中心记录；名称不同的中心不可混用 |
| `bbox_vs_palm_offset_px` | bbox 中心减掌心中心，二维像素差 |
| `crop_transform` | `scope`、水平缩放 `sx`、左右裁剪起点和模型采样坐标；共享整帧左右起点为 0 |
| `disparity_model_px`、`d_full_px` | 模型尺度视差与恢复到原图尺度的视差；单位均为各自尺度的像素 |
| `depth_numeric_valid`、`valid_pixels`、`sampled_pixels`、`positive_finite_fraction` | 局部采样有限正视差情况；不等于真实深度准确 |
| `depth_proxy_used`、`z_proxy_m`、`z_uncapped_m` | 是否采用深度代理、实际初始化深度与候选值；`z_uncapped_m` 可能不存在 |
| `geometry_fallback`、`fallback_reason` | 数值降级标记及原因：如 `no_disparity`、`non_positive_d_full`、`z_out_of_range` |
| `solver_attempted/iterations/failed/converged/skip_reason` | 是否求解、迭代次数、数值失败、收敛判定、跳过原因；三个布尔语义分别判断 |
| `solver_rms_px_first/final` | 滤波前根求解的双目置信度加权 RMS，单位原图像素 |
| `residual_point_count`、`distinct_joints` | 实际参与残差的观测数量与不同关节数量；两目同编号关节不应重复计为不同关节 |
| `filter_updated/reset` | 本帧是否更新滤波、是否因初次出现与间隔或手性等条件重置 |
| `root_translation_init/filtered`、`wrist_world` | 初始化平移、滤波后根平移、最终腕位置，均为当前性能参考系中的三维数值 |
| `betas`、`joint_rotations` | 最终滤波后 10 维形状与 15×3×3 局部关节旋转矩阵 |
| `root_rotation`、`root_rotation_raw` | 最终滤波后与滤波前的 3×3 根旋转 |
| `raw_params` | 回归模型解码的原始 beta10、ang23、rvec3；不是最终几何参数 |
| `raw_params_metadata` | 原网络输出维度 39 及布局 `scale,trans2,rvec3,beta10,ang23` |
| `canonical_right/mirrored/wrist_relative` | 模型规范手、镜像与腕相对约定；使用参数重建时须一并处理 |
| `geometry_source` | 事件中 `filtered` 表示记录的是最终滤波几何使用的参数 |
| `collision_proxy_built`、`n_spheres/n_capsules` | 代理已生成及数量，正常每手 21 球 / 20 胶囊 |
| `collision_detection_executed` | 当前 false；不代表执行过两手碰撞与接触处理 |
| `algorithm_id`、`mano_backend`、`depth_backend` | 算法及模型适配标识；结合清单哈希确认实际文件 |
| `camera_config_hash` | 当前实现的相机配置标记，不应作为跨进程的稳定资产指纹；完整资产校验使用 SHA256 清单 |

`geometry_fallback=true` 可以与链路 `success=true` 同时出现；深度网络推理失败不得伪装为默认深度成功。`solver_failed=false` 不表示 `solver_converged=true`。最近一次历史批次即为执行成功但收敛标记 0/588。

## 5. 预览 `/frame.json`

| 字段 | 定义 |
|---|---|
| `pair_id/source/width/height` | 源帧编号、输入模式、每目原图尺寸 |
| `snapshot_ns/published_ns` | 同帧快照与后台发布时刻 |
| `image` | `data:image/jpeg;base64,...`，左右拼接图；示例尺寸 960×270 |
| `geometry_source` | `filtered_full_mano`，复用第二次完整 MANO 的最终关节 |
| `hands[].tid/is_right` | 成功手身份与手性 |
| `hands[].joints` | 21×3 最终三维关节；非有限行输出 null |
| `hands[].uv_l/uv_r` | 21×2 双目投影；非有限或相机后方的行输出 null |
| `rois[].win_l/win_r` | 原图尺度的 ROI `[x0,y0,side]` |
| `rois[].observed_l/observed_r` | 原图尺度的 `[u,v,score]` 数组；未提供观测时可为空，非有限行可为 null |

预览的图像与几何作为同一对象一起发布，但预览仅抽取部分推理帧。`/status.json` 中 `published` 为预览发布次数，`dropped` 为显示快照相关的丢弃数，二者均不能作为完整双手推理的计数。

## 6. 汇总统计的读取约定

完整双手 FPS 读取 `fps.two_hand_fps_window`。`counters_window` 按准入批次统计，包含排空结果；`*_before_t1` 与 `*_during_drain` 区分窗口内完成与尾部完成。

判断任务是否闭合，应检查 `token_accounting.balanced`、`token_accounting.pending_at_exit`、`pending_at_exit` 与 `admission`。`counters_window.tokens_submitted` 是旧计数法遗留字段，与 `tokens_waited` 不相等属正常现象，不可据此判定泄漏。

应用 CPU 读取 `cpu_budget.mean_cores/p95_cores/max_cores`，单位为累计 CPU 秒除以墙钟秒得到的核数。`coverage` 中的成功率为执行覆盖率，不可作为识别准确率；p95、等待墙钟与纯网络执行时间的区别见主 README。