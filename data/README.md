# data

`--replay-bundle` 读取的回放包放置于本目录。本仓库不附带数据，可使用真实录制或合成生成的数据包。

字段名不可变更：`runtime/run_hand_pipeline_perf.py` 的 replay 分支按名称直接读取数组，修改字段名须同步修改代码。

| 键 | 形状 | dtype | 含义 |
|---|---|---|---|
| `n` | `()` | int64 | 帧数 |
| `full_l` / `full_r` | `(n, 810, 960)` | uint8 | 左右目完整帧 |
| `lb_l` / `lb_r` | `(n, 480, 320)` | uint8 | 左右目下采样 |
| `meta_l` / `meta_r` | `(n, 3)` | float32 | 每帧 `[缩放, 偏移_x, 偏移_y]` |

录制：在板端以 `--source live --record-pairs N` 运行一次，结束后按上述结构将帧写入 npz 文件。

无真实素材时可用生成器构造结构一致的数据包，画面为几何占位内容，不含真实手部图像：

```bash
python tools/make_synthetic_bundle.py --out data/bundle_synthetic.npz --frames 16
```

合成包仅可用于两项验证：链路能否贯通、字段是否对齐。检测率、姿态精度与性能指标均不得由此类数据得出。`tests/fixtures/bundle_synthetic.npz` 是同一生成器产出的 4 帧夹具（810×960 完整帧加 480×320 下采样），供 `tests/test_bundle_contract.py` 校验字段契约与左右目几何关系。