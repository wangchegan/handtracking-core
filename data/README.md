# data

回放包（`--replay-bundle` 的输入）放在这里，**不随仓库分发**，需自行录制或生成。

字段契约（`runtime/run_hand_pipeline_perf.py` 的 replay 分支按这些名字直接取数组）：

| 键 | 形状 | dtype | 含义 |
|---|---|---|---|
| `n` | `()` | int64 | 帧数 |
| `full_l` / `full_r` | `(n, 810, 960)` | uint8 | 左右目完整帧 |
| `lb_l` / `lb_r` | `(n, 480, 320)` | uint8 | 左右目下采样 |
| `meta_l` / `meta_r` | `(n, 3)` | float32 | 每帧 `[缩放, 偏移_x, 偏移_y]` |

**录制**：板端跑一次 `--source live --record-pairs N`，结束时会把录到的帧按上述结构写成 npz。

**生成合成包**（没有真实素材时用，内容为几何占位，不含真实手部外观）：

```bash
python tools/make_synthetic_bundle.py --out data/bundle_synthetic.npz --frames 16
```

`tests/fixtures/bundle_synthetic.npz` 是同一个生成器产出的 4 帧小夹具，供
`tests/test_bundle_contract.py` 校验字段契约与左右目几何关系。

注意：合成包只能验证「链路能跑、字段对齐」，**不能**用于评估检测率、姿态精度或任何性能数字。