#!/usr/bin/env python3
"""生成合成的双目回放包（与真实录制包同结构），用于在没有真实素材时跑通 `--replay`。

结构（与 `--replay-bundle` 读取的字段一一对应）：

    n        ()                  帧数
    full_l   (n, 810, 960) uint8  左目完整帧
    full_r   (n, 810, 960) uint8  右目完整帧
    lb_l     (n, 480, 320) uint8  左目下采样
    lb_r     (n, 480, 320) uint8  右目下采样
    meta_l   (n, 3) float32       每帧 [缩放, 偏移_x, 偏移_y]
    meta_r   (n, 3) float32

画面是两个缓慢摆动的「手」代理（掌心椭圆 + 五指短杆）叠加在渐变与光栅背景上。
左右目之间存在水平视差与垂直偏移，因此双目匹配的 dy 门限有真实信号可依据；
注意这只是几何占位，**不含真实手部外观**，不能用于评估检测或姿态精度。

用法：
    python tools/make_synthetic_bundle.py --out tests/fixtures/bundle_synthetic.npz
    python tools/make_synthetic_bundle.py --out /tmp/b.npz --frames 120 --width 960 --height 810
"""
import argparse
from pathlib import Path

import numpy as np

FULL_W, FULL_H = 960, 810
LB_W, LB_H = 320, 480
# 与真实录制包一致的 meta：每帧恒为 [1/3, 0, 70]
META = np.array([1.0 / 3.0, 0.0, 70.0], np.float32)


def _scene(u, v, phase):
    """归一化坐标 (u, v) 上的合成亮度场，u/v 可为广播数组。"""
    # 背景：竖直渐变 + 两道斜光栅
    bg = 0.35 + 0.25 * v
    bg = bg + 0.06 * np.sin(2 * np.pi * (u * 1.5 + v * 0.5) + phase * 0.3)
    bg = bg + 0.04 * np.sin(2 * np.pi * (u * 4.0 - v * 1.5) - phase * 0.2)

    img = bg
    # 两个「手」代理：掌心椭圆 + 五指
    for hand in range(2):
        cx = 0.30 + 0.40 * hand + 0.06 * np.sin(phase + 1.7 * hand)
        cy = 0.45 + 0.10 * np.cos(phase * 0.8 + hand)
        # 掌心
        palm = ((u - cx) / 0.075) ** 2 + ((v - cy) / 0.105) ** 2
        img = img + 0.42 * np.exp(-palm * 2.2)
        # 五指：从掌心向不同方向伸出的短杆
        for f in range(5):
            ang = -1.15 + 0.52 * f + 0.25 * np.sin(phase + f * 0.4)
            tip_u = cx + 0.16 * np.sin(ang)
            tip_v = cy - 0.22 * np.cos(ang)
            su, sv = tip_u - cx, tip_v - cy
            length = su * su + sv * sv + 1e-9
            t = np.clip(((u - cx) * su + (v - cy) * sv) / length, 0.0, 1.0)
            du = u - (cx + t * su)
            dv = v - (cy + t * sv)
            finger = np.exp(-(du * du / 0.00035 + dv * dv / 0.00035) * 2.0)
            img = img + 0.30 * finger * t
    return np.clip(img, 0.0, 1.0)


def render(width, height, phase, shift_x, shift_y):
    """按给定的左右目偏移渲染一帧（shift 为右目相对左目的像素位移）。"""
    v, u = np.mgrid[0:height, 0:width]
    u = (u + shift_x) / width
    v = (v + shift_y) / height
    return (_scene(u, v, phase) * 255.0).astype(np.uint8)


def make_bundle(frames, disparity=8, dy=60, phase_step=0.35):
    """disparity：右目水平视差（像素）；dy：右目相对左目的垂直差 y_left - y_right（像素）。

    dy=60 正好落在 `EpipolarPrior` 构造函数默认值 dy_med=60 的中心上。
    """
    full_l = np.empty((frames, FULL_H, FULL_W), np.uint8)
    full_r = np.empty((frames, FULL_H, FULL_W), np.uint8)
    lb_l = np.empty((frames, LB_H, LB_W), np.uint8)
    lb_r = np.empty((frames, LB_H, LB_W), np.uint8)
    sx_full = disparity * FULL_W / 960.0
    sy_full = dy * FULL_H / 810.0
    sx_lb = disparity * LB_W / 960.0
    sy_lb = dy * LB_H / 810.0
    for i in range(frames):
        phase = i * phase_step
        full_l[i] = render(FULL_W, FULL_H, phase, 0.0, 0.0)
        full_r[i] = render(FULL_W, FULL_H, phase, sx_full, sy_full)
        lb_l[i] = render(LB_W, LB_H, phase, 0.0, 0.0)
        lb_r[i] = render(LB_W, LB_H, phase, sx_lb, sy_lb)
    meta = np.tile(META, (frames, 1)).astype(np.float32)
    return dict(n=np.int64(frames), full_l=full_l, full_r=full_r, lb_l=lb_l, lb_r=lb_r,
                meta_l=meta.copy(), meta_r=meta.copy())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default='data/bundle_twohand_synthetic.npz')
    ap.add_argument('--frames', type=int, default=16)
    ap.add_argument('--disparity', type=int, default=8, help='右目水平视差（像素）')
    ap.add_argument('--dy', type=int, default=60, help='右目垂直差 y_left - y_right（像素）')
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle = make_bundle(args.frames, args.disparity, args.dy)
    np.savez_compressed(out, **bundle)
    print('wrote %s  frames=%d  size=%.2f MB' % (out, args.frames, out.stat().st_size / 1e6))


if __name__ == '__main__':
    main()
