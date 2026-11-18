#!/usr/bin/env python3
"""Standalone public entry: python3 run_pipeline.py --help.

Only discover files inside this folder. Algorithm flags remain explicit CLI.
"""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
for directory in ('runtime', 'support', 'native'):
    sys.path.insert(0, str(ROOT/directory))

from run_hand_pipeline_perf import main


if __name__ == '__main__':
    main(defaults={
        'yolo_bin': str(ROOT/'models/yolo/detector_headsplit320_nv12.bin'),
        'anchors': str(ROOT/'models/yolo/anchors320.npz'),
        'depth_bin': str(ROOT/'models/depth/DStereoV2.4_int16.bin'),
        'lightstereo_bin': str(ROOT/'models/depth/lightstereo_midas_640x352.bin'),
        'mano_bin': str(ROOT/'models/hand/mobilehand_224_nv12.bin'),
        'mano_assets': str(ROOT/'models/mano'),
        'prior': str(ROOT/'config/epipolar_prior.json'),
        'bridge': str(ROOT/'native/libimax219_bridge.so'),
        'output': str(ROOT/'results'/time.strftime('live_%Y%m%d_%H%M%S')),
    })
