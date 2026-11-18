#!/usr/bin/env python3
"""Check the local installation: optional manifest hash check, model presence, and imports.

两种用法：

1. 有清单时按清单逐文件校验 sha256（`deployment_manifest.json`，格式 `{"files": {相对路径: {"sha256": ...}}}`）。
   这个清单不随仓库分发，你需要自己生成或维护。
2. 没有清单时，退化为「检查你自备的模型是否就位，并打印它们的 sha256」，方便你把哈希记进自己的清单。

`--imports` 额外导入运行时模块，确认它们都从本仓库目录加载（防止误用系统里装着的旧版本）。
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import sys

MODELS = [
    'models/yolo/detector_headsplit320_nv12.bin',
    'models/yolo/anchors320.npz',
    'models/depth/DStereoV2.4_int16.bin',
    'models/hand/mobilehand_224_nv12.bin',
    'models/mano/mano_right.npz',
    'models/mano/mano_mapping.npz',
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(root, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    errors = []
    for relative, record in manifest['files'].items():
        file = root / relative
        if file.is_symlink() or not file.is_file() or not file.resolve().is_relative_to(root.resolve()):
            errors.append(relative + ': missing, symlink, or outside folder')
        elif sha256(file) != record['sha256']:
            errors.append(relative + ': hash mismatch')
    if errors:
        raise SystemExit('\n'.join(errors))
    print('VERIFIED %d files against %s' % (len(manifest['files']), manifest_path.name))


def report_models(root):
    missing = []
    for relative in MODELS:
        file = root / relative
        if file.is_file():
            print('%-46s %s' % (relative, sha256(file)))
        else:
            missing.append(relative)
    for relative in missing:
        print('%-46s MISSING' % relative)
    if missing:
        print('\n%d 个模型文件缺失：请按 README 第 6 节自行准备后再跑完整流水线。'
              '（单元测试不需要它们。）' % len(missing))


def check_imports(root):
    for directory in ('runtime', 'support'):
        sys.path.insert(0, str(root / directory))
    modules = ['run_hand_pipeline_perf', 'perf_pipeline.model_adapters', 'perf_pipeline.geometry',
               'perf_pipeline.mano_cpu', 'perf_pipeline.admission', 'perf_pipeline.telemetry',
               'perf_pipeline.preview', 'capture_calib_frames', 'run_yolo_headsplit_live',
               'online_matching', 'roi_center_depth']
    optional = ['perf_pipeline.native_geometry']
    if list((root / 'native').glob('geometry_native*.so')):
        optional.append('hbrt_engine_perf')
    for name in modules:
        module = importlib.import_module(name)
        file = Path(module.__file__).resolve()
        if not file.is_relative_to(root.resolve()):
            raise SystemExit('Runtime import outside repository: %s -> %s' % (name, file))
        print(name, '->', file.relative_to(root))
    for name in optional:
        try:
            module = importlib.import_module(name)
        except Exception as exc:                      # 原生库未编译时跳过
            print('%s -> skipped (%s)' % (name, type(exc).__name__))
            continue
        print(name, '->', Path(module.__file__).resolve().relative_to(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', default='deployment_manifest.json',
                        help='清单文件（相对仓库根）；不存在则只报告模型状态')
    parser.add_argument('--imports', action='store_true', help='额外导入运行时模块')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest_path = root / args.manifest
    if manifest_path.is_file():
        verify_manifest(root, manifest_path)
    else:
        print('未找到 %s，跳过清单校验。' % args.manifest)
        report_models(root)
    if args.imports:
        check_imports(root)


if __name__ == '__main__':
    main()
