#!/usr/bin/env python3
"""Read-only HTTP/JPEG smoke check; run on X5 with its existing OpenCV."""
import argparse
import base64
import json
from pathlib import Path
import time
from urllib.request import urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8080')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import cv2
    import numpy as np
    args.output.mkdir(parents=True, exist_ok=True)
    def read(path):
        with urlopen(args.url + path, timeout=3) as response:
            return json.load(response)
    deadline = time.monotonic()+20
    first = None
    while time.monotonic() < deadline:
        try:
            first = read('/frame.json')
            break
        except OSError:
            time.sleep(.2)
    if first is None:
        raise RuntimeError('preview did not publish a frame within 20 seconds')
    frame = first
    deadline = time.monotonic()+5
    while frame['pair_id'] == first['pair_id'] and time.monotonic() < deadline:
        time.sleep(.2)
        frame = read('/frame.json')
    assert frame['pair_id'] > first['pair_id'], 'preview did not update'
    assert frame['geometry_source'] == 'filtered_full_mano'
    jpeg = base64.b64decode(frame['image'].split(',',1)[1], validate=True)
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert image is not None and image.shape[1] % 2 == 0
    roi_ids = {r['tid'] for r in frame['rois']}
    for hand in frame['hands']:
        assert hand['tid'] in roi_ids
        assert len(hand['joints']) == len(hand['uv_l']) == len(hand['uv_r']) == 21
    status = read('/status.json')
    assert status['error'] is None, status
    (args.output/'preview_sample.json').write_text(json.dumps(frame, indent=2))
    (args.output/'preview_sample.jpg').write_bytes(jpeg)
    report = {'source': frame['source'], 'pair_id': frame['pair_id'],
              'previous_pair_id': first['pair_id'], 'hands': len(frame['hands']),
              'rois': len(frame['rois']), 'jpeg_shape': list(image.shape),
              'metric_valid': frame['metric_valid'], 'status': status,
              'browser_visual_checked': False}
    (args.output/'preview_http_check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
