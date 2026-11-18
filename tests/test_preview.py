from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
"""Preview contracts: no SDK required; real HTTP and bounded worker lifecycle."""
import base64
import json
from pathlib import Path
import sys
import socket
import threading
import time
import unittest
from urllib.request import urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from perf_pipeline import geometry
try:
    from perf_pipeline import preview
except ImportError:
    preview = None


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(preview, "complete-pipeline preview module is missing")
        cfg = json.loads(json.dumps(geometry.DEFAULT_CAMERA))
        cfg.update(fx=100., fy=100., cx=20., cy=10.)
        cfg['right']['t'] = [-.1, 0., 0.]
        self.camera = geometry.PerfCamera(cfg)

    def packet(self, pair_id=7):
        points = np.tile([.2, .1, 1.], (21, 1))
        points[1] = [0., 0., -1.]
        points[2] = [float('nan'), 0., 1.]
        image = np.full((6, 4), 128, np.uint8)
        return preview.make_snapshot(pair_id, image, image, [],
                                     [{'tid': 2, 'is_right': 0, 'joints': points}],
                                     self.camera, 4, 4, 'replay')

    def test_projects_final_points_with_each_eye_extrinsics_and_hides_invalid(self):
        packet = self.packet()
        self.assertEqual(packet['hands'][0]['uv_l'][0], [40., 20.])
        self.assertEqual(packet['hands'][0]['uv_r'][0], [30., 20.])
        self.assertIsNone(packet['hands'][0]['uv_l'][1])
        self.assertIsNone(packet['hands'][0]['joints'][2])
        json.dumps(packet['hands'], allow_nan=False)

    def test_snapshot_owns_input_after_source_buffer_reused(self):
        image = np.full((6, 4), 128, np.uint8)
        packet = preview.make_snapshot(4, image, image, [], [], self.camera, 4, 4, 'live')
        image[:] = 0
        self.assertEqual(int(packet['left'][0, 0]), 128)
        self.assertEqual(packet['pair_id'], 4)

    def test_observations_unletterboxed_without_mirroring_source(self):
        roi = {'tid': 9, 'is_right': 1, 'winL': (0, 0, 2), 'winR': (2, 0, 2),
               'kpL': np.tile([12., 16., .9], (21, 1)), 'kpR': None}
        packet = preview.make_snapshot(1, np.zeros((6,4)), np.zeros((6,4)),
                                     [roi], [], self.camera, 4, 4, 'live',
                                     meta_l=(2., 10., 12.), meta_r=(2., 10., 12.))
        self.assertEqual(packet['rois'][0]['observed_l'][0], [1., 2., .9])
        self.assertEqual(packet['rois'][0]['observed_r'], [])

    def test_slow_renderer_keeps_latest_and_http_frame_geometry_are_atomic(self):
        entered, release = threading.Event(), threading.Event()
        def render(packet, *unused):
            if packet['pair_id'] == 1:
                entered.set()
                release.wait(3)
            return b'jpeg-' + str(packet['pair_id']).encode()
        server = preview.PreviewServer(port=0, host='127.0.0.1', fps=30, renderer=render).start()
        try:
            server.submit(self.packet(1))
            self.assertTrue(entered.wait(2))
            server.submit(self.packet(2))
            server.submit(self.packet(3))
            self.assertLessEqual(server.stats()['pending'], 1)
            release.set()
            deadline = time.monotonic() + 3
            while server.stats()['published'] < 2 and time.monotonic() < deadline:
                time.sleep(.01)
            with urlopen(server.url + '/frame.json', timeout=2) as response:
                frame = json.load(response)
            self.assertEqual(frame['pair_id'], 3)
            self.assertEqual(base64.b64decode(frame['image'].split(',',1)[1]), b'jpeg-3')
            self.assertEqual(frame['hands'][0]['tid'], 2)
            self.assertGreaterEqual(server.stats()['dropped'], 1)
            with urlopen(server.url, timeout=2) as response:
                self.assertIn(b'canvas', response.read())
        finally:
            release.set()
            self.assertTrue(server.close())
        self.assertEqual(server.stats()['pending'], 0)
        self.assertTrue(server.stats()['threads_exited'])

    def test_encoder_failure_visible_and_can_stop_without_client(self):
        def broken(*args):
            raise RuntimeError('jpeg failed')
        server = preview.PreviewServer(port=0, host='127.0.0.1', renderer=broken).start()
        try:
            server.submit(self.packet())
            deadline = time.monotonic() + 2
            while not server.stats()['error'] and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertIn('jpeg failed', server.stats()['error'])
            self.assertEqual(server.stats()['published'], 0)
        finally:
            self.assertTrue(server.close())

    def test_invalid_options_rejected(self):
        for kwargs in ({'fps':0}, {'quality':101}, {'eye_width':1}, {'port':65536}):
            with self.assertRaises(ValueError):
                preview.PreviewServer(**kwargs)

    def test_close_interrupts_slow_unfinished_http_headers(self):
        server = preview.PreviewServer(port=0, host='127.0.0.1').start()
        sock = socket.create_connection(('127.0.0.1', server.port), timeout=1)
        sock.sendall(b'GET / HTTP/1.1\r\nX-Slow: ')
        finished, stop = threading.Event(), threading.Event()
        def drip():
            while not stop.wait(.05):
                try:
                    sock.sendall(b'x')
                except OSError:
                    return
        sender = threading.Thread(target=drip, daemon=True)
        closer = threading.Thread(target=lambda: (server.close(), finished.set()), daemon=True)
        sender.start()
        time.sleep(.1)
        closer.start()
        try:
            self.assertTrue(finished.wait(.6), 'incomplete HTTP headers blocked pipeline shutdown')
        finally:
            stop.set()
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
            sender.join(2)
            closer.join(2)

    @unittest.skipUnless(__import__('importlib').util.find_spec('cv2'), 'OpenCV is board-only on this host')
    def test_real_jpeg_keeps_left_right_eye_order(self):
        import cv2
        packet = self.packet()
        left = np.full((6,4), 82, np.uint8)
        left[4:, ::2], left[4:, 1::2] = 90, 240
        right = np.full((6,4), 41, np.uint8)
        right[4:, ::2], right[4:, 1::2] = 240, 110
        packet.update(left=left, right=right)
        encoded = preview.render_packet(packet, 4, 95)
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, (4,8,3))
        l, r = image[:, :3].mean(axis=(0,1)), image[:, 5:].mean(axis=(0,1))
        self.assertGreater(l[2], l[0]+100)
        self.assertGreater(r[0], r[2]+100)


if __name__ == '__main__':
    unittest.main(verbosity=2)
