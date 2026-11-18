"""Optional same-frame browser preview. Never owns SDK tokens or model buffers."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time

import numpy as np


def _finite_rows(values, valid=None):
    values = np.asarray(values)
    finite = np.isfinite(values).all(axis=1)
    if valid is not None:
        finite &= valid
    return [row.tolist() if ok else None for row, ok in zip(values, finite)]


def make_snapshot(pair_id, left, right, rois, hands, camera, width, height, source,
                  meta_l=(1., 0., 0.), meta_r=(1., 0., 0.)):
    """Detach from pipeline storage before returning the frame lease."""
    geometries = []
    for hand in hands:
        points = np.asarray(hand['joints'], np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            ul, zl = camera.project('L', points)
            ur, zr = camera.project('R', points)
        geometries.append({'tid': hand['tid'], 'is_right': hand['is_right'],
                           'joints': _finite_rows(points),
                           'uv_l': _finite_rows(ul, zl > 1e-6),
                           'uv_r': _finite_rows(ur, zr > 1e-6)})
    regions = []
    for roi in rois:
        rec = {k: roi[k] for k in ('tid', 'is_right')}
        rec.update(win_l=list(roi['winL']), win_r=list(roi['winR']))
        for key, out, meta in (('kpL', 'observed_l', meta_l), ('kpR', 'observed_r', meta_r)):
            kp = roi.get(key)
            if kp is None:
                rec[out] = []
            else:
                kp = np.array(kp, dtype=np.float64, copy=True).reshape(-1, 3)
                r, dx, dy = meta
                kp[:, 0] = (kp[:, 0]-dx)/r
                kp[:, 1] = (kp[:, 1]-dy)/r
                rec[out] = _finite_rows(kp)
        regions.append(rec)
    return {'pair_id': int(pair_id), 'source': source, 'width': int(width), 'height': int(height),
            'snapshot_ns': time.monotonic_ns(), 'metric_valid': bool(camera.metric_valid),
            'geometry_source': 'filtered_full_mano', 'hands': geometries, 'rois': regions,
            'left': np.array(left, dtype=np.uint8, copy=True),
            'right': np.array(right, dtype=np.uint8, copy=True)}


def render_packet(packet, eye_width, quality):
    """Only resize/color-convert/JPEG here; all overlays are drawn by the client."""
    import cv2
    w, h = packet['width'], packet['height']
    dw = min(w, eye_width)
    dh = max(2, int(round(h*dw/w)))
    images = []
    for key in ('left', 'right'):
        nv12 = packet[key].reshape(h*3//2, w)
        bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
        images.append(cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_LINEAR))
    ok, encoded = cv2.imencode('.jpg', np.concatenate(images, axis=1),
                               [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError('preview JPEG encoding failed')
    return encoded.tobytes()


class _Server(ThreadingHTTPServer):
    # Finite snapshot requests with socket timeouts; server_close joins all clients.
    daemon_threads = False
    allow_reuse_address = True

    def __init__(self, *args):
        self.clients = threading.BoundedSemaphore(4)
        self.active = set()
        self.active_lock = threading.Lock()
        super().__init__(*args)

    def process_request(self, request, address):
        if not self.clients.acquire(blocking=False):
            self.shutdown_request(request)
            return
        request.settimeout(1.)
        with self.active_lock:
            self.active.add(request)
        try:
            super().process_request(request, address)
        except Exception:
            with self.active_lock:
                self.active.discard(request)
            self.clients.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            with self.active_lock:
                self.active.discard(request)
            self.clients.release()

    def close_clients(self):
        # Called after the accept loop stops. Per-read timeout alone cannot stop
        # a client that keeps sending an unfinished HTTP header a byte at a time.
        with self.active_lock:
            sockets = list(self.active)
        for client in sockets:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            client.close()


class PreviewServer:
    def __init__(self, port=8080, host='0.0.0.0', fps=5., eye_width=480, quality=70,
                 renderer=None):
        if not (0 <= port <= 65535 and np.isfinite(fps) and 0 < fps <= 30
                and 2 <= eye_width <= 1920 and 1 <= quality <= 100):
            raise ValueError('invalid preview port/fps/width/quality')
        self.port, self.host = port, host
        self.fps, self.eye_width, self.quality = fps, eye_width, quality
        self.renderer = renderer or render_packet
        self.cv = threading.Condition()
        self.pending = None
        self.latest = None
        self.stopped = False
        self.published = self.dropped = 0
        self.last_hand_count = 0
        self.error = None
        self.last_snapshot = 0.
        self.encode_ms = 0.
        self.worker = self.http_thread = self.http = None
        self.page = Path(__file__).with_name('preview.html').read_bytes()

    @property
    def url(self):
        return 'http://%s:%d' % (self.host, self.port)

    def wants_frame(self):
        now = time.monotonic()
        if self.stopped or now-self.last_snapshot < 1./self.fps:
            return False
        self.last_snapshot = now
        return True

    def submit(self, packet):
        with self.cv:
            if self.stopped:
                return
            if self.pending is not None:
                self.dropped += 1
            self.pending = packet
            self.cv.notify()

    def stats(self):
        with self.cv:
            return {'enabled': True, 'published': self.published, 'dropped': self.dropped,
                    'pending': int(self.pending is not None), 'error': self.error,
                    'last_encode_ms': self.encode_ms, 'max_fps': self.fps,
                    'last_hand_count': self.last_hand_count,
                    'threads_exited': all(t is None or not t.is_alive()
                                          for t in (self.worker, self.http_thread))}

    def _encode(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.stopped or self.pending is not None)
                if self.stopped:
                    return
                packet, self.pending = self.pending, None
            try:
                t0 = time.monotonic()
                jpeg = self.renderer(packet, self.eye_width, self.quality)
                message = {k: v for k, v in packet.items() if k not in ('left', 'right')}
                message['image'] = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii')
                message['published_ns'] = time.monotonic_ns()
                body = json.dumps(message, allow_nan=False, separators=(',', ':')).encode()
                with self.cv:
                    self.latest = body  # atomic image+geometry from one pair_id
                    self.published += 1
                    self.last_hand_count = len(packet['hands'])
                    self.encode_ms = (time.monotonic()-t0)*1000
            except Exception as exc:
                with self.cv:
                    self.error = repr(exc)
                    self.stopped = True
                    self.pending = None
                return

    def start(self):
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def handle(self):
                try:
                    super().handle()
                except OSError:
                    pass  # disconnect or server shutdown while reading headers

            def do_GET(self):
                path = self.path.split('?', 1)[0]
                if path in ('/', '/index.html'):
                    status, content, body = 200, 'text/html; charset=utf-8', owner.page
                elif path == '/status.json':
                    status, content, body = 200, 'application/json', json.dumps(owner.stats()).encode()
                elif path == '/frame.json':
                    with owner.cv:
                        body = owner.latest
                    status, content = (200 if body else 503), 'application/json'
                    body = body or b'{"waiting":true}'
                else:
                    status, content, body = 404, 'text/plain', b'Not found'
                try:
                    self.send_response(status)
                    self.send_header('Content-Type', content)
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (OSError, TimeoutError):
                    pass
        self.http = _Server((self.host, self.port), Handler)
        self.port = self.http.server_address[1]
        self.worker = threading.Thread(target=self._encode, name='preview-encode', daemon=True)
        self.http_thread = threading.Thread(target=self.http.serve_forever,
                                            kwargs={'poll_interval': .1}, name='preview-http', daemon=True)
        self.worker.start()
        self.http_thread.start()
        return self

    def close(self):
        with self.cv:
            self.stopped = True
            self.pending = None
            self.cv.notify_all()
        if self.http is not None:
            self.http.shutdown()
            self.http.close_clients()
            self.http.server_close()
        for thread in (self.worker, self.http_thread):
            if thread is not None:
                thread.join(timeout=3.)
        return self.stats()['threads_exited']
