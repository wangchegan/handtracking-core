from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
"""Exercise production orchestration with fake SDK/camera, not performance claims."""
import contextlib
import io
import json
import signal
import socket
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
SOURCE=Path(__file__).resolve().parents[1]
if not (SOURCE/"perf_pipeline").is_dir():
    SOURCE=SOURCE/"x5_calib_capture"
sys.path.insert(0,str(SOURCE))
import run_hand_pipeline_perf as pipeline
from perf_pipeline import model_adapters as adapters
from perf_pipeline import mano_cpu
from perf_pipeline import preview as preview_module


class FakeEngine:
    missing_depth=False
    interrupt_on_wait=False
    def __init__(self,path,slots=4):
        self.name=Path(path).name
        self.slots=slots
        self.submitted=0
        self.live=set()
        self.faulted=False
        self.close_report={}
    @property
    def pending(self): return len(self.live)
    def info(self): return {"inputs":[],"outputs":[],"model_name":self.name}
    def slot_report(self): return []
    def last_wait_stats(self): return {}
    def try_submit(self,inputs):
        if self.name=="depth" and self.missing_depth: return None
        if len(self.live)>=self.slots: return None
        self.submitted+=1
        self.live.add(self.submitted)
        return self.submitted
    def wait(self,token):
        time.sleep(.003)
        self.live.remove(token)
        if self.interrupt_on_wait:
            FakeEngine.interrupt_on_wait=False
            signal.getsignal(signal.SIGINT)(signal.SIGINT,None)
        return [np.zeros(64,np.float32),np.zeros(2,np.float32),np.zeros(63,np.float32)]
    def close(self,*args):
        self.close_report={"released":len(self.live),"wait_timeouts":0}
        self.live.clear()


class Adapter:
    def __init__(self,engine,*args):
        self.engine=engine
        self.stats=adapters.ModelStats()
        self.in_w=self.out_w=self.in_h=self.out_h=4
        self.ch=self.scale_h=1
        self.backend_id="fake"
        self.disp_scale_known=False
    def submit(self,*inputs): return self.engine.try_submit(inputs)
    def sample_from_raw(self,*args): return 10.,{"depth_numeric_valid":True}
    def decode(self,outs): return np.zeros(39,np.float32)
    split_params=staticmethod(adapters.ManoAdapter.split_params)


class Tracker:
    def __init__(self,*a,**kw): pass
    def update(self,*a):
        kp=np.zeros((21,3),np.float32)
        return [{"tid":i,"is_right":i,"score":1.,"observed":{"L":True,"R":True},
                 "boxL":[0,0,2,2],"boxR":[0,0,2,2],"kpL":kp,"kpR":kp} for i in (0,1)]


class Mano:
    def forward(self,**kw): return np.zeros((778,3),np.float32),np.zeros((21,3),np.float32)
    mirror_points=staticmethod(mano_cpu.ManoModel.mirror_points)
    mirror_rotation=staticmethod(mano_cpu.ManoModel.mirror_rotation)
    def hand_center(self,j): return j.mean(axis=0)
    def root_rotation_matrix(self,r): return np.eye(3)
    def joint_rotations(self,a): return np.zeros((15,3,3))


class DistinctFinalMano(Mano):
    def __init__(self): self.calls = 0
    def forward(self, **kw):
        self.calls += 1
        verts, joints = super().forward(**kw)
        if self.calls % 2 == 0:
            joints[:, 2] = .02  # second forward differs from the solver's local joints
        return verts, joints


class PipelineTests(unittest.TestCase):
    def run_case(self,window,missing=False,inject=False,reader=False,interrupt=False,reuse=False,overlap=False,preview=False):
        with tempfile.TemporaryDirectory() as temp:
            rendered = []
            def encode_preview(packet, *unused):
                rendered.append(packet)
                return b'jpeg-test'
            d=Path(temp)
            np.savez(d/"anchors.npz",anchor=np.zeros((2,1)),stride=np.ones(1))
            frame=np.zeros((1,6,4),np.uint8)
            np.savez(d/"replay.npz",n=1,lb_l=frame,lb_r=frame,full_l=frame,full_r=frame,
                     meta_l=np.array([[1,0,0]]),meta_r=np.array([[1,0,0]]))
            modules={"hbrt_engine_perf":types.SimpleNamespace(Engine=FakeEngine,__file__="fake-sdk"),
                     "online_matching":types.SimpleNamespace(HandTracker=Tracker,EpipolarPrior=object),
                     "roi_center_depth":types.SimpleNamespace(hand_center_2d=lambda *a:(1,1,21),_rect=lambda *a:(0,0,2)),
                     "capture_calib_frames":types.SimpleNamespace(StereoCamera=object,DEFAULT_BRIDGE="fake"),
                     "run_yolo_headsplit_live":types.SimpleNamespace(letterbox_nv12=lambda view,*a:(view,1.,0.,0.),postprocess=lambda *a:([],[],[],[]))}
            argv=["pipeline","--source","replay","--stage","full","--depth-scope","shared_frame",
                  "--width","4","--height","4","--imgsz","4","--window",str(window),
                  "--replay-hz","500","--warmup-seconds","0.05","--duration-seconds","0.15",
                  "--anchors",str(d/"anchors.npz"),"--replay-bundle",str(d/"replay.npz"),
                  "--yolo-bin","yolo","--depth-bin","depth","--mano-bin","mano", "--mano-assets","fake",
                  "--output",str(d/"out")]
            if inject: argv += ["--inject-finisher-exception","3"]
            if reader: argv += ["--source","reader_fault","--stage","full" if overlap else "yolo","--inject-reader-exception","1","--stop-readers-after-load"]
            FakeEngine.missing_depth=missing
            if reuse:
                argv += ["--reuse-inputs", "--timeline"]
            if overlap:
                argv += ["--overlap-inputs", "--timeline"]
            if preview:
                # Local host has no OpenCV; image encoding is a separate board test.
                modules['cv2'] = types.SimpleNamespace(setNumThreads=lambda n: None)
                with socket.socket() as sock:
                    sock.bind(('127.0.0.1', 0))
                    port = sock.getsockname()[1]
                argv += ['--stream', str(port), '--stream-host', '127.0.0.1', '--preview-fps', '30']
            FakeEngine.interrupt_on_wait=interrupt
            with patch.dict(sys.modules,modules),patch.object(sys,"argv",argv), contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(adapters,"YoloAdapter",Adapter),patch.object(adapters,"DepthAdapter",Adapter), \
                 patch.object(adapters,"ManoAdapter",Adapter),patch.object(mano_cpu,"load_mano",lambda *a:DistinctFinalMano() if preview else Mano()), \
                 patch.object(preview_module, 'render_packet', encode_preview):
                if interrupt or inject:
                    with self.assertRaises(SystemExit) as exit_status:
                        pipeline.main()
                    self.assertEqual(exit_status.exception.code,2)
                else:
                    pipeline.main()
            summary=json.loads((d/"out/summary.json").read_text())
            if preview:
                self.assertTrue(summary['preview']['enabled'])
                if not interrupt:
                    self.assertGreater(summary['preview']['published'], 0)
                self.assertTrue(summary['preview']['threads_exited'])
                self.assertIsNone(summary['preview']['error'])
                if not interrupt:
                    self.assertEqual(summary['preview']['last_hand_count'], 0 if missing else 2)
                events = {e['pair_id']: e for e in map(json.loads, (d/'out/events.jsonl').read_text().splitlines())
                          if e.get('kind') == 'frame'}
                for packet in rendered:
                    for hand in packet['hands']:
                        event_hand = next(h for h in events[packet['pair_id']]['hands'] if h['tid'] == hand['tid'])
                        self.assertEqual(hand['joints'][0], event_hand['wrist_world'])
            if overlap:
                spans = [json.loads(line) for line in (d/"out/timeline.jsonl").read_text().splitlines()]
                prepared = [x for x in spans if x.get("stage") == "depth_input_right"]
                self.assertGreater(len(prepared), 0)
                for event in prepared:
                    frame = [x for x in spans if x.get("pair_id") == event["pair_id"]]
                    yolo = [x for x in frame if x.get("stage") == "wait" and x.get("model") == "yolo"]
                    self.assertLessEqual(event["end_ns"], min(x["start_ns"] for x in yolo))
                    depth = [x for x in frame if x.get("stage") == "submit" and x.get("fields",{}).get("model") == "depth"]
                    crop = [x for x in frame if x.get("stage") == "mano_crop"]
                    if depth and crop: self.assertLessEqual(depth[0]["end_ns"], crop[0]["start_ns"])
            self.assertEqual(summary["admission"]["active_frames"],0)
            self.assertLessEqual(summary["admission"]["active_frames_peak"],window)
            self.assertTrue(summary["token_accounting"]["balanced"])
            self.assertEqual(summary["admission"]["pending_tokens"],0)
            self.assertTrue((d/"out/resources.jsonl").exists())
            if not missing and not reader and not interrupt and not inject:
                self.assertGreater(summary["coverage"]["successful_hand_results"],0)
            if not inject:
                self.assertTrue(summary["closure"]["balanced_admit_to_emit"])
            self.assertEqual(summary["latency_ms"]["n"],summary["counters_window"].get("emitted_in_window",0))
            return summary
    def test_serial(self): self.run_case(1)
    def test_pipeline(self): self.run_case(2)
    def test_preview_uses_final_geometry_and_closes(self): self.run_case(2,preview=True)
    def test_preview_missing_depth_does_not_draw_success(self): self.run_case(2,preview=True,missing=True)
    def test_preview_sigint_drains_and_exits(self): self.run_case(2,preview=True,interrupt=True)
    def test_reused_inputs_and_timeline(self): self.run_case(2,reuse=True)
    def test_reused_inputs_finisher_fault(self): self.run_case(2,reuse=True,inject=True)
    def test_overlap_preserves_contract_and_order(self): self.run_case(2,reuse=True,overlap=True)
    def test_flat_reader_frame_overlap_reaches_reader_fault(self):
        s=self.run_case(2,reader=True,overlap=True)
        self.assertEqual(s["counters_total"].get("reader_exceptions"),2)
        self.assertEqual(s["counters_total"].get("producer_exception",0),0)
    def test_depth_missing_not_success(self):
        s=self.run_case(2,missing=True)
        self.assertEqual(s["coverage"]["successful_hand_results"],0)
        self.assertGreater(s["coverage"]["failed_hand_tasks"],0)
    def test_finisher_exception_reclaimed(self):
        s=self.run_case(2,inject=True)
        self.assertEqual(s["counters_total"].get("finish_exception"),1)
        self.assertIsNotNone(s["admission"]["fault"], "finisher failure must stop admission")
        self.assertFalse(s["conclusions"]["measurement_complete"])
    def test_reader_fault_not_suppressed_by_replay_stop_flag(self):
        s=self.run_case(1,reader=True)
        self.assertEqual(s["counters_total"].get("reader_exceptions"),2)
        self.assertFalse(s["conclusions"]["measurement_complete"])
    def test_interrupt_at_native_wait_return_preserves_token_accounting(self):
        s=self.run_case(2,interrupt=True)
        self.assertEqual(s["admission"]["fault"],"interrupted")
        self.assertEqual(s["admission"]["active_frames"],0)
        self.assertTrue(s["token_accounting"]["balanced"])


if __name__=="__main__": unittest.main(verbosity=2)
