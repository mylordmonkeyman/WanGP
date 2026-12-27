import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from shared.utils.ltx25_msr_faces import decide_route, scan_source_faces
from scripts import ltx25_msr_chain as chain


def sample(detections=None):
    return [(i,[] if detections is None else detections(i)) for i in range(0,121,6)]


def face(x=350,y=70,w=80,score=6):
    return ((x,y,w,w),"frontal",score)


class TestFaceRoute(unittest.TestCase):
    def decide(self, obs, prompt="A sailboat on a lake", skip=True):
        return decide_route(obs,121,832,448,prompt,skip)

    def test_empty_skip_and_guards(self):
        self.assertEqual(self.decide(sample())["route"],"skip")
        for prompt in ("A woman in a park","A crowd at a market",""):
            self.assertEqual(self.decide(sample(),prompt)["route"],"full")
        self.assertEqual(self.decide(sample(),skip=False)["route"],"full")
        self.assertEqual(self.decide([])["route"],"full")
        self.assertEqual(self.decide(sample()[:-1])["route"],"full")

    def test_single_weak_false_positive(self):
        obs=sample(lambda i:[face(score=3.7)] if i==84 else [])
        self.assertEqual(self.decide(obs)["route"],"skip")

    def test_credible_but_intermittent(self):
        obs=sample(lambda i:[face()] if i==60 else [])
        self.assertEqual(self.decide(obs)["route"],"full")
        obs=sample(lambda i:[face(score=2)] if i in (54,60) else [])
        self.assertEqual(self.decide(obs)["route"],"full")

    def test_stable_roi(self):
        obs=sample(lambda i:[face(x=300+i//3)])
        result=self.decide(obs,"A woman walking")
        self.assertEqual(result["route"],"roi")
        self.assertEqual(result["tracked_frames"],21)
        x,y,w,h=result["box"]
        self.assertEqual((w%64,h%64),(0,0))
        self.assertLessEqual(x,300-48)
        self.assertGreaterEqual(x+w,340+80+48)

    def test_second_prominent_face(self):
        obs=sample(lambda i:[face(),face(x=700,w=90)])
        self.assertEqual(self.decide(obs,"Two people walking")["route"],"full")

    def test_isolated_worker_failure_and_prompt_guard(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            source=root/"source.mp4"
            source.touch()
            fake=SimpleNamespace(stdout=json.dumps(dict(policy="face_route_v1",route="skip",
                                                      box=None,reason="test")))
            with patch.dict(os.environ,{"WAN2GP_LTX25_MSR_FACE_PYTHONPATH":str(root)}), \
                 patch("subprocess.run",return_value=fake):
                self.assertEqual(scan_source_faces(source,None,832,448,"A boat",True)["route"],"skip")
                self.assertEqual(scan_source_faces(source,None,832,448,"A woman",True)["route"],"full")
                self.assertEqual(scan_source_faces(source,None,832,448,"A boat",False)["route"],"full")
            with patch.dict(os.environ,{"WAN2GP_LTX25_MSR_FACE_PYTHONPATH":str(root/"missing")}):
                self.assertEqual(scan_source_faces(source,None,832,448,"A boat",True)["route"],"full")

    def test_skip_chain_is_byte_identical(self):
        class Model:
            pass
        model=Model()
        with TemporaryDirectory() as d:
            root=Path(d)
            settings=root/"settings.json"
            settings.write_text(json.dumps(dict(model_type=chain.MODEL,prompt="A boat",
                                  seed=1,video_length=121,resolution="832x480",
                                  num_inference_steps=8,output_filename="msr-source")))
            job=root/"render"
            job.mkdir()
            args=SimpleNamespace(offline=True,output_dir=str(job),process=str(settings))
            state={"gen":{}}
            cfg=dict(keep_models_loaded=True,keep_loras_loaded="on")
            calls=[]
            def process(queue,state,retain_for_followup=False):
                calls.append(retain_for_followup)
                (job/"msr-source.mp4").write_bytes(b"original video bytes")
                return True
            def prep(*args):
                (job/"roi.json").write_text(json.dumps(dict(face_decision=dict(route="skip"))))
                return {"frames":121},[],[],[]
            with patch.dict(os.environ,{"WAN2GP_LTX25_MSR_ROI":"auto-skip","WAN2GP_LTX25_MSR_DIRECT":"1"},clear=True), \
                 patch.object(chain,"prepare_followup",side_effect=prep):
                self.assertTrue(chain.run_chain([1],state,args,cfg,None,process,lambda:model))
            self.assertEqual(calls,[True])
            self.assertEqual((job/"msr-source.mp4").read_bytes(),(job/"msr-adaptive-chained.mp4").read_bytes())
            metrics=json.loads((job/"benchmark.json").read_text())
            self.assertTrue(metrics["msr_skipped"])
            self.assertEqual(metrics["msr_queue_wall_seconds"],0)
            self.assertNotIn("_ltx25_msr_retain",state["gen"])


if __name__=="__main__":
    unittest.main()
