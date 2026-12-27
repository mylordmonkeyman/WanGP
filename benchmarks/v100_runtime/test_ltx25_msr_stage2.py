import unittest
from unittest.mock import Mock
from shared.utils.loras_mutipliers import parse_loras_multipliers
from shared.utils.ltx25_msr_stage2 import CASES,LORA,LATENT_SIGMAS,DFR_CASES,DFR_LORA,DFR_POSITIONS,audit_stage,validate_loaded,verify_stage,phase_switch,dfr_stage2_positions,dfr_stage2_sigmas,stage2_steps
from scripts.ltx25_msr_stage2_compare import settings_for,verify_log


class Stage2Test(unittest.TestCase):
    def base(self):
        return dict(model_type="ltx2_25_22B_distilled",video_length=121,
                    num_inference_steps=8,resolution="832x480",seed=42,prompt="A woman walking")

    def test_native_parser_and_schedule(self):
        for mode in ("all","late"):
            opts=settings_for(self.base(),mode)
            self.assertEqual(opts["guidance_phases"],2)
            self.assertEqual(opts["activated_loras"],[LORA])
            first,slists,error=parse_loras_multipliers(opts["loras_multipliers"],1,8,nb_phases=2)
            self.assertFalse(error)
            self.assertEqual(first,[0.])
            self.assertEqual(verify_stage(mode,slists,1,8),[0.]*8)
            self.assertEqual(verify_stage(mode,slists,2,3),[1.]*3 if mode=="all" else [0.,1.,1.])
            updater=Mock()
            audit_stage(mode,slists,2,3,updater)
            updater.assert_called_once()
            validate_loaded(mode,["/qualified/"+LORA],1)

    def test_native_stage3_schedule(self):
        opts=settings_for(self.base(),"latent")
        self.assertEqual(opts["activated_loras"],[LORA])
        first,slists,error=parse_loras_multipliers(opts["loras_multipliers"],1,8,nb_phases=2)
        self.assertFalse(error)
        self.assertEqual(first,[0.])
        self.assertEqual(verify_stage("latent",slists,1,8),[0.]*8)
        self.assertEqual(verify_stage("latent",slists,2,3),[0.]*3)
        self.assertEqual(verify_stage("latent",slists,3,2),[1.]*2)
        self.assertEqual(phase_switch("latent",2,3),3)
        self.assertEqual(phase_switch("latent",3,2),0)
        validate_loaded("latent",[LORA],1)
        with self.assertRaises(ValueError):
            verify_stage("all",slists,3,2)
        with self.assertRaises(ValueError):
            verify_stage("latent",slists,3,3)

    def test_native_stage3_log_contract(self):
        log=("\n".join(
            [f"[LTX25_MSR_STAGE2_TEST] case=latent stage={stage} schedule={schedule}"
             for stage,schedule in ((1,[0.]*8),(2,[0.]*3),(3,[1.]*2))]
            + [f"[LTX25_MSR_LATENT] input=(1, 128, 16, 14, 26) sigmas={list(LATENT_SIGMAS)} anchor=first-latent audio=frozen vae_roundtrips=0",
               "[LTX25_MSR_LATENT] completed seconds=12.3 anchor=verified audio=original",
               "[WAN2GP][LTX2][bench] transformer pass1: 30.000s (8 calls)",
               "[WAN2GP][LTX2][bench] transformer pass2: 20.000s (3 calls)",
               "[WAN2GP][LTX2][bench] transformer pass3: 23.000s (2 calls)",
               "Queue completed: 1/1 tasks in 2m 10s"]))
        self.assertEqual(verify_log(log,"latent")["stage3_transformer_seconds"],23.)
        for a,b in (("anchor=verified","anchor=unverified"),("audio=original","audio=changed"),
                    ("(2 calls)","(3 calls)"),("[1.0, 1.0]","[0.0, 1.0]")):
            with self.assertRaises(RuntimeError):
                verify_log(log.replace(a,b),"latent")

    def test_dfr_schedule_and_decoder_selection(self):
        for mode in DFR_CASES:
            opts=settings_for(self.base(),mode)
            self.assertEqual(opts["activated_loras"],[DFR_LORA])
            self.assertEqual(opts["config"], "vae=NAD Diffusion Decoder" if mode=="dfr-nad" else "")
            first,slists,error=parse_loras_multipliers(opts["loras_multipliers"],1,8,nb_phases=2)
            self.assertFalse(error)
            self.assertEqual(first,[0.])
            self.assertEqual(verify_stage(mode,slists,1,8),[0.]*8)
            self.assertEqual(verify_stage(mode,slists,2,stage2_steps(mode)),[0.5]*stage2_steps(mode))
            validate_loaded(mode,[DFR_LORA],1)
            with self.assertRaises(ValueError):
                validate_loaded(mode,[LORA],1)
            with self.assertRaises(ValueError):
                verify_stage(mode,slists,3,2)

    def test_dfr_log_requires_both_keyframe_stages_and_requested_decoder(self):
        for mode in DFR_CASES:
            decoder = "nad-keyframes" if mode=="dfr-nad" else "standard"
            positions = dfr_stage2_positions(mode)
            count = len(positions)
            steps = stage2_steps(mode)
            sigmas = dfr_stage2_sigmas(mode, [0.85, 0.725, 0.4219, 0.0])
            fast_markers = [] if mode in ("dfr", "dfr-nad") else [
                f"[LTX25_DFR_FAST] stage=2 positions={list(positions)} steps={steps} sigmas={sigmas}"]
            log="\n".join(fast_markers + [
                f"[LTX25_MSR_STAGE2_TEST] case={mode} stage=1 schedule={str([0.]*8)}",
                f"[LTX25_MSR_STAGE2_TEST] case={mode} stage=2 schedule={[0.5]*steps}",
                f"[LTX25_DFR] stage=1 positions={list(DFR_POSITIONS)}",
                "[LTX25_DFR] stage=1 planes=5 verified",
                f"[LTX25_DFR] stage=2 reference=half-res downscale=2 seeded_planes={count} sampler=ancestral",
                f"[LTX25_DFR] stage=2 planes={count} verified decode={decoder} audio=stage1",
                "[WAN2GP][LTX2][bench] transformer pass1: 30.000s (8 calls)",
                f"[WAN2GP][LTX2][bench] transformer pass2: 20.000s ({steps} calls)",
                "Queue completed: 1/1 tasks"
            ])
            self.assertEqual(verify_log(log,mode)["stage2_transformer_seconds"],20.)
            with self.assertRaises(RuntimeError):
                verify_log(log.replace(f"seeded_planes={count}","seeded_planes=0"),mode)
            with self.assertRaises(RuntimeError):
                verify_log(log.replace(f"decode={decoder}","decode=unknown"),mode)
            with self.assertRaises(RuntimeError):
                verify_log(log.replace(f"({steps} calls)","(4 calls)"),mode)


    def test_fast_variants(self):
        source = [0.85, 0.725, 0.4219, 0.0]
        for mode, steps, positions in (
            ("dfr", 3, DFR_POSITIONS),
            ("dfr-nad", 3, DFR_POSITIONS),
            ("dfr-2step", 2, DFR_POSITIONS),
            ("dfr-sparse", 3, (24, 72, 120)),
            ("dfr-fast", 2, (24, 72, 120)),
        ):
            self.assertEqual(stage2_steps(mode), steps)
            self.assertEqual(dfr_stage2_positions(mode), positions)
            self.assertEqual(dfr_stage2_sigmas(mode, source),
                             source if steps == 3 else [source[0], source[2], 0.0])
            self.assertEqual(source, [0.85, 0.725, 0.4219, 0.0])
        for bad in ([1, .5, 0], [1, .3, .5, 0], [1, .5, .3, .1]):
            with self.assertRaises(ValueError):
                dfr_stage2_sigmas("dfr-fast", bad)

    def test_control(self):
        opts=settings_for(self.base(),"control")
        self.assertEqual(opts["activated_loras"],[])
        validate_loaded("control",[],0)
        self.assertEqual(verify_stage("control",None,1,8),[0.]*8)
        self.assertEqual(verify_stage("control",None,2,3),[0.]*3)

    def test_wrong_schedules_and_adapters(self):
        _,slists,_=parse_loras_multipliers("1",1,8,nb_phases=2)
        with self.assertRaises(ValueError):
            verify_stage("all",slists,1,8)
        with self.assertRaises(ValueError):
            verify_stage("all",slists,2,4)
        with self.assertRaises(ValueError):
            validate_loaded("all",[],0)
        with self.assertRaises(ValueError):
            validate_loaded("all",[LORA],0)
        with self.assertRaises(ValueError):
            settings_for(dict(self.base(),activated_loras=["other"]),"all")

    def test_log_contract(self):
        log=("[LTX25_MSR_STAGE2_TEST] case=late stage=1 schedule="+str([0.]*8)+"\n"
             "[LTX25_MSR_STAGE2_TEST] case=late stage=2 schedule=[0.0, 1.0, 1.0]\n"
             "[WAN2GP][LTX2][bench] transformer pass1: 30.000s (8 calls)\n"
             "[WAN2GP][LTX2][bench] transformer pass2: 20.000s (3 calls)\n"
             "Queue completed: 1/1 tasks in 1m 46s")
        self.assertEqual(verify_log(log,"late")["stage2_transformer_seconds"],20.)
        with self.assertRaises(RuntimeError):
            verify_log(log.replace("(3 calls)","(4 calls)"),"late")
        with self.assertRaises(RuntimeError):
            verify_log(log.replace("[0.0, 1.0, 1.0]","[1.0, 1.0, 1.0]"),"late")


if __name__=="__main__":
    unittest.main()
