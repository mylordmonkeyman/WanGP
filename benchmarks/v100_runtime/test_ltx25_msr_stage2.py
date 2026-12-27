import unittest
from unittest.mock import Mock
from shared.utils.loras_mutipliers import parse_loras_multipliers
from shared.utils.ltx25_msr_stage2 import CASES,LORA,audit_stage,validate_loaded,verify_stage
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
