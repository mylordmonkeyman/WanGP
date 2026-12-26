"""CPU/mock regression of the actual upstream VAE/graph APIs (no real GPU)."""
import ast
import contextlib
from dataclasses import dataclass
import math
from pathlib import Path
from types import SimpleNamespace as NS, ModuleType
import unittest
from unittest.mock import Mock, patch
import sys

import numpy as np
from shared.kernels import v100_runtime as rt, ltx25_integration as integ

ROOT = Path(__file__).resolve().parents[2]
HY = "models/hyvideo/vae/hunyuanvideo_15_vae.py"
LTX = "models/ltx2/ltx2.py"
VIDEO = "models/ltx2/ltx_core/model/video_vae/video_vae.py"
GRAPH = "mmgp/cuda_graphs.py"


def tree(path):
    return ast.parse((ROOT/path).read_text())


def extract(path, names, ns, cls=None):
    body=tree(path).body
    if cls is not None:
        body=next(n.body for n in body if isinstance(n,ast.ClassDef) and n.name==cls)
    nodes=[n for n in body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
    assert len(nodes)==len(names), (path,names)
    future=ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0)
    unit=ast.fix_missing_locations(ast.Module(body=[future,*nodes],type_ignores=[]))
    exec(compile(unit,path,"exec"),ns)
    return ns


class VaeBudgetTests(unittest.TestCase):
    def setUp(self):
        self.vmm = True
        self.allocated_elsewhere = 4 << 30
        self.cuda=NS(is_available=lambda:True,current_device=lambda:1,
                     mem_get_info=lambda:(20<<30,32<<30),memory_reserved=lambda:8<<30)
        self.torch=NS(cuda=self.cuda,device=lambda kind,index:NS(type=kind,index=index))
        self.ns = dict(torch=self.torch, allocator=NS(other_programs=lambda:self.allocated_elsewhere),
                       mmgp_vram_allocator=lambda:self.vmm, GIB=1<<30,
                       SHARES={1:0.75,2:0.5,3:1/3},AUTO_MARGIN=512<<20,AUTO_MARGIN_SHARE=0.1)
        extract("shared/image_vae/tiling.py",{"available_vram","vram_budget","estimate","choose_tile","largest_tile"},self.ns)
        self.tiling=NS(**{k:v for k,v in self.ns.items() if not k.startswith("__")})
        self.probe=Mock(return_value=False)  # SM70 uses upstream non-Triton cost path
        self.hy_ns=dict(torch=self.torch,tiling=self.tiling,mmgp_vram_allocator=lambda:self.vmm,
                        vae_ops=NS(replicate_conv_kernels=self.probe))
        extract(HY,{"_stream_tile"},self.hy_ns)
        extract(HY,{"get_VAE_tile_size"},self.hy_ns,cls="AutoencoderKLConv3D")
        klass=next(n for n in tree(HY).body if isinstance(n,ast.ClassDef) and n.name=="AutoencoderKLConv3D")
        attr={}
        for n in klass.body:
            if isinstance(n,ast.Assign) and any(x in ast.unparse(n.targets[0]) for x in ("STREAM_COSTS","STREAM_CHUNK","TILES, WEIGHTS")):
                exec(compile(ast.Module(body=[n],type_ignores=[]),HY,"exec"),attr)
        attr.pop("__builtins__",None)
        self.hy=NS(ffactor_spatial=16,ffactor_temporal=4,**attr)
        self.ltx_ns=extract(LTX,{"_LTX2VAEHelper","_normalize_tiling_size","_normalize_temporal_tiling_size","_normalize_temporal_overlap","_build_tiling_config"},
                            dict(tiling=self.tiling,mmgp_vram_allocator=lambda:self.vmm,math=math,
                                 LTX2_VAE_TEMPORAL_TILING_FPS=24.0))
        conf=extract("models/ltx2/ltx_core/model/video_vae/tiling.py",
                     {"SpatialTilingConfig","TemporalTilingConfig","TilingConfig"},
                     dict(dataclass=dataclass,__name__=__name__))
        self.ltx_ns.update(conf)
        self.ltx=self.ltx_ns["_LTX2VAEHelper"]()
        self.ltx.weights=(1.7,0.7)

    def test_auto_uses_available_vram_fixed_shares_do_not(self):
        self.assertAlmostEqual(self.tiling.vram_budget(0,32768)/(1<<30),25.2)
        self.assertEqual(self.tiling.vram_budget(2,32768),16<<30)
        self.allocated_elsewhere=12<<30
        self.assertAlmostEqual(self.tiling.vram_budget(0,32768)/(1<<30),18.0)
        self.assertEqual(self.tiling.vram_budget(2,32768),16<<30)

    def test_hunyuan_independent_tiles_reset_and_current_device(self):
        choose=self.hy_ns["get_VAE_tile_size"]
        cfg=choose(self.hy,0,32768,False,output_height=720,output_width=1280)
        self.assertEqual((self.hy.stream_tile,self.hy.encode_tile,self.hy.picture_tile),(0,0,0))
        self.assertEqual(cfg["tile_sample_min_size"],128)  # blended fallback only, not actual stream geometry
        self.probe.assert_called_with(NS(type="cuda",index=1))
        self.vmm=False
        choose(self.hy,3,32768,False,output_height=720,output_width=1280)
        self.assertGreater(self.hy.stream_tile,0)
        self.assertGreaterEqual(self.hy.picture_tile,0)
        self.assertNotEqual(self.hy.stream_tile,self.hy.encode_tile)
        self.cuda.is_available=lambda:False
        choose(self.hy,3,32768,False,output_height=720,output_width=1280)
        self.assertEqual((self.hy.stream_tile,self.hy.encode_tile,self.hy.picture_tile),(None,None,None))

    def test_ltx_independent_budget_and_temporal_geometry(self):
        size=self.ltx.get_VAE_tile_size(0,32768,False,720,1280)
        decode,encode=self.ltx.tile_latents
        self.assertNotEqual(decode,encode)
        config=self.ltx_ns["_build_tiling_config"]((2,size),24,self.ltx.tile_latents)
        self.assertEqual(config.spatial_config.decode_tile_latents,decode)
        self.assertEqual(config.spatial_config.encode_tile_latents,encode)
        self.assertEqual(config.temporal_config.tile_size_in_frames,64)
        self.assertGreater(config.temporal_config.tile_overlap_in_frames,0)
        self.vmm=False
        smaller=self.ltx.get_VAE_tile_size(3,32768,False,720,1280)
        self.assertLess(self.ltx.tile_latents[0],decode)
        self.assertLess(self.ltx.tile_latents[1],encode)
        self.assertEqual(smaller,256)

    def test_legacy_tile_flags_warning_only(self):
        cli=tree("shared/cli_args.py")
        fn=next(n for n in cli.body if isinstance(n,ast.FunctionDef) and n.name=="parse_wgp_args")
        add=next(n for n in fn.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                 and n.value.args and isinstance(n.value.args[0],ast.Constant)
                 and n.value.args[0].value=="--hunyuan15-vae-384")
        warn=next(n for n in fn.body if isinstance(n,ast.If) and "legacy Hunyuan VAE tile overrides" in ast.unparse(n))
        import os,argparse,io
        parser=argparse.ArgumentParser()
        ns=dict(add=parser.add_argument,argparse=argparse,os=os,sys=sys)
        exec(compile(ast.Module(body=[add],type_ignores=[]),"cli","exec"),ns)
        for argv,env,expected in (([],{},False),(["--hunyuan15-vae-384"],{},True),
                                  (["--no-hunyuan15-vae-384"],{},True),
                                  ([],{"HUNYUAN15_P3C_TRACE":"1"},True)):
            with patch.dict(os.environ,env,clear=True), contextlib.redirect_stderr(io.StringIO()) as out:
                ns["args"]=parser.parse_args(argv)
                exec(compile(ast.Module(body=[warn],type_ignores=[]),"cli","exec"),ns)
                self.assertEqual("ignored" in out.getvalue(),expected)
        self.assertNotIn("hunyuan15_vae_384",(ROOT/"wgp.py").read_text())

    def test_main_budget_uses_current_logical_gpu(self):
        fn=next(n for n in tree("wgp.py").body if isinstance(n,ast.FunctionDef) and n.name=="generate_media")
        calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=="torch.cuda.get_device_properties"]
        self.assertGreaterEqual(len(calls),2)
        self.assertTrue(all(n.args and isinstance(n.args[0],ast.Constant) and n.args[0].value is None for n in calls))


class GraphScopeTests(unittest.TestCase):
    def test_actual_mmgp_scope_gate_blocks_pool_and_block_before_lookup(self):
        pending=object()
        graphs=Mock(disabled=None,suspended=False)
        graphs.scratch_ready.return_value=True
        graphs.ready.return_value=True
        graphs.pooled.return_value="pooled"
        graphs.free_buffer.return_value="static"
        allocator=NS(active="vmm")
        mmgp=ModuleType("mmgp")
        mmgp.allocator=allocator
        ns=dict(contextlib=contextlib,_scope=NS(depth=0,blocked=None),_PENDING=pending,
                _gates=[],_reported=set(),tqdm=NS(write=Mock()),_graphs=lambda owner:graphs,
                _recording_here=lambda:False,diagnostics=NS(enabled=False),__package__="mmgp")
        names={"scope","_gated","register_gate","is_enabled","free_buffer","pooled"}
        extract(GRAPH,names,ns)
        extract(GRAPH,{"_call"},ns,cls="BlockGraphs")
        # Use actual shared predicate, with mocked configured kernel family and
        # native cache state (no library imports/build).
        from shared.kernels import v100_runtime as rt
        import shared.kernels as kernels
        model=rt.Model("ltx2_25_22B_distilled",rt.LTX_ARCH,"distilled","int8_convrot")
        backend=NS(v100_candidate_allowed=lambda c:c.candidate_mode!="off",v100_selective_allowed=lambda c:c.fp16_enabled)
        native=NS(native_failure_cached=lambda c:False)
        with patch.dict(sys.modules,{"mmgp":mmgp}),patch.object(kernels,"int8_backend",backend,create=True),patch.object(kernels,"ltx25_cublas_sm70",native,create=True),patch.object(rt,"inspect_device",return_value=rt.Device("cuda",1,(7,0))):
            ns["register_gate"](integ._candidate_graph_gate)
            ns["register_gate"](integ._candidate_graph_gate)
            self.assertEqual(len(ns["_gates"]),1)
            with rt.request_scope(model,"cuda:1",config=rt.RuntimeConfig(),owner=object()):
                with rt.denoising_stage("stage2"),ns["scope"]():
                    self.assertFalse(ns["is_enabled"]("root"))
                    self.assertIsNone(ns["free_buffer"]("root",(2,),None,None))
                    self.assertEqual(ns["pooled"]("root",lambda:"eager"),"eager")
                    self.assertEqual(ns["_call"](graphs,"block",lambda:"eager",(),{}),"eager")
                    graphs.ready.assert_not_called()
                    graphs.pooled.assert_not_called()
                    graphs.free_buffer.assert_not_called()
                with ns["scope"]():  # outside denoising: ordinary graph pool eligibility restored
                    self.assertTrue(ns["is_enabled"]("root"))
                    self.assertEqual(ns["pooled"]("root",lambda:"eager"),"pooled")
            self.assertEqual(ns["_scope"].depth,0)

    def test_chunker_remains_upstream_and_graph_keyed(self):
        model=(ROOT/"models/ltx2/ltx_core/model/transformer/model.py").read_text()
        self.assertIn("attention_kit.plan_extreme",model)
        self.assertIn("with self._plan_extreme(video), cuda_graphs.scope()",model)
        self.assertIn("attention_kit.chunker, kernel_policy.precision", (ROOT/"wgp.py").read_text())
        self.assertNotIn("chunker =", (ROOT/"shared/kernels/ltx25_integration.py").read_text())


class ArrayTensor:
    """Minimal tensor stand-in for the real LTX output collector / RAM sink."""
    def __init__(self, a): self.a=np.asarray(a)
    @property
    def shape(self): return self.a.shape
    @property
    def dtype(self): return self.a.dtype
    @property
    def device(self): return "cpu"
    @property
    def is_cuda(self): return False
    def numpy(self): return self.a
    def __getitem__(self,item): return ArrayTensor(self.a[item])
    def permute(self,*axes): return ArrayTensor(self.a.transpose(axes))
    def copy_(self,other): np.copyto(self.a,other.a,casting="unsafe");return self


class StreamingTests(unittest.TestCase):
    def test_ltx_ram_sink_exact_patch_coverage_and_cancellation(self):
        torch=NS(uint8=np.dtype("uint8"),float16=np.dtype("float16"),empty=lambda shape,dtype,device:ArrayTensor(np.empty(shape,dtype=dtype)),
                 inference_mode=lambda enabled:contextlib.nullcontext(),from_numpy=ArrayTensor)
        writer=Mock()
        transfer=NS(RamWriter=Mock(return_value=contextlib.nullcontext(writer)),
                    ram_copy_=lambda a,b:a.copy_(b),copy_=lambda a,b:a.copy_(b))
        ns=extract(VIDEO,{"decode_video_to_tensor"},dict(torch=torch,np=np,transfer=transfer,
             VideoLatentShape=NS(from_torch_shape=lambda shape:NS(upscale=lambda factors:NS(frames=5,height=2,width=4)))))
        decode=ns["decode_video_to_tensor"]
        latent=ArrayTensor(np.zeros((1,2,2,1,1)))
        def tiled_decode(latent, config, sink, interrupt):
            for frame in (0,3):
                n=min(3,5-frame)
                for col in (0,2):
                    if interrupt and interrupt():return False
                    data=np.full((1,3,n,2,2),frame+col,dtype=np.uint8)
                    sink(frame,slice(0,2),slice(col,col+2),ArrayTensor(data))
            return True
        decoder=NS(video_downscale_factors=None,tiled_decode=tiled_decode)
        result=decode(latent,decoder,tiling_config=object(),expected_frames=5,expected_height=2,expected_width=4)
        self.assertEqual(result.shape,(5,2,4,3))
        np.testing.assert_array_equal(result.a[:3,:,:2],0)
        np.testing.assert_array_equal(result.a[3:,:,2:],5)
        transfer.RamWriter.assert_called_with("decoded video",depth=64,max_bytes=256<<20)
        self.assertIsNone(decode(latent,decoder,tiling_config=object(),interrupt_check=lambda:True))

    def test_ltx_collector_241_frame_order_crop_and_iterator_close(self):
        torch=NS(is_tensor=lambda a:isinstance(a,ArrayTensor),
                 empty=lambda shape,dtype,device:ArrayTensor(np.empty(shape,dtype=dtype)),
                 tensor=ArrayTensor)
        collect=extract(LTX,{"_collect_video_chunks"},dict(torch=torch))["_collect_video_chunks"]
        closed=[]
        def chunks():
            try:
                for start in range(0,241,17):
                    n=min(17,241-start)
                    yield ArrayTensor(np.broadcast_to(np.arange(start,start+n,dtype=np.uint8)[:,None,None,None],(n,3,4,3)))
            finally:closed.append(True)
        result=collect(chunks(),expected_frames=241,expected_height=2,expected_width=3)
        self.assertEqual(result.shape,(3,241,2,3))
        np.testing.assert_array_equal(result.a[0,:,0,0],np.arange(241,dtype=np.uint8))
        self.assertEqual(closed,[True])
        self.assertIsNone(collect(chunks(),expected_frames=241,interrupt_check=lambda:True))
        self.assertEqual(closed,[True,True])

    def test_hunyuan_streamed_decode_writes_byte_patches_to_ram(self):
        torch=NS(empty=lambda shape,dtype,device:ArrayTensor(np.empty(shape,dtype=dtype)))
        writes=[]
        writer=NS(write=lambda target,piece:(writes.append(piece.shape),target.copy_(piece)))
        transfer=NS(RamWriter=Mock(return_value=contextlib.nullcontext(writer)))
        progress=Mock(return_value=contextlib.nullcontext())
        decode=extract(HY,{"streamed_decode"},dict(torch=torch,transfer=transfer,vae_decoding_progress=progress),
                       cls="AutoencoderKLConv3D")["streamed_decode"]
        class Decoder:
            conv_out=NS(conv="conv")
            def stream_shape(self,z):return 5,2,4
            def __call__(self,z,stream):
                tile,chunk,sink=stream
                for frame in (0,3):
                    n=min(3,5-frame)
                    for col in (0,2):
                        sink(frame,slice(0,2),slice(col,col+2),
                             ArrayTensor(np.full((1,3,n,2,2),frame+col,dtype=np.float32)))
        out=decode(NS(decoder=Decoder()),ArrayTensor(np.zeros((1,2,2,1,2))),1,1,
                   to_ram=lambda piece:ArrayTensor(piece.a.astype(np.uint8)))
        self.assertEqual(out.shape,(1,3,5,2,4))
        self.assertEqual(out.dtype,np.dtype("uint8"))
        self.assertEqual(len(writes),4)
        np.testing.assert_array_equal(out.a[:,:,:3,:,:2],0)
        np.testing.assert_array_equal(out.a[:,:,3:,:,2:],5)
        transfer.RamWriter.assert_called_once_with("decoded video",depth=64,max_bytes=256<<20)
        progress.assert_called_once_with(4,"conv")

    def test_hunyuan_final_video_bytes_and_own_vae_dtype(self):
        pipeline=tree("models/hyvideo/diffusion/pipelines/pipeline_hunyuan_video.py")
        text=ast.unparse(pipeline)
        self.assertIn("to_ram = float_to_video_bytes if latents.shape[2] > 1 else torch.Tensor.float",text)
        self.assertIn("vae_dtype = self.vae._model_dtype",text)
        self.assertIn("generator=generator, to_ram=to_ram",text)
        vae=(ROOT/HY).read_text()
        self.assertIn('device="cpu" if to_ram is not None else piece.device',vae)
        self.assertIn('transfer.RamWriter("decoded video", depth=64, max_bytes=256 << 20)',vae)


if __name__=="__main__":
    unittest.main()
