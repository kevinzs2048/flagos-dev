"""End-to-end Qwen3.6-35B-A3B (`qwen35moe`, Q4_K, 4L = 1/10 of 40L) adaptation, shared-DSP-session
HexagonPipelineBackend verification, accuracy check, and head-to-head benchmark vs llama.cpp HTP0.

Modes:
  compile (x64 Prism venv): compiles 2 parts (layers 0-1 prefix, layers 2-3 suffix) for decode + prefill(256)
                            and links all 4 programs into ONE shared DSP library `lib35b_shared.so`.
  bench   (ARM64 venv):     signs library, loads via HexagonPipelineBackend(..., session_groups=[[0, 1]]),
                            verifies accuracy vs CPU TorchEvaluator, and benchmarks tg32 + pp256 + pp4096.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT = Path(r"C:\Users\hj\fm-v81")
GGUF_PATH = OUT / "shared_35b_a3b_4l_q4_k.gguf"
WORK = OUT / "art_35b_4l"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"


def compile_all():
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    WORK.mkdir(parents=True, exist_ok=True)
    ckpt = GGUFCheckpoint(GGUF_PATH)
    opts = CompileOptions(
        target="hexagon-v73",
        bufferize_opt_level="fast",
    )

    specs = [
        ("dec_p0", (0, 1), "prefix", "decode", 1, False, "hexagon-v73-decode"),
        ("dec_p1", (2, 3), "suffix", "decode", 1, False, "hexagon-v73-decode"),
        ("pf256_p0", (0, 1), "prefix", "prefill", 256, False, "hexagon-v73-prefill-fp16-softmax"),
        ("pf256_p1", (2, 3), "suffix", "prefill", 256, True, "hexagon-v73-prefill-fp16-softmax"),
    ]
    sources = []
    for name, layers, part, phase, ntok, last_logits, numerics in specs:
        art_dir = WORK / name
        src_path = art_dir / "generated_kernels.cpp"
        if not src_path.is_file():
            import shutil
            if art_dir.exists():
                shutil.rmtree(art_dir)
            t0 = time.perf_counter()
            imp = Qwen35DenseImporter(
                ckpt,
                layers=layers,
                block_size=256,
                num_blocks=32,  # 8192 ctx
                numerics=numerics,
                part=part,
                execution_phase=phase,
                num_tokens=ntok,
                last_logits=last_logits,
            )
            mod = imp.import_module()
            compiled = Compiler(opts).compile(mod).module
            write_artifact(
                compiled,
                art_dir,
                target="hexagon-v73",
                checkpoint=ckpt,
                emit_executable=True,
                codegen_backend="cpp",
            )
            print(f"Compiled IR+C++ {name} in {time.perf_counter() - t0:.1f}s -> {art_dir}", flush=True)
        else:
            print(f"Reusing existing C++ source {src_path}", flush=True)
        sources.append(src_path)

    shared_so = WORK / "lib35b_shared.so"
    t0 = time.perf_counter()
    build_hexagon_program_library(sources, shared_so)
    print(f"Linked 4-program shared DSP library {shared_so} ({shared_so.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)


def run_bench():
    from flagmega.evaluator import TorchEvaluator
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.ir import RefType
    from flagmega.ir.ops.nn._gdn_state import create_gdn_state, gdn_state_config
    from flagmega.ir.ops.nn._paged_attention_state import (
        create_paged_attention_state,
        paged_attention_state_config_from_type,
    )
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    shared_so = WORK / "lib35b_shared.so"
    stg = OUT / "stage_35b_4l"
    package_and_sign(stg, [SKEL, shared_so], cat_name="fm35b.cat")

    os.environ["PATH"] = SDK_MCDM + ";" + os.environ.get("PATH", "")
    os.environ["ADSP_LIBRARY_PATH"] = str(stg) + ";" + SDK_MCDM + r"\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")

    staged_so = str(stg / shared_so.name)
    t_load0 = time.perf_counter()
    backend = HexagonPipelineBackend(
        [WORK / "dec_p0", WORK / "dec_p1"],
        prefill=[WORK / "pf256_p0", WORK / "pf256_p1"],
        session_groups=[(staged_so, [0, 1])],
    )
    try:
        info = backend.info()
        print("\n=== SHARED-SESSION PIPELINE INFO ===", flush=True)
        print(f"  gpu={info['gpu']} | sessions={info['sessions']} | capacity={info['capacity']} | load={info['load_ms']:.0f}ms | prepare={backend.prepare_ms:.0f}ms", flush=True)
        for pi, pinfo in enumerate(info["parts"]):
            print(f"  part {pi}: layers={pinfo['layers']} | rdata={pinfo['rdata_bytes']/1e6:.1f} MB", flush=True)

        # 1. Numerical accuracy vs exact CPU TorchEvaluator (3 decode steps)
        print("\n=== ACCURACY CHECK (2-part shared-session NPU vs CPU TorchEvaluator) ===", flush=True)
        ckpt = GGUFCheckpoint(GGUF_PATH)
        imp = Qwen35DenseImporter(ckpt, layers=(0, 1, 2, 3), block_size=256, num_blocks=32, numerics="hexagon-v73-decode")
        mod = imp.import_module()

        class GGUFPackedWeightResolver:
            def __init__(self, checkpoint):
                self.cp = checkpoint
                self._cache = {}
            def resolve(self, node):
                key = str(node.attrs["key"])
                if key not in self._cache:
                    if self.cp.quantization_of(key) is not None:
                        span = self.cp.tensor_byte_range(key)
                        with span.path.open("rb") as f:
                            f.seek(span.offset)
                            raw = np.frombuffer(f.read(span.nbytes), dtype=np.uint8).copy()
                        shape = tuple(d.fixed_value for d in node.type.shape)
                        self._cache[key] = torch.from_numpy(raw.reshape(shape))
                    else:
                        self._cache[key] = self.cp.load_tensor(key, device="cpu")
                return self._cache[key]

        ev = TorchEvaluator(GGUFPackedWeightResolver(ckpt))
        entry = mod.function_map[mod.entry]
        states = {}
        first_key = mod.node_map[entry.parameters[0]].attrs["name"]
        for p in entry.parameters[1:]:
            node = mod.node_map[p]
            name = node.attrs["name"]
            pt = node.type
            if isinstance(pt, RefType):
                if pt.name == "paged_attention_kv_cache":
                    states[name] = create_paged_attention_state(paged_attention_state_config_from_type(pt))
                else:
                    states[name] = create_gdn_state(gdn_state_config(imp.config))
        backend.reset()
        for step, tok in enumerate([7, 42, 123]):
            backend.append(tok)
            npu_logits = backend.logits.detach().cpu().float().numpy().reshape(-1)
            inp = {first_key: torch.tensor([tok], dtype=torch.int32)}
            inp.update(states)
            cpu_outs = ev.run(mod, inp)
            cpu_logits = cpu_outs[0].detach().cpu().float().numpy().reshape(-1)
            cos = float(np.dot(npu_logits, cpu_logits) / (np.linalg.norm(npu_logits) * np.linalg.norm(cpu_logits) + 1e-12))
            p_cpu = np.exp(cpu_logits - np.max(cpu_logits)); p_cpu /= np.sum(p_cpu)
            p_npu = np.exp(npu_logits - np.max(npu_logits)); p_npu /= np.sum(p_npu)
            kl = float(np.sum(p_cpu * (np.log(p_cpu + 1e-12) - np.log(p_npu + 1e-12))))
            t_npu, t_cpu = int(np.argmax(npu_logits)), int(np.argmax(cpu_logits))
            print(
                f"  step {step} (tok={tok:3d}): finite={bool(np.all(np.isfinite(npu_logits)))} | "
                f"cos={cos:.6f} | KL={kl:.3e} | top1={'MATCH' if t_npu == t_cpu else 'MISMATCH'} ({t_npu} vs {t_cpu})",
                flush=True,
            )

        # 2. Decode benchmark (tg32, 3 trials)
        print("\n=== DECODE BENCHMARK tg32 (4L Qwen3.6-35B-A3B Q4_K, shared 1-session chain) ===", flush=True)
        trial_dsp_ms = []
        trial_host_ms = []
        for tr in range(3):
            backend.reset()
            dsp_us_list = []
            host_us_list = []
            for i in range(32):
                backend.append((i * 13 + 5) % 1024)
                dsp_us_list.append(sum(p.dsp_us for p in backend.parts))
                host_us_list.append(sum(p.host_us for p in backend.parts))
            avg_dsp = float(np.mean(dsp_us_list)) / 1000.0
            avg_host = float(np.mean(host_us_list)) / 1000.0
            min_dsp = float(np.min(dsp_us_list)) / 1000.0
            trial_dsp_ms.append(avg_dsp)
            trial_host_ms.append(avg_host)
            print(
                f"  trial {tr}: DSP avg={avg_dsp:.3f} ms ({1000.0/avg_dsp:.1f} tok/s) | "
                f"DSP min={min_dsp:.3f} ms ({1000.0/min_dsp:.1f} tok/s) | Host={avg_host:.3f} ms ({1000.0/avg_host:.1f} tok/s)",
                flush=True,
            )
        best_dsp = min(trial_dsp_ms)
        best_host = min(trial_host_ms)
        print(
            f"  >> BEST 4L Decode: DSP={best_dsp:.3f} ms ({1000.0/best_dsp:.1f} tok/s) | Host={best_host:.3f} ms ({1000.0/best_host:.1f} tok/s)\n"
            f"  >> vs llama.cpp HTP0 (370.23 tok/s): DSP {(1000.0/best_dsp/370.23 - 1)*100:+.1f}% | Host {(1000.0/best_host/370.23 - 1)*100:+.1f}%\n"
            f"  >> Projected full 40L Qwen3.6-35B-A3B Decode: {100.0/best_dsp:.1f} tok/s ({best_dsp*10:.1f} ms/tok) vs llama.cpp HTP0 ~37.0 tok/s",
            flush=True,
        )

        # 3. Prefill benchmark (pp256, pp4096)
        print("\n=== PREFILL BENCHMARK (4L Qwen3.6-35B-A3B Q4_K, chunk=256, shared 1-session chain) ===", flush=True)
        backend.reset()
        chunk_dsp_us = []
        chunk_host_us = []
        toks = [(i * 7 + 1) % 1024 for i in range(256)]
        for c in range(16):  # 16 * 256 = 4096 tokens
            backend._prefill_chunk(toks, head=(c in (0, 15)))
            chunk_dsp_us.append(sum(p.dsp_us for p in backend.prefill_sets[256]))
            chunk_host_us.append(sum(p.host_us for p in backend.prefill_sets[256]))
        for n_chunks, ctx, ref_tps in [(1, 256, 4891.63), (16, 4096, 4870.48)]:
            tot_dsp_ms = sum(chunk_dsp_us[:n_chunks]) / 1000.0
            tot_host_ms = sum(chunk_host_us[:n_chunks]) / 1000.0
            tps_dsp = ctx / (tot_dsp_ms / 1000.0)
            tps_host = ctx / (tot_host_ms / 1000.0)
            print(
                f"  pp{ctx:4d}: DSP TTFT={tot_dsp_ms:7.1f} ms ({tps_dsp:7.1f} tok/s) | "
                f"Host TTFT={tot_host_ms:7.1f} ms ({tps_host:7.1f} tok/s) | "
                f"vs llama.cpp HTP0 ({ref_tps:.0f}): {(tps_dsp/ref_tps - 1)*100:+.1f}%",
                flush=True,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "compile":
        compile_all()
    elif mode == "bench":
        run_bench()
    else:
        raise SystemExit(f"Unknown mode {mode!r}; use 'compile' or 'bench'.")
