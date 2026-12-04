"""Compile & benchmark Hybrid (llama.cpp HTP0 Prefill -> FlagMega v81 Decode) + Standalone FlagMega Decode
for Qwen3-1.7B-Q4_K_M and Qwen3.5-4B-Q4_K_M.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from llamacpp_flagmega_hybrid import (
    LlamaPrefillClient,
    parse_llama_hybrid_state,
    inject_state_into_flagmega,
    OUT,
    LLAMA_BIN,
    SKEL,
)

MODELS = {
    "1.7b": {
        "name": "Qwen3-1.7B-Q4_K_M",
        "gguf": OUT / "models" / "Qwen3-1.7B-Q4_K_M.gguf",
        "work": OUT / "art_qwen3_1p7b",
        "stage": OUT / "stage_qwen3_1p7b",
        "cat": "fmq317b.cat",
        "so_name": "libqwen3_1p7b.so",
        "n_layers": 28,
        "full_attn_interval": 1,
        "n_kv_heads": 8,
        "head_dim": 128,
        "conv_channels": 0,
        "n_v_heads": 0,
        "v_dim": 0,
        "k_dim": 0,
        "block_size": 256,
        "num_blocks": 16,  # 4096 ctx
        "delayed_mmap": "0",  # ~1.36 GB total -> fits in 1 single pinned part!
        "splits": [
            ("p0", None, list(range(28))),
        ],
    },
    "4b": {
        "name": "Qwen3.5-4B-Q4_K_M",
        "gguf": OUT / "models" / "Qwen3.5-4B-Q4_K_M.gguf",
        "work": OUT / "art_qwen35_4b",
        "stage": OUT / "stage_qwen35_4b",
        "cat": "fmq354b.cat",
        "so_name": "libqwen35_4b.so",
        "n_layers": 32,
        "full_attn_interval": 4,
        "n_kv_heads": 4,
        "head_dim": 256,
        "conv_channels": 8192,  # 16*128*2 + 32*128 = 4096 + 4096
        "n_v_heads": 32,
        "v_dim": 128,
        "k_dim": 128,
        "block_size": 256,
        "num_blocks": 16,  # 4096 ctx
        "delayed_mmap": "0",  # 2.74 GB fits cleanly in pinned v81 cDSP session (+0.75 ms faster than delayed_mmap=1!)
        "splits": [
            ("p0", "prefix", list(range(0, 16))),
            ("p1", "suffix", list(range(16, 32))),
        ],
    },
}


def build_model(key: str):
    import shutil
    from flagmega.artifacts import write_artifact
    from flagmega.codegen.cpp import package as cpp_pkg
    from flagmega.codegen.cpp.build import build_hexagon_program_library
    from flagmega.compiler import Compiler
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.options import CompileOptions

    real_build_cpp_package = cpp_pkg.build_cpp_package
    def _stub_build_cpp_package(source, output, **kwargs):
        out_p = Path(output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"\x7fELF")
        return out_p
    cpp_pkg.build_cpp_package = _stub_build_cpp_package

    cfg = MODELS[key]
    work: Path = cfg["work"]
    work.mkdir(parents=True, exist_ok=True)
    rdata_cache = work / "rdata_cache"
    rdata_cache.mkdir(parents=True, exist_ok=True)
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"
    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"

    t0 = time.perf_counter()
    print(f"=== Building FlagMega Decode-Only for {cfg['name']} ({cfg['gguf']}) ===", flush=True)
    ckpt = GGUFCheckpoint(cfg["gguf"])
    opts = CompileOptions(target="hexagon-v73", bufferize_opt_level="fast")
    sources = []
    for pname, part_role, layers in cfg["splits"]:
        out_dir = work / f"dec_{pname}"
        src_path = out_dir / "generated_kernels.cpp"
        if not src_path.is_file() or not (out_dir / "artifact.json").is_file():
            if out_dir.exists():
                shutil.rmtree(out_dir)
            tp = time.perf_counter()
            imp = Qwen35DenseImporter(
                ckpt,
                layers=layers,
                part=part_role,
                execution_phase="decode",
                block_size=cfg["block_size"],
                num_blocks=cfg["num_blocks"],
                numerics="hexagon-v73-decode",
            )
            mod = imp.import_module()
            compiled = Compiler(opts).compile(mod).module
            write_artifact(
                compiled,
                out_dir,
                target="hexagon-v73",
                checkpoint=ckpt,
                emit_executable=True,
                codegen_backend="cpp",
                rdata_cache_dir=rdata_cache,
            )
            del imp, mod, compiled
            gc.collect()
            print(f"  rendered dec_{pname} (role={part_role}, layers={layers[0]}..{layers[-1]}) in {time.perf_counter()-tp:.1f}s", flush=True)
        else:
            print(f"  reusing  dec_{pname} ({src_path})", flush=True)
        sources.append(src_path)

    so_path = work / cfg["so_name"]
    tl = time.perf_counter()
    if len(sources) == 1:
        real_build_cpp_package(sources[0], so_path, target="hexagon-v73")
    else:
        build_hexagon_program_library(sources, so_path)
    print(
        f"  linked {so_path.name} ({so_path.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-tl:.1f}s | "
        f"total build = {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def bench_standalone(key: str):
    """Uncontended standalone FlagMega Decode speed (tg64) for clean comparison."""
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    cfg = MODELS[key]
    work: Path = cfg["work"]
    stg: Path = cfg["stage"]
    so_path = work / cfg["so_name"]
    package_and_sign(stg, [SKEL, so_path], cat_name=cfg["cat"])

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    dec_dirs = [work / f"dec_{pname}" for pname, _, _ in cfg["splits"]]
    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=(),
        session_groups=[(str(stg / so_path.name), list(range(len(dec_dirs))))],
    )
    try:
        info = backend.info()
        print(
            f"=== STANDALONE FlagMega Decode: {cfg['name']} | "
            f"load={info['load_ms']/1000:.2f}s | prepare={backend.prepare_ms/1000:.2f}s | "
            f"delayed_mmap={cfg['delayed_mmap']} ===",
            flush=True,
        )
        # Warmup 4 tokens
        backend.reset()
        tok = 785
        for _ in range(4):
            backend.append(tok)
            tok = int(backend.token.item())

        # Timed tg64 (1 warmup done, 2 quick reps)
        for rep in range(2):
            backend.reset()
            tok = 785
            d_us, h_us = [], []
            for _ in range(64):
                backend.append(tok)
                d_us.append(sum(p.dsp_us for p in backend.parts))
                h_us.append(sum(p.host_us for p in backend.parts))
                tok = int(backend.token.item())
            d_ms = float(np.mean(d_us)) / 1000.0
            h_ms = float(np.mean(h_us)) / 1000.0
            min_ms = float(np.min(d_us)) / 1000.0
            print(
                f"  [rep {rep+1}] tg64: DSP avg={d_ms:.2f} ms ({1000/d_ms:.2f} tok/s, min {min_ms:.2f} ms / {1000/min_ms:.2f}) | "
                f"Host avg={h_ms:.2f} ms ({1000/h_ms:.2f} tok/s) | fin={bool(torch.isfinite(backend.logits).all().item())}",
                flush=True,
            )
    finally:
        backend.close()


def bench_hybrid_phase1(key: str):
    """Phase 1 (separate process so ggml-hexagon releases cDSP cleanly):
    llama.cpp HTP0 Prefill (real prompt + pp256/pp512/pp1024) -> export KV/GDN state + ref logits to disk.
    """
    import pickle

    cfg = MODELS[key]
    work: Path = cfg["work"]
    os.environ["PATH"] = f"{LLAMA_BIN};{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{LLAMA_BIN};{SDK_MCDM}\\CDSP"

    prompt_text = (
        "<|im_start|>user\n"
        "Explain what a Qualcomm Hexagon DSP is and why running quantized LLMs on edge NPUs "
        "saves battery power. Answer concisely in two sentences.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

    print(f"\n=== HYBRID PHASE 1 (llama.cpp HTP0 Prefill): {cfg['name']} ===", flush=True)
    t_lc = time.perf_counter()
    lc = LlamaPrefillClient(
        cfg["gguf"],
        n_ctx=4096,
        n_batch=512,
        n_ubatch=512,
        n_gpu_layers=99,
        n_threads=8,
        dev_name="HTP0",
        no_host=True,
    )
    try:
        prompt_ids = lc.tokenize(prompt_text, add_special=False)
        eos_id = lc.eos_token
        print(f"  [llama.cpp HTP0] loaded in {time.perf_counter()-t_lc:.2f}s | prompt={len(prompt_ids)} tok | eos={eos_id}", flush=True)

        # Warmup
        lc.clear()
        _ = lc.prefill(prompt_ids[:16], need_logits=False)

        # Real prompt prefill + 8 reference decode steps
        lc.clear()
        first_tok, logits0_lc, pf_ms = lc.prefill(prompt_ids, need_logits=True)
        raw_state_real, exp_ms_real = lc.export_state_bytes()
        lc_ref_toks = [first_tok]
        lc_ref_logits = [logits0_lc]
        cur = first_tok
        for s in range(8):
            nxt, lg, _ = lc.decode_step(cur, len(prompt_ids) + s, need_logits=True)
            lc_ref_toks.append(nxt)
            lc_ref_logits.append(lg)
            cur = nxt
        print(
            f"  [Real Prompt ({len(prompt_ids)} tok)] prefill={pf_ms:.1f} ms ({len(prompt_ids)/(pf_ms/1000):.1f} tok/s) | "
            f"state={len(raw_state_real)/1e6:.2f} MB (export {exp_ms_real:.2f} ms)",
            flush=True,
        )

        # pp256 / pp512 / pp1024 (1 clean trial each)
        pp_cases = []
        for plen in (256, 512, 1024):
            p_ids = (prompt_ids * ((plen // len(prompt_ids)) + 1))[:plen]
            lc.clear()
            ftok, _, p_ms = lc.prefill(p_ids, need_logits=False)
            raw_s, e_ms = lc.export_state_bytes()
            print(
                f"  [pp{plen:4d}] prefill={p_ms:6.1f} ms ({plen/(p_ms/1000):6.1f} tok/s) | "
                f"state={len(raw_s)/1e6:5.2f} MB (export {e_ms:.2f} ms)",
                flush=True,
            )
            pp_cases.append({
                "plen": plen,
                "prompt_ids": p_ids,
                "first_tok": ftok,
                "pf_ms": p_ms,
                "exp_ms": e_ms,
                "raw_state": raw_s,
            })

        handoff_path = work / "hybrid_phase1_handoff.pkl"
        with open(handoff_path, "wb") as f:
            pickle.dump({
                "prompt_ids": prompt_ids,
                "eos_id": eos_id,
                "first_tok": first_tok,
                "pf_ms_real": pf_ms,
                "exp_ms_real": exp_ms_real,
                "raw_state_real": raw_state_real,
                "lc_ref_toks": lc_ref_toks,
                "lc_ref_logits": lc_ref_logits,
                "pp_cases": pp_cases,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved Phase 1 handoff payload -> {handoff_path}", flush=True)
    finally:
        lc.close()


def bench_hybrid_phase2(key: str):
    """Phase 2 (clean uncontended cDSP process):
    FlagMega v81 Decode-Only -> inject llama.cpp KV/GDN state -> verify 8-step cos_vs_LC + real text + uncontended tg64!
    """
    import pickle
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend
    from bench_35b_40l_e2e import load_vocab, decode_tokens

    cfg = MODELS[key]
    work: Path = cfg["work"]
    stg: Path = cfg["stage"]
    so_path = work / cfg["so_name"]
    package_and_sign(stg, [SKEL, so_path], cat_name=cfg["cat"])

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    handoff_path = work / "hybrid_phase1_handoff.pkl"
    with open(handoff_path, "rb") as f:
        p1 = pickle.load(f)

    print(f"\n=== HYBRID PHASE 2 (FlagMega v81 Decode, Uncontended cDSP): {cfg['name']} ===", flush=True)
    dec_dirs = [work / f"dec_{pname}" for pname, _, _ in cfg["splits"]]
    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=(),
        session_groups=[(str(stg / so_path.name), list(range(len(dec_dirs))))],
    )
    try:
        info = backend.info()
        print(
            f"  [FlagMega Decode] loaded in {info['load_ms']/1000:.2f}s | prepare={backend.prepare_ms/1000:.2f}s | "
            f"delayed_mmap={cfg['delayed_mmap']}",
            flush=True,
        )

        # Warmup 2 tokens
        backend.reset()
        backend.append(785)
        backend.append(785)

        # ---- A. Accuracy check on real prompt ----
        t_p = time.perf_counter()
        state_real = parse_llama_hybrid_state(
            p1["raw_state_real"],
            n_total_layers=cfg["n_layers"],
            full_attn_interval=cfg["full_attn_interval"],
            n_kv_heads=cfg["n_kv_heads"],
            head_dim=cfg["head_dim"],
            conv_channels=cfg["conv_channels"],
            n_v_heads=cfg["n_v_heads"],
            v_dim=cfg["v_dim"],
            k_dim=cfg["k_dim"],
        )
        parse_ms = (time.perf_counter() - t_p) * 1000.0
        inj_ms = inject_state_into_flagmega(
            backend,
            state_real,
            p1["prompt_ids"],
            full_attn_interval=cfg["full_attn_interval"],
            block_size=cfg["block_size"],
        )

        cos_list = []
        top1_matches = 0
        for s in range(8):
            backend.append(p1["lc_ref_toks"][s])
            hyb_lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
            hyb_tok = int(np.argmax(hyb_lg))
            ref_lc = p1["lc_ref_logits"][s + 1]
            cos_lc = float(np.dot(hyb_lg, ref_lc) / (np.linalg.norm(hyb_lg) * np.linalg.norm(ref_lc) + 1e-12))
            cos_list.append(cos_lc)
            if hyb_tok == p1["lc_ref_toks"][s + 1]:
                top1_matches += 1
        print(
            f"  [Handoff Accuracy] 8-step cos_vs_LC: min={min(cos_list):.6f}, avg={np.mean(cos_list):.6f} | "
            f"top1 match = {top1_matches}/8 | state={len(p1['raw_state_real'])/1e6:.2f} MB "
            f"(exp={p1['exp_ms_real']:.2f} + par={parse_ms:.2f} + inj={inj_ms:.2f} = {p1['exp_ms_real']+parse_ms+inj_ms:.2f} ms)",
            flush=True,
        )

        # ---- B. Free-running real generation (64 tokens) ----
        inject_state_into_flagmega(
            backend,
            state_real,
            p1["prompt_ids"],
            full_attn_interval=cfg["full_attn_interval"],
            block_size=cfg["block_size"],
        )
        gen_ids = [p1["first_tok"]]
        cur = p1["first_tok"]
        eos_id = p1["eos_id"]
        for _ in range(64):
            backend.append(cur)
            nxt = int(backend.token.item())
            if nxt == eos_id or nxt in (151645, 248044, 248046):
                break
            gen_ids.append(nxt)
            cur = nxt
        vocab, _ = load_vocab(cfg["gguf"])
        out_text = decode_tokens(vocab, gen_ids)
        del vocab
        print(f"  [Real Generation ({len(gen_ids)} tok)]: {out_text.strip()}", flush=True)

        # ---- C. Hybrid End-to-End Benchmarks: pp256 / pp512 / pp1024 + State Handoff + tg64 ----
        print(f"  --- Hybrid End-to-End Summary ({cfg['name']}) ---", flush=True)
        for case in p1["pp_cases"]:
            plen = case["plen"]
            t0 = time.perf_counter()
            st = parse_llama_hybrid_state(
                case["raw_state"],
                n_total_layers=cfg["n_layers"],
                full_attn_interval=cfg["full_attn_interval"],
                n_kv_heads=cfg["n_kv_heads"],
                head_dim=cfg["head_dim"],
                conv_channels=cfg["conv_channels"],
                n_v_heads=cfg["n_v_heads"],
                v_dim=cfg["v_dim"],
                k_dim=cfg["k_dim"],
            )
            pa_ms = (time.perf_counter() - t0) * 1000.0
            in_ms = inject_state_into_flagmega(
                backend,
                st,
                case["prompt_ids"],
                full_attn_interval=cfg["full_attn_interval"],
                block_size=cfg["block_size"],
            )
            handoff_ms = case["exp_ms"] + pa_ms + in_ms

            d_us, h_us = [], []
            cur = case["first_tok"]
            for _ in range(64):
                backend.append(cur)
                d_us.append(sum(p.dsp_us for p in backend.parts))
                h_us.append(sum(p.host_us for p in backend.parts))
                cur = int(backend.token.item())
            d_ms = float(np.mean(d_us)) / 1000.0
            h_ms = float(np.mean(h_us)) / 1000.0
            ttft_ms = case["pf_ms"] + handoff_ms
            print(
                f"    pp{plen:4d}: Prefill={case['pf_ms']:6.1f} ms ({plen/(case['pf_ms']/1000):6.1f} tok/s) | "
                f"Handoff={handoff_ms:5.1f} ms ({len(case['raw_state'])/1e6:5.2f} MB: exp={case['exp_ms']:.1f}+par={pa_ms:.1f}+inj={in_ms:.1f}) | "
                f"TTFT={ttft_ms:6.1f} ms | "
                f"Decode tg64: DSP {d_ms:5.2f} ms ({1000/d_ms:6.2f} tok/s) / Host {h_ms:5.2f} ms ({1000/h_ms:6.2f} tok/s)",
                flush=True,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    action = sys.argv[1]
    model_key = sys.argv[2]
    if action == "build":
        build_model(model_key)
    elif action == "standalone":
        bench_standalone(model_key)
    elif action == "phase1":
        bench_hybrid_phase1(model_key)
    elif action == "phase2":
        bench_hybrid_phase2(model_key)
    else:
        raise SystemExit(f"Unknown action {action!r}")
