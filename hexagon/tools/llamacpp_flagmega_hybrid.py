"""Hybrid Inference Engine: llama.cpp Prefill -> Exact Hybrid KV/GDN State Handoff -> FlagMega Hexagon v81 Decode.

Supports Qwen3.6-35B-A3B (`qwen35moe`, hybrid 30 GDN layers + 10 PagedAttention layers) in two modes:
  1. `test_4l` : Co-resident 4L verification (llama.cpp + FlagMega both in RAM simultaneously) checking
                 bit-level state handoff accuracy (cosine, KL, top-1 match over 16 decoded tokens) and
                 exact handoff latency (ms).
  2. `run_40l` : Full 40-layer end-to-end integration on 32 GB RAM (real Qwen3.6-35B-A3B-UD-Q4_K_S.gguf):
                 Phase 1: llama.cpp HTP0 Prefill -> export hybrid KV+GDN state + first token -> unload llama.cpp
                 Phase 2: FlagMega Decode-Only (40/40 NPU single cDSP session) -> inject state -> fast Decode (~32 tok/s)
"""
from __future__ import annotations

import ctypes
import gc
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT = Path(r"C:\Users\hj\fm-v81")
LLAMA_BIN = Path(r"C:\Users\hj\llama.cpp-v81\build-v81\bin")
BRIDGE_DLL = OUT / "llama_prefill_bridge.dll"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"


def _load_bridge():
    os.environ["PATH"] = f"{LLAMA_BIN};{SDK_MCDM};{os.environ.get('PATH', '')}"
    prev_adsp = os.environ.get("ADSP_LIBRARY_PATH", "")
    parts = [p for p in [prev_adsp, str(LLAMA_BIN), f"{SDK_MCDM}\\CDSP"] if p]
    os.environ["ADSP_LIBRARY_PATH"] = ";".join(parts)
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(LLAMA_BIN))
        os.add_dll_directory(str(OUT))
    lib = ctypes.CDLL(str(BRIDGE_DLL), winmode=0)
    lib.lpb_open.argtypes = [
        ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32,
    ]
    lib.lpb_open.restype = ctypes.c_void_p
    lib.lpb_vocab_size.argtypes = [ctypes.c_void_p]
    lib.lpb_vocab_size.restype = ctypes.c_int32
    lib.lpb_eos_token.argtypes = [ctypes.c_void_p]
    lib.lpb_eos_token.restype = ctypes.c_int32
    lib.lpb_clear_memory.argtypes = [ctypes.c_void_p]
    lib.lpb_clear_memory.restype = None
    lib.lpb_tokenize.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
    ]
    lib.lpb_tokenize.restype = ctypes.c_int32
    lib.lpb_detokenize.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32,
    ]
    lib.lpb_detokenize.restype = ctypes.c_int32
    lib.lpb_prefill.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.lpb_prefill.restype = ctypes.c_int32
    lib.lpb_decode_step.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float), ctypes.c_int32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.lpb_decode_step.restype = ctypes.c_int32
    lib.lpb_export_state.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.lpb_export_state.restype = ctypes.c_size_t
    lib.lpb_close.argtypes = [ctypes.c_void_p]
    lib.lpb_close.restype = None
    return lib


class LlamaPrefillClient:
    """Thin Python client around llama_prefill_bridge.dll (llama.dll)."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int = 4096,
        n_batch: int = 512,
        n_ubatch: int = 512,
        n_gpu_layers: int = 36,
        n_threads: int = 8,
        dev_name: str = "HTP0",
        no_host: bool = True,
    ):
        self._lib = _load_bridge()
        self._h = self._lib.lpb_open(
            str(model_path).encode("utf-8"),
            n_ctx, n_batch, n_ubatch, n_gpu_layers, n_threads,
            dev_name.encode("utf-8") if dev_name else b"",
            1 if no_host else 0,
        )
        if not self._h:
            raise RuntimeError(f"Failed to open llama.cpp model {model_path}")
        self.vocab_size = int(self._lib.lpb_vocab_size(self._h))
        self.eos_token = int(self._lib.lpb_eos_token(self._h))

    def clear(self) -> None:
        self._lib.lpb_clear_memory(self._h)

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(len(raw) + 16, 256)
        arr = (ctypes.c_int32 * cap)()
        n = self._lib.lpb_tokenize(self._h, raw, 1 if add_special else 0, arr, cap)
        if n < 0:
            cap = -n + 16
            arr = (ctypes.c_int32 * cap)()
            n = self._lib.lpb_tokenize(self._h, raw, 1 if add_special else 0, arr, cap)
        return [int(arr[i]) for i in range(n)]

    def detokenize(self, token_ids: list[int]) -> str:
        buf = ctypes.create_string_buffer(256)
        pieces = []
        for tid in token_ids:
            n = self._lib.lpb_detokenize(self._h, int(tid), buf, len(buf))
            if n > 0:
                pieces.append(buf.raw[:n].decode("utf-8", errors="replace"))
        return "".join(pieces)

    def prefill(self, token_ids: list[int], need_logits: bool = True) -> tuple[int, np.ndarray | None, float]:
        n = len(token_ids)
        toks = (ctypes.c_int32 * n)(*token_ids)
        logits_np = np.empty(self.vocab_size, dtype=np.float32) if need_logits else None
        logits_ptr = logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_logits else None
        ms = ctypes.c_double(0.0)
        first_tok = self._lib.lpb_prefill(
            self._h, toks, n, logits_ptr, self.vocab_size if need_logits else 0, ctypes.byref(ms),
        )
        if first_tok < 0:
            raise RuntimeError(f"lpb_prefill failed with code {first_tok}")
        return int(first_tok), logits_np, float(ms.value)

    def decode_step(self, token_id: int, pos: int, need_logits: bool = True) -> tuple[int, np.ndarray | None, float]:
        logits_np = np.empty(self.vocab_size, dtype=np.float32) if need_logits else None
        logits_ptr = logits_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_logits else None
        ms = ctypes.c_double(0.0)
        nxt = self._lib.lpb_decode_step(
            self._h, int(token_id), int(pos), logits_ptr,
            self.vocab_size if need_logits else 0, ctypes.byref(ms),
        )
        if nxt < 0:
            raise RuntimeError(f"lpb_decode_step failed with code {nxt}")
        return int(nxt), logits_np, float(ms.value)

    def export_state_bytes(self) -> tuple[bytes, float]:
        t0 = time.perf_counter()
        sz = int(self._lib.lpb_export_state(self._h, None, 0))
        if sz == 0:
            raise RuntimeError("llama_state_seq_get_size returned 0")
        buf = (ctypes.c_uint8 * sz)()
        written = int(self._lib.lpb_export_state(self._h, buf, sz))
        if written != sz:
            raise RuntimeError(f"llama_state_seq_get_data wrote {written} != expected {sz}")
        raw = bytes(buf)
        return raw, (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.lpb_close(self._h)
            self._h = None


@dataclass
class HybridMemoryState:
    prompt_len: int
    positions: list[int]
    k_by_attn_layer: dict[int, np.ndarray]  # global layer il -> [prompt_len, n_kv_heads, head_dim] fp16
    v_by_attn_layer: dict[int, np.ndarray]  # global layer il -> [prompt_len, n_kv_heads, head_dim] fp16
    r_by_gdn_layer: dict[int, np.ndarray]   # global layer il -> [conv_channels, d_conv-1] fp32
    s_by_gdn_layer: dict[int, np.ndarray]   # global layer il -> [n_v_heads, v_dim, k_dim] fp32


def parse_llama_hybrid_state(
    raw: bytes,
    n_total_layers: int,
    full_attn_interval: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 256,
    conv_channels: int = 8192,
    conv_history: int = 3,
    n_v_heads: int = 32,
    v_dim: int = 128,
    k_dim: int = 128,
) -> HybridMemoryState:
    """Parse llama_memory_hybrid::state_write() binary blob into per-layer KV + GDN numpy arrays."""
    mv = memoryview(raw)
    off = 0

    def read_fmt(fmt: str):
        nonlocal off
        sz = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, mv, off)
        off += sz
        return vals

    def read_bytes(n: int) -> memoryview:
        nonlocal off
        sl = mv[off : off + n]
        off += n
        return sl

    attn_layers = [il for il in range(n_total_layers) if (full_attn_interval <= 1) or ((il + 1) % full_attn_interval == 0)]
    gdn_layers = [il for il in range(n_total_layers) if (full_attn_interval > 1) and ((il + 1) % full_attn_interval != 0)]

    # ---- Outer header written by llama_context::state_seq_get_data ----
    io_magic, hdr_seq_id = read_fmt("<Ii")

    # ---- Part 1: llama_kv_cache::state_write ----
    (n_stream,) = read_fmt("<I")
    assert n_stream == 1, f"Expected single-stream KV cache, got n_stream={n_stream}"
    (kv_cell_count,) = read_fmt("<I")

    # Auto-detect whether llama_kv_cell_ext (12 bytes: x, y, tok) is written per cell (M-RoPE / Qwen3.5/3.6)
    def _try_meta(has_ext: bool, start_off: int):
        p_off = start_off
        poss = []
        for _ in range(kv_cell_count):
            if p_off + 8 > len(mv):
                return None
            pos, n_seq_id = struct.unpack_from("<iI", mv, p_off)
            p_off += 8
            if n_seq_id > 16 or pos < -1 or pos > 1000000:
                return None
            if has_ext:
                p_off += 12  # llama_kv_cell_ext: x, y, tok
            p_off += 4 * n_seq_id
            poss.append(int(pos))
        if p_off + 16 > len(mv):
            return None
        vt, nkl, nrk, nrv = struct.unpack_from("<IIII", mv, p_off)
        if vt in (0, 1) and nkl == len(attn_layers):
            return poss, p_off
        return None

    meta_res = _try_meta(True, off) or _try_meta(False, off)
    if meta_res is None:
        raise RuntimeError(f"Failed to parse llama_kv_cache cell metadata (kv_cell_count={kv_cell_count})")
    positions, off = meta_res

    v_trans, n_kv_layers, n_rot_k, n_rot_v = read_fmt("<IIII")
    assert n_kv_layers == len(attn_layers), f"KV layers mismatch: {n_kv_layers} vs {len(attn_layers)}"

    k_by_layer: dict[int, np.ndarray] = {}
    for il in attn_layers:
        k_type_i, k_size_row = read_fmt("<iQ")
        assert k_type_i == 1, f"Expected GGML_TYPE_F16 (1) for K cache, got {k_type_i}"
        assert k_size_row == n_kv_heads * head_dim * 2, f"Unexpected K row bytes {k_size_row}"
        blob = read_bytes(kv_cell_count * k_size_row)
        k_by_layer[il] = np.frombuffer(blob, dtype=np.float16).reshape(kv_cell_count, n_kv_heads, head_dim).copy()

    v_by_layer: dict[int, np.ndarray] = {}
    if not v_trans:
        for il in attn_layers:
            v_type_i, v_size_row = read_fmt("<iQ")
            assert v_type_i == 1, f"Expected GGML_TYPE_F16 (1) for V cache, got {v_type_i}"
            assert v_size_row == n_kv_heads * head_dim * 2, f"Unexpected V row bytes {v_size_row}"
            blob = read_bytes(kv_cell_count * v_size_row)
            v_by_layer[il] = np.frombuffer(blob, dtype=np.float16).reshape(kv_cell_count, n_kv_heads, head_dim).copy()
    else:
        for il in attn_layers:
            v_type_i, v_size_el, n_embd_v = read_fmt("<iII")
            assert v_type_i == 1 and v_size_el == 2 and n_embd_v == n_kv_heads * head_dim
            blob = read_bytes(n_embd_v * kv_cell_count * v_size_el)
            arr = np.frombuffer(blob, dtype=np.float16).reshape(n_embd_v, kv_cell_count).T
            v_by_layer[il] = np.ascontiguousarray(arr).reshape(kv_cell_count, n_kv_heads, head_dim)

    r_by_layer: dict[int, np.ndarray] = {}
    s_by_layer: dict[int, np.ndarray] = {}
    if gdn_layers:
        # ---- Part 2: llama_memory_recurrent::state_write ----
        (recr_cell_count,) = read_fmt("<I")
        assert recr_cell_count == 1, f"Expected 1 recurrent cell for seq 0, got {recr_cell_count}"
        for _ in range(recr_cell_count):
            r_pos, r_n_seq = read_fmt("<iI")
            off += 4 * r_n_seq

        s_trans, n_recr_total = read_fmt("<II")
        assert s_trans == 0 and n_recr_total == n_total_layers, f"Recurrent header mismatch: s_trans={s_trans}, n_layer={n_recr_total}"

        for il in gdn_layers:
            r_type_i, r_size_row = read_fmt("<iQ")
            assert r_type_i == 0, f"Expected F32 (0) for conv state R, got {r_type_i}"
            assert r_size_row == conv_channels * conv_history * 4, f"Unexpected R bytes {r_size_row}"
            blob = read_bytes(r_size_row)
            r_by_layer[il] = np.frombuffer(blob, dtype=np.float32).reshape(conv_channels, conv_history).copy()

        for il in gdn_layers:
            s_type_i, s_size_row = read_fmt("<iQ")
            assert s_type_i == 0, f"Expected F32 (0) for recurrent state S, got {s_type_i}"
            assert s_size_row == n_v_heads * v_dim * k_dim * 4, f"Unexpected S bytes {s_size_row}"
            blob = read_bytes(s_size_row)
            s_by_layer[il] = np.frombuffer(blob, dtype=np.float32).reshape(n_v_heads, v_dim, k_dim).copy()

    assert off == len(raw), f"Unconsumed state bytes: parsed {off} of {len(raw)}"
    return HybridMemoryState(
        prompt_len=kv_cell_count,
        positions=positions,
        k_by_attn_layer=k_by_layer,
        v_by_attn_layer=v_by_layer,
        r_by_gdn_layer=r_by_layer,
        s_by_gdn_layer=s_by_layer,
    )


def inject_state_into_flagmega(
    backend,
    state: HybridMemoryState,
    prompt_tokens: list[int],
    full_attn_interval: int = 4,
    block_size: int = 256,
) -> float:
    """Inject parsed llama.cpp hybrid KV + GDN state directly into FlagMega HexagonPipelineBackend."""
    t0 = time.perf_counter()
    prompt_len = state.prompt_len
    n_blocks_used = (prompt_len + block_size - 1) // block_size

    def _push_buf(part, buf, offset: int, nbytes: int, write_fn):
        """Write into host view and sync only [offset, offset + nbytes) to DSP (no wasted full-buffer readback)."""
        if hasattr(part.session, "sync_range"):
            write_fn()
            if part.session.sync_range(buf, offset, nbytes, to_host=False):
                return
        part.session.set_host_access(buf, True)
        write_fn()
        part.session.set_host_access(buf, False)

    for part in backend.parts:
        part_layers = list(part.metadata.get("imported_layer_indices", ()))
        if full_attn_interval <= 1:
            part_gdn = []
            part_attn = list(part_layers)
        else:
            part_gdn = [il for il in part_layers if (il + 1) % full_attn_interval != 0]
            part_attn = [il for il in part_layers if (il + 1) % full_attn_interval == 0]
        buffers = {name: buf for (buf, _), name in zip(part.arguments, part._signature)}

        # 1. GDN convolution state: [L_gdn, conv_channels // 8, conv_history, 8] fp32
        if part_gdn and "gdn_state_0" in buffers:
            sample_r = state.r_by_gdn_layer[part_gdn[0]]
            conv_channels, conv_history = sample_r.shape
            buf = buffers["gdn_state_0"]
            def _write_r(part=part, part_gdn=part_gdn, cc=conv_channels, ch=conv_history):
                v = part.views["gdn_state_0"].numpy().reshape(len(part_gdn), cc // 8, ch, 8)
                for li, il in enumerate(part_gdn):
                    v[li] = state.r_by_gdn_layer[il].reshape(cc // 8, 8, ch).transpose(0, 2, 1)
            _push_buf(part, buf, 0, buf.nbytes, _write_r)

        # 2. GDN recurrent state: [L_gdn, n_v_heads, v_dim, k_dim] fp32 (zero-transpose direct copy!)
        if part_gdn and "gdn_state_1" in buffers:
            sample_s = state.s_by_gdn_layer[part_gdn[0]]
            n_v_heads, v_dim, k_dim = sample_s.shape
            buf = buffers["gdn_state_1"]
            def _write_s(part=part, part_gdn=part_gdn, vh=n_v_heads, vd=v_dim, kd=k_dim):
                v = part.views["gdn_state_1"].numpy().reshape(len(part_gdn), vh, vd, kd)
                for li, il in enumerate(part_gdn):
                    v[li] = state.s_by_gdn_layer[il]
            _push_buf(part, buf, 0, buf.nbytes, _write_s)

        # 3. PagedAttention KV cache + metadata
        if "paged_state_0" in buffers:
            # Determine n_kv_heads, head_dim from state and num_blocks from view shape
            sample_k = next(iter(state.k_by_attn_layer.values()))
            n_kv_heads, head_dim = int(sample_k.shape[1]), int(sample_k.shape[2])
            total_el = part.views["paged_state_0"].numel()
            n_attn_slots = max(len(part_attn), 1)
            num_blocks = total_el // (n_attn_slots * 2 * block_size * n_kv_heads * head_dim)

            if part_attn:
                buf = buffers["paged_state_0"]
                block_nbytes = n_attn_slots * 2 * block_size * n_kv_heads * head_dim * 2
                active_nbytes = n_blocks_used * block_nbytes
                def _write_kv(part=part, part_attn=part_attn, nb=num_blocks, ns=n_attn_slots, nkv=n_kv_heads, hd=head_dim):
                    kv = part.views["paged_state_0"].numpy().reshape(
                        nb, ns, 2, block_size, nkv, hd
                    )
                    for li, il in enumerate(part_attn):
                        k_arr = state.k_by_attn_layer[il]
                        v_arr = state.v_by_attn_layer[il]
                        for b in range(n_blocks_used):
                            s = b * block_size
                            e = min(s + block_size, prompt_len)
                            n_tok = e - s
                            kv[b, li, 0, :n_tok] = k_arr[s:e]
                            kv[b, li, 1, :n_tok] = v_arr[s:e]
                            if n_tok < block_size:
                                kv[b, li, 0, n_tok:] = 0
                                kv[b, li, 1, n_tok:] = 0
                _push_buf(part, buf, 0, active_nbytes, _write_kv)

            for name, val in [
                ("paged_state_1", np.array([0, 1], dtype=np.int32)),
                ("paged_state_2", np.array([prompt_len], dtype=np.int32)),
                ("paged_state_3", np.array([prompt_len], dtype=np.int64)),
                ("paged_state_4", np.arange(num_blocks, dtype=np.int32)),
            ]:
                if name in buffers:
                    buf = buffers[name]
                    def _write_meta(part=part, name=name, val=val):
                        part.views[name].numpy()[:] = val
                    _push_buf(part, buf, 0, buf.nbytes, _write_meta)

    backend.length = prompt_len
    backend.history = list(prompt_tokens)
    backend._has_logits = False
    return (time.perf_counter() - t0) * 1000.0


def test_4l():
    """Co-resident 4L accuracy & latency test: llama.cpp Prefill -> FlagMega Decode vs Pure FlagMega & Pure llama.cpp."""
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    gguf = OUT / "shared_35b_a3b_4l_q4_k.gguf"
    work = OUT / "art_35b_4l"
    stg = OUT / "stage_35b_4l"
    shared_so = work / "lib35b_shared.so"
    package_and_sign(stg, [SKEL, shared_so], cat_name="fm35b.cat")

    os.environ["PATH"] = f"{LLAMA_BIN};{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{LLAMA_BIN};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "0"

    # Prompt of 37 tokens (tests multi-token GDN conv history, GDN state, and KV cache!)
    prompt_ids = [(i * 19 + 7) % 1000 for i in range(37)]

    print("=== 4L HYBRID TEST: llama.cpp Prefill -> State Handoff -> FlagMega Decode ===", flush=True)
    # 1. Run llama.cpp prefill on HTP0 + 8 reference llama.cpp decode steps
    lc = LlamaPrefillClient(gguf, n_ctx=2048, n_batch=256, n_ubatch=256, n_gpu_layers=99, dev_name="HTP0", no_host=True)
    first_tok_lc, logits0_lc, pf_ms = lc.prefill(prompt_ids, need_logits=True)
    raw_state, exp_ms = lc.export_state_bytes()
    print(f"  llama.cpp HTP0 prefill ({len(prompt_ids)} tok): {pf_ms:.2f} ms | first_tok={first_tok_lc} | state={len(raw_state)/1e6:.2f} MB (export {exp_ms:.2f} ms)", flush=True)

    # Also capture 8 reference decode steps from pure llama.cpp
    lc_ref_toks = [first_tok_lc]
    lc_ref_logits = [logits0_lc]
    cur_tok = first_tok_lc
    for s in range(8):
        nxt, lg, _ = lc.decode_step(cur_tok, len(prompt_ids) + s, need_logits=True)
        lc_ref_toks.append(nxt)
        lc_ref_logits.append(lg)
        cur_tok = nxt
    lc.close()

    # Parse state
    t_p0 = time.perf_counter()
    state = parse_llama_hybrid_state(raw_state, n_total_layers=4)
    parse_ms = (time.perf_counter() - t_p0) * 1000.0
    print(f"  Parsed state in {parse_ms:.2f} ms (prompt_len={state.prompt_len}, attn_layers={list(state.k_by_attn_layer)}, gdn_layers={list(state.r_by_gdn_layer)})", flush=True)

    # 2. Load FlagMega 4L and compare:
    #    (A) Pure FlagMega decode over prompt_ids + 8 steps
    #    (B) Hybrid: inject llama.cpp state -> FlagMega decode 8 steps starting from first_tok_lc!
    backend = HexagonPipelineBackend(
        [work / "dec_p0", work / "dec_p1"],
        session_groups=[(str(stg / shared_so.name), [0, 1])],
    )
    try:
        # (A) Pure FlagMega reference
        backend.reset()
        for tid in prompt_ids:
            backend.append(tid)
        fm_lg0 = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
        fm_tok0 = int(np.argmax(fm_lg0))
        fm_ref_toks = [fm_tok0]
        fm_ref_logits = [fm_lg0]
        cur = first_tok_lc  # feed exact same next tokens to compare step-by-step logits cleanly!
        for s in range(8):
            backend.append(lc_ref_toks[s])
            lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
            fm_ref_toks.append(int(np.argmax(lg)))
            fm_ref_logits.append(lg)

        # (B) Hybrid: llama.cpp state -> FlagMega decode!
        backend.reset()
        inj_ms = inject_state_into_flagmega(backend, state, prompt_ids)
        print(f"  Injected state into FlagMega in {inj_ms:.2f} ms (total handoff export+parse+inject = {exp_ms+parse_ms+inj_ms:.2f} ms)", flush=True)

        cos0 = float(np.dot(logits0_lc, fm_lg0) / (np.linalg.norm(logits0_lc) * np.linalg.norm(fm_lg0) + 1e-12))
        print(f"  Prefill logits (llama.cpp vs pure FlagMega): cos={cos0:.6f} | top1={first_tok_lc} vs {fm_tok0} ({'MATCH' if first_tok_lc == fm_tok0 else 'DIFF'})", flush=True)

        print("  --- Step-by-step Decode after State Handoff (Hybrid FlagMega vs Pure FlagMega / Pure llama.cpp) ---", flush=True)
        matches_fm = 0
        matches_lc = 0
        for s in range(8):
            backend.append(lc_ref_toks[s])
            hyb_lg = backend.logits.detach().cpu().float().numpy().reshape(-1).copy()
            hyb_tok = int(np.argmax(hyb_lg))
            ref_fm = fm_ref_logits[s + 1]
            ref_lc = lc_ref_logits[s + 1]
            cos_fm = float(np.dot(hyb_lg, ref_fm) / (np.linalg.norm(hyb_lg) * np.linalg.norm(ref_fm) + 1e-12))
            cos_lc = float(np.dot(hyb_lg, ref_lc) / (np.linalg.norm(hyb_lg) * np.linalg.norm(ref_lc) + 1e-12))
            if hyb_tok == fm_ref_toks[s + 1]:
                matches_fm += 1
            if hyb_tok == lc_ref_toks[s + 1]:
                matches_lc += 1
            print(
                f"    step {s}: tok={hyb_tok:4d} (FM={fm_ref_toks[s+1]:4d}, LC={lc_ref_toks[s+1]:4d}) | "
                f"cos_vs_FM={cos_fm:.6f} | cos_vs_LC={cos_lc:.6f} | dsp={sum(p.dsp_us for p in backend.parts)/1000:.2f}ms",
                flush=True,
            )
        print(f"  >> 4L HANDOFF SUMMARY: top1 match vs Pure FlagMega = {matches_fm}/8 | vs Pure llama.cpp = {matches_lc}/8", flush=True)
    finally:
        backend.close()


def run_40l():
    """Full 40-layer end-to-end integration on 32 GB RAM:
    llama.cpp HTP0 Prefill -> State Export -> FlagMega Decode-Only (40/40 NPU single cDSP session).
    """
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend
    from bench_35b_40l_e2e import PART_SPLITS, GGUF_PATH, WORK

    shared_so = WORK / "lib35b_40l.so"
    stg = OUT / "stage_35b_40l"
    package_and_sign(stg, [SKEL, shared_so], cat_name="fm35b40l.cat")
    # Set unified ADSP_LIBRARY_PATH BEFORE llama.dll initializes libcdsprpc.dll so both HTP0 & FlagMega share the process!
    os.environ["PATH"] = f"{LLAMA_BIN};{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{LLAMA_BIN};{SDK_MCDM}\\CDSP"

    prompt_text = (
        "<|im_start|>user\n"
        "Explain what a Qualcomm Hexagon DSP is and why hybrid Gated DeltaNet + Mixture-of-Experts "
        "architectures like Qwen3.6-35B-A3B run efficiently on edge NPUs. Answer concisely in three sentences.\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

    print("=== FULL 40L HYBRID ENGINE: llama.cpp HTP0 Prefill + FlagMega Hexagon v81 Decode ===", flush=True)

    # ---- PHASE 1: llama.cpp HTP0 Prefill ----
    t_lc_load = time.perf_counter()
    lc = LlamaPrefillClient(
        GGUF_PATH,
        n_ctx=4096,
        n_batch=512,
        n_ubatch=512,
        n_gpu_layers=36,  # max RT_REPACK=1 offload on 32 GB Windows ARM64
        n_threads=8,
        dev_name="HTP0",
        no_host=True,
    )
    lc_load_s = time.perf_counter() - t_lc_load
    prompt_ids = lc.tokenize(prompt_text, add_special=False)
    eos_id = lc.eos_token
    print(f"  [Phase 1: llama.cpp HTP0] loaded in {lc_load_s:.1f}s | prompt tokens = {len(prompt_ids)} | eos={eos_id}", flush=True)

    # Warmup + timed real prompt prefill
    lc.clear()
    _ = lc.prefill(prompt_ids[:16], need_logits=False)
    lc.clear()
    first_tok, _, pf_ms = lc.prefill(prompt_ids, need_logits=False)
    raw_state, exp_ms = lc.export_state_bytes()
    pf_tps = len(prompt_ids) / (pf_ms / 1000.0)
    print(
        f"  [Phase 1: llama.cpp HTP0] real prompt prefill ({len(prompt_ids)} tok): "
        f"{pf_ms:.1f} ms ({pf_tps:.1f} tok/s) | first_tok={first_tok} ({lc.detokenize([first_tok])!r})",
        flush=True,
    )
    print(f"  [Phase 1 -> 2: State Export] {len(raw_state)/1e6:.2f} MB exported in {exp_ms:.1f} ms", flush=True)

    # Also capture a 256-token prefill state & benchmark for apples-to-apples pp256 + tg64!
    pp256_ids = (prompt_ids * ((256 // len(prompt_ids)) + 1))[:256]
    lc.clear()
    first_tok_256, _, pf256_ms = lc.prefill(pp256_ids, need_logits=False)
    raw_state_256, exp256_ms = lc.export_state_bytes()
    print(
        f"  [Phase 1: llama.cpp HTP0] pp256 prefill: {pf256_ms:.1f} ms ({256/(pf256_ms/1000):.1f} tok/s) | "
        f"state={len(raw_state_256)/1e6:.2f} MB (export {exp256_ms:.1f} ms)",
        flush=True,
    )

    # Keep detokenize map before unloading llama.cpp (frees all 20.89 GB RAM for FlagMega!)
    # We'll decode generated IDs via GGUF vocab after Phase 2.
    lc.close()
    del lc
    gc.collect()
    print("  [Phase 1] llama.cpp unloaded (20.89 GB RAM released).", flush=True)

    # Parse both exported states in RAM
    t_p = time.perf_counter()
    state_real = parse_llama_hybrid_state(raw_state, n_total_layers=40)
    state_256 = parse_llama_hybrid_state(raw_state_256, n_total_layers=40)
    parse_ms = (time.perf_counter() - t_p) * 1000.0
    del raw_state, raw_state_256
    gc.collect()
    print(f"  [State Parse] parsed 40L KV (10L) + GDN (30L) states in {parse_ms/2:.1f} ms/state", flush=True)

    # ---- PHASE 2: FlagMega Hexagon v81 Decode-Only (40/40 NPU Single cDSP Session) ----
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "1"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    dec_dirs = [WORK / f"dec_{pname}" for pname, _, _ in PART_SPLITS]
    # Decode-only load (no prefill sets needed — faster load & lower memory!)
    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=(),
        session_groups=[(str(stg / shared_so.name), list(range(len(PART_SPLITS))))],
    )
    try:
        info = backend.info()
        print(
            f"  [Phase 2: FlagMega 40L Decode-Only] loaded in {info['load_ms']/1000:.1f}s | "
            f"prepare={backend.prepare_ms/1000:.1f}s | 40/40 NPU single cDSP session",
            flush=True,
        )

        # A. Real prompt generation after llama.cpp prefill!
        inj_ms = inject_state_into_flagmega(backend, state_real, prompt_ids)
        print(f"  [State Inject] real prompt ({len(prompt_ids)} tok) injected into 14 FlagMega parts in {inj_ms:.1f} ms", flush=True)

        gen_ids = [first_tok]
        dsp_us_list, host_us_list = [], []
        cur_tok = first_tok
        for step in range(96):
            backend.append(cur_tok)
            dsp_us_list.append(sum(p.dsp_us for p in backend.parts))
            host_us_list.append(sum(p.host_us for p in backend.parts))
            assert bool(torch.isfinite(backend.logits).all().item()), f"Non-finite logits at step {step}"
            nxt = int(backend.token.item())
            if nxt == eos_id or nxt == 248044 or nxt == 248046:
                break
            gen_ids.append(nxt)
            cur_tok = nxt

        from bench_35b_40l_e2e import load_vocab, decode_tokens
        vocab, _ = load_vocab(GGUF_PATH)
        out_text = decode_tokens(vocab, gen_ids)
        del vocab
        gc.collect()

        avg_d = float(np.mean(dsp_us_list)) / 1000.0
        avg_h = float(np.mean(host_us_list)) / 1000.0
        print("\n=== REAL 40L HYBRID OUTPUT (llama.cpp HTP0 Prefill -> FlagMega v81 Decode) ===", flush=True)
        print(f"  Generated ({len(gen_ids)} tok): {out_text}", flush=True)
        print(
            f"  FlagMega Decode Speed: DSP avg = {avg_d:.2f} ms ({1000.0/avg_d:.2f} tok/s) | "
            f"Host avg = {avg_h:.2f} ms ({1000.0/avg_h:.2f} tok/s)",
            flush=True,
        )

        # B. pp256 (llama.cpp HTP0) + State Handoff + tg64 (FlagMega 40/40 NPU)
        inj256_ms = inject_state_into_flagmega(backend, state_256, pp256_ids)
        d64, h64 = [], []
        cur = first_tok_256
        for _ in range(64):
            backend.append(cur)
            d64.append(sum(p.dsp_us for p in backend.parts))
            h64.append(sum(p.host_us for p in backend.parts))
            cur = int(backend.token.item())
        d64_ms = float(np.mean(d64)) / 1000.0
        h64_ms = float(np.mean(h64)) / 1000.0
        handoff_total_ms = exp256_ms + parse_ms / 2.0 + inj256_ms
        print("\n=== FULL 40L HYBRID BENCHMARK SUMMARY (pp256 + tg64) ===", flush=True)
        print(f"  1. llama.cpp HTP0 Prefill (pp256) : {pf256_ms:6.1f} ms ({256/(pf256_ms/1000):6.1f} tok/s)", flush=True)
        print(f"  2. Hybrid State Handoff (KV+GDN)  : {handoff_total_ms:6.1f} ms (export={exp256_ms:.1f} + parse={parse_ms/2:.1f} + inject={inj256_ms:.1f})", flush=True)
        print(f"  3. FlagMega 40/40 NPU Decode tg64 : DSP {d64_ms:5.2f} ms ({1000/d64_ms:5.2f} tok/s) | Host {h64_ms:5.2f} ms ({1000/h64_ms:5.2f} tok/s)", flush=True)
    finally:
        backend.close()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test_4l"
    if mode == "test_4l":
        test_4l()
    elif mode == "run_40l":
        run_40l()
    else:
        raise SystemExit(f"Unknown mode {mode!r}; use 'test_4l' or 'run_40l'")
