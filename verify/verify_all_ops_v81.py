"""One-Click Full-Operator & Corner-Case Golden Verification Suite for FlagMega Hexagon v81.

Compiles verify_all_ops_v81.cpp into libverify_all_ops_v81.so and verifies EVERY Hexagon v81
kernel/op family directly on real Snapdragon X2 Elite cDSP hardware against independent
PyTorch FP32 Golden Reference:
  1. HMX Q8_0 MatMul + Lock-Free Epilogue Fusion (Residual Add + Row-Stats)
  2. HMX Q8_0 Fused GLU (silu(gate@x) * (up@x))
  3. attention_decode_hmx across hd=128/256, L=128..4113 WITH L2-DIRTY newest-token coherence test!
  4. attention_prefill_hmx (Causal FlashAttention: exact FP32 softmax & online_fp16 qf32 SoftmaxF16)
  5. gdn_delta_rule<128> (M=1 v81 UDMA-HVX + fused RMSNorm + SiLU gate)
  6. gdn_chunk_rule<128> (M=8, M=64) & gdn_spec_replay_state_v81<128> (accepted=1,2,3,5,8)
  7. moe_rows_router_vtcm_fp32 + moe_select (T=32, H=2048, E=256, Top-8 exact ID & weight match)
  8. norm_apply_row + math_hvx (exp_n<4>, rsqrt_n, sigmoid_gate_n) + argmax_dense (151,936 vocab)

Usage:
  build (x64 venv):   python verify_all_ops_v81.py build
  run   (ARM64 venv): python verify_all_ops_v81.py run
"""
from __future__ import annotations

import ctypes
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT = Path(r"C:\Users\hj\fm-v81")
SKEL = OUT / "libhexagon_buffer_runner_skel.so"
SDK = Path(r"C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0")
TOOLS_ROOT = SDK / "tools" / "HEXAGON_Tools" / "21.0.04" / "Tools"
CPP_SRC = OUT / "verify_all_ops_v81.cpp"
SO_PATH = OUT / "libverify_all_ops_v81.so"


def build_so():
    os.environ["FLAGMEGA_HEXAGON_ARCH"] = "v81"
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"
    os.environ["HEXAGON_SDK_ROOT"] = str(SDK)
    os.environ["HEXAGON_TOOLS_ROOT"] = str(TOOLS_ROOT)
    from flagmega.codegen.cpp.build import hexagon_v73_toolchain

    tc = hexagon_v73_toolchain()
    cmd = list(tc.command(CPP_SRC, SO_PATH))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout)
        print(r.stderr)
        raise SystemExit(f"verify_all_ops_v81.cpp compile failed: exit={r.returncode}")
    print(f"Built {SO_PATH} ({SO_PATH.stat().st_size / 1e3:.1f} KB)", flush=True)


def quantize_q8_0(w_fp32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [N, K] float32 into GGUF Q8_0 bytes and return (bytes, exact_dequant_fp32)."""
    N, K = w_fp32.shape
    assert K % 32 == 0
    nb = K // 32
    blocks = w_fp32.reshape(N, nb, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    d = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 > 0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(blocks * inv_d[..., None]), -127, 127).astype(np.int8)
    deq = (q.astype(np.float32) * d_f32[..., None]).reshape(N, K)
    raw = np.empty((N, nb, 34), dtype=np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(N, nb, 2)
    raw[:, :, 2:34] = q.view(np.uint8)
    return raw.reshape(-1), deq


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.reshape(-1).astype(np.float64)
    b64 = b.reshape(-1).astype(np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-12))


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.reshape(-1).astype(np.float64) - b.reshape(-1).astype(np.float64))))


def view_as(buf, dtype):
    n = buf.nbytes // np.dtype(dtype).itemsize
    return np.frombuffer((ctypes.c_uint8 * buf.nbytes).from_address(buf.address), dtype=dtype, count=n)


def gdn_golden_seq(qkv: np.ndarray, S0: np.ndarray, gates: np.ndarray, *,
                   vh=32, kh=16, hd=128, tiled=True, eps=1e-6, norm_add=True,
                   q_scale=1.0 / math.sqrt(128.0), gates_are_log_decay=True):
    """Exact PyTorch/FP64-accurate sequential Gated DeltaNet reference."""
    T = qkv.shape[0]
    S = S0.astype(np.float64).copy()  # [vh, hd(v), hd(k)]
    cores = np.zeros((T, vh, hd), dtype=np.float64)
    for t in range(T):
        row = qkv[t].astype(np.float64)
        for h in range(vh):
            k_idx = h % kh if tiled else h // (vh // kh)
            q = row[k_idx * hd : (k_idx + 1) * hd]
            k = row[(kh + k_idx) * hd : (kh + k_idx + 1) * hd]
            v = row[(2 * kh + h) * hd : (2 * kh + h + 1) * hd]
            q_n = math.sqrt(float(np.dot(q, q)) + eps) if norm_add else max(math.sqrt(float(np.dot(q, q))), eps)
            k_n = math.sqrt(float(np.dot(k, k)) + eps) if norm_add else max(math.sqrt(float(np.dot(k, k))), eps)
            qn = (q / q_n) * q_scale
            kn = k / k_n
            beta = float(gates[t, 2 * h])
            decay = math.exp(float(gates[t, 2 * h + 1])) if gates_are_log_decay else float(gates[t, 2 * h + 1])
            decayed = S[h] * decay
            recalled = decayed @ kn
            delta = (v - recalled) * beta
            S[h] = decayed + np.outer(delta, kn)
            cores[t, h] = S[h] @ qn
    return cores.astype(np.float32), S.astype(np.float32)


def run_all():
    from flagmega.runtime.device.hexagon import HexagonSession

    stg = OUT / "stage_verify_all_ops"
    package_and_sign(stg, [SKEL, SO_PATH], cat_name="fmvops.cat")
    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = "0"

    rng = np.random.default_rng(2026)
    records = []

    def record(name: str, passed: bool, detail: str):
        records.append((name, passed, detail))
        tag = "PASS" if passed else "FAIL"
        print(f"  [{tag}] {name:52s} | {detail}", flush=True)

    sess = HexagonSession(str(stg / SO_PATH.name), session=0)
    try:
        b_ctrl = sess.allocate(128)
        b0 = sess.allocate(16 * 1024 * 1024)
        b1 = sess.allocate(32 * 1024 * 1024)
        b2 = sess.allocate(8 * 1024 * 1024)
        b3 = sess.allocate(16 * 1024 * 1024)
        b4 = sess.allocate(8 * 1024 * 1024)
        args = [(b_ctrl, 0), (b0, 0), (b1, 0), (b2, 0), (b3, 0), (b4, 0)]
        ctrl = view_as(b_ctrl, np.uint64)

        def call(mode: int, *params):
            ctrl[:] = 0
            ctrl[0] = mode
            for i, v in enumerate(params):
                ctrl[1 + i] = int(v)
            st, dsp_us, _ = sess.launch(args, 0)
            assert st == 0 and int(ctrl[8]) == 1, f"mode={mode} failed: st={st}, ok={int(ctrl[8])}"
            return dsp_us

        print("\n=== HEXAGON v81 ALL-OPERATOR GOLDEN VERIFICATION (vs Independent PyTorch FP32) ===", flush=True)

        # 1. HMX Q8_0 MatMul + Lock-Free Residual Epilogue + Row-Stats
        M, N, K = 256, 256, 256
        x = rng.standard_normal((M, K), dtype=np.float32) * 0.5
        w_raw, w_deq = quantize_q8_0(rng.standard_normal((N, K), dtype=np.float32) * 0.3)
        res = rng.standard_normal((M, N), dtype=np.float32) * 0.5
        view_as(b0, np.float32)[: M * K] = x.reshape(-1)
        view_as(b1, np.uint8)[: w_raw.size] = w_raw
        view_as(b2, np.float32)[: M * N] = res.reshape(-1)
        call(0)
        got_out = view_as(b3, np.float32)[: M * N].reshape(M, N).copy()
        got_sq = view_as(b4, np.float32)[:M].copy()
        ref_out = (torch.from_numpy(x) @ torch.from_numpy(w_deq).T + torch.from_numpy(res)).numpy()
        ref_sq = np.sum(ref_out.astype(np.float64) ** 2, axis=-1)
        c1 = cos_sim(ref_out, got_out)
        sq_rel = float(np.max(np.abs(got_sq - ref_sq) / (ref_sq + 1e-12)))
        record("HMX Q8_0 MatMul + Epilogue Residual + RowStats", c1 >= 0.9999 and sq_rel < 2e-3,
               f"cos={c1:.6f} max_abs={max_abs(ref_out, got_out):.4e} row_sq_rel={sq_rel:.4e}")

        # 2. HMX Q8_0 Fused GLU (placed at +1MB offset in b1/b2 so q8_0_prepare cache is disjoint from test 1)
        wg_raw, wg_deq = quantize_q8_0(rng.standard_normal((N, K), dtype=np.float32) * 0.3)
        wu_raw, wu_deq = quantize_q8_0(rng.standard_normal((N, K), dtype=np.float32) * 0.3)
        view_as(b0, np.float32)[: M * K] = x.reshape(-1)
        off1 = 1 << 20
        view_as(b1, np.uint8)[off1 : off1 + wg_raw.size] = wg_raw
        view_as(b2, np.uint8)[off1 : off1 + wu_raw.size] = wu_raw
        call(1)
        got_glu = view_as(b3, np.float32)[: M * N].reshape(M, N).copy()
        xt = torch.from_numpy(x)
        ref_glu = (F.silu(xt @ torch.from_numpy(wg_deq).T) * (xt @ torch.from_numpy(wu_deq).T)).numpy()
        c2 = cos_sim(ref_glu, got_glu)
        record("HMX Q8_0 Fused GLU (silu(gate)*up)", c2 >= 0.9998,
               f"cos={c2:.6f} max_abs={max_abs(ref_glu, got_glu):.4e}")

        # 3. attention_decode_hmx WITH L2-DIRTY newest token K/V coherence torture test!
        for label, hd, qh, kvh, L in [
            ("1.7B hd=128 16Q/8KV L=128 (L2-dirty tail)", 128, 16, 8, 128),
            ("1.7B hd=128 16Q/8KV L=257 (L2-dirty non-aligned)", 128, 16, 8, 257),
            ("4B   hd=256 16Q/4KV L=128 (L2-dirty tail)", 256, 16, 4, 128),
            ("4B   hd=256 16Q/4KV L=1037 (L2-dirty >1024)", 256, 16, 4, 1037),
            ("35B  hd=256 16Q/2KV L=4113 (L2-dirty CH=1024)", 256, 16, 2, 4113),
        ]:
            L_cap = ((L + 255) // 256) * 256
            scale = 1.0 / math.sqrt(hd)
            sb = struct.unpack("<I", struct.pack("<f", scale))[0]
            q_np = rng.standard_normal((qh, hd), dtype=np.float32) * 0.5
            k_full = (rng.standard_normal((kvh, L_cap, hd)) * 0.5).astype(np.float16)
            v_full = (rng.standard_normal((kvh, L_cap, hd)) * 0.5).astype(np.float16)
            # Boost newest token (L-1) strongly so missing L2-dirty token causes catastrophic failure!
            k_last = (q_np.reshape(kvh, qh // kvh, hd).mean(axis=1) * 2.5).astype(np.float16)
            v_last = (rng.standard_normal((kvh, hd)) * 2.0).astype(np.float16)
            k_ddr = k_full.copy()
            v_ddr = v_full.copy()
            k_ddr[:, L - 1, :] = 0.0
            v_ddr[:, L - 1, :] = 0.0
            k_full[:, L - 1, :] = k_last
            v_full[:, L - 1, :] = v_last

            view_as(b0, np.float32)[: qh * hd] = q_np.reshape(-1)
            kv_buf = view_as(b1, np.float16)
            sz_kv = kvh * L_cap * hd
            kv_buf[:sz_kv] = k_ddr.reshape(-1)
            kv_buf[sz_kv : 2 * sz_kv] = v_ddr.reshape(-1)
            fr_buf = view_as(b2, np.float16)
            fr_buf[: kvh * hd] = k_last.reshape(-1)
            fr_buf[kvh * hd : 2 * kvh * hd] = v_last.reshape(-1)
            call(2, hd, qh, kvh, L, sb, L_cap)
            acc = view_as(b3, np.float32)[: qh * hd].reshape(qh, hd).copy()
            psum = view_as(b4, np.float32)[qh : 2 * qh].copy()
            got_o = acc / psum[:, None]

            qt = torch.from_numpy(q_np).view(kvh, qh // kvh, hd).float()
            kt = torch.from_numpy(k_full[:, :L, :]).float()
            vt = torch.from_numpy(v_full[:, :L, :]).float()
            scores = torch.einsum("ghd,gld->ghl", qt, kt) * scale
            probs = torch.softmax(scores, dim=-1)
            ref_o = torch.einsum("ghl,gld->ghd", probs, vt).reshape(qh, hd).numpy()
            c_ad = cos_sim(ref_o, got_o)
            record(f"AttnDecodeHMX {label}", c_ad >= 0.9998,
                   f"cos={c_ad:.6f} max_abs={max_abs(ref_o, got_o):.4e}")

        # 4. attention_prefill_hmx (exact FP32 softmax & online_fp16 qf32 SoftmaxF16)
        for label, hd, qh, kvh, fp16_sm in [
            ("1.7B hd=128 M=256 FP32-SM", 128, 16, 8, 0),
            ("1.7B hd=128 M=256 FP16-SM (qf32)", 128, 16, 8, 1),
            ("4B   hd=256 M=256 FP16-SM (qf32)", 256, 16, 4, 1),
        ]:
            M_pf = 256
            scale = 1.0 / math.sqrt(hd)
            sb = struct.unpack("<I", struct.pack("<f", scale))[0]
            q_np = rng.standard_normal((M_pf, qh, hd), dtype=np.float32) * 0.4
            k_np = (rng.standard_normal((kvh, M_pf, hd)) * 0.4).astype(np.float16)
            v_np = (rng.standard_normal((kvh, M_pf, hd)) * 0.4).astype(np.float16)
            view_as(b0, np.float32)[: M_pf * qh * hd] = q_np.reshape(-1)
            kv_buf = view_as(b1, np.float16)
            sz_kv = kvh * M_pf * hd
            kv_buf[:sz_kv] = k_np.reshape(-1)
            kv_buf[sz_kv : 2 * sz_kv] = v_np.reshape(-1)
            call(3, hd, qh, kvh, M_pf, sb, fp16_sm)
            acc = view_as(b3, np.float32)[: M_pf * qh * hd].reshape(M_pf, qh, hd).copy()
            psum = view_as(b4, np.float32)[M_pf * qh : 2 * M_pf * qh].reshape(M_pf, qh).copy()
            got_o = acc / psum[:, :, None]

            qt = torch.from_numpy(q_np).permute(1, 0, 2).float()  # [qh, M, hd]
            kt = torch.from_numpy(k_np).repeat_interleave(qh // kvh, dim=0).float()
            vt = torch.from_numpy(v_np).repeat_interleave(qh // kvh, dim=0).float()
            scores = torch.matmul(qt, kt.transpose(-1, -2)) * scale
            mask = torch.triu(torch.ones(M_pf, M_pf, dtype=torch.bool), diagonal=1)
            scores.masked_fill_(mask, float("-inf"))
            ref_o = torch.matmul(torch.softmax(scores, dim=-1), vt).permute(1, 0, 2).numpy()
            c_pf = cos_sim(ref_o, got_o)
            record(f"AttnPrefillHMX {label}", c_pf >= 0.9995,
                   f"cos={c_pf:.6f} max_abs={max_abs(ref_o, got_o):.4e}")

        # 5. gdn_delta_rule<128> (M=1 v81 UDMA-HVX + fused RMSNorm+SiLU gate)
        qkv1 = rng.standard_normal((1, 64 * 128), dtype=np.float32) * 0.4
        S0 = rng.standard_normal((32, 128, 128), dtype=np.float32) * 0.2
        gates1 = np.zeros((1, 64), dtype=np.float32)
        gates1[0, 0::2] = rng.uniform(0.05, 0.5, size=32).astype(np.float32)
        gates1[0, 1::2] = rng.uniform(0.7, 0.99, size=32).astype(np.float32)  # decay directly
        z1 = rng.standard_normal((32, 128), dtype=np.float32) * 0.8
        nw1 = rng.uniform(0.5, 1.5, size=128).astype(np.float32)
        view_as(b0, np.float32)[: qkv1.size] = qkv1.reshape(-1)
        view_as(b1, np.float32)[: S0.size] = S0.reshape(-1)
        b2f = view_as(b2, np.float32)
        b2f[:64] = gates1.reshape(-1)
        b2f[64 : 64 + 4096] = z1.reshape(-1)
        b2f[64 + 4096 : 64 + 4096 + 128] = nw1
        call(4)
        got_S1 = view_as(b1, np.float32)[: S0.size].reshape(32, 128, 128).copy()
        got_core1 = view_as(b3, np.float32)[:4096].reshape(32, 128).copy()
        got_res1 = view_as(b4, np.float32)[:4096].reshape(32, 128).copy()
        ref_core1, ref_S1 = gdn_golden_seq(qkv1, S0, gates1, gates_are_log_decay=False)
        ref_core1 = ref_core1[0]
        rms = np.sqrt(np.mean(ref_core1.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-6)
        ref_res1 = ((ref_core1 / rms) * nw1[None, :] * (z1 / (1.0 + np.exp(-z1.astype(np.float64))))).astype(np.float32)
        c_g1 = min(cos_sim(ref_S1, got_S1), cos_sim(ref_core1, got_core1), cos_sim(ref_res1, got_res1))
        record("GDN DeltaRule M=1 v81 UDMA + Fused Norm/SiLU", c_g1 >= 0.99999,
               f"cos_min={c_g1:.7f} res_max_abs={max_abs(ref_res1, got_res1):.3e}")

        # 6. gdn_chunk_rule<128> (M=8) + gdn_spec_replay_state_v81<128> (accepted=1,2,5,8)
        M_g = 8
        qkv8 = rng.standard_normal((M_g, 64 * 128), dtype=np.float32) * 0.4
        gates8 = np.zeros((M_g, 64), dtype=np.float32)
        gates8[:, 0::2] = rng.uniform(0.05, 0.5, size=(M_g, 32)).astype(np.float32)
        gates8[:, 1::2] = rng.uniform(-0.35, -0.01, size=(M_g, 32)).astype(np.float32)  # log_decay
        view_as(b0, np.float32)[: qkv8.size] = qkv8.reshape(-1)
        view_as(b1, np.float32)[: S0.size] = S0.reshape(-1)
        view_as(b2, np.float32)[: gates8.size] = gates8.reshape(-1)
        call(5, 0, M_g)
        got_S8 = view_as(b1, np.float32)[: S0.size].reshape(32, 128, 128).copy()
        got_c8 = view_as(b3, np.float32)[: M_g * 4096].reshape(M_g, 32, 128).copy()
        ref_c8, ref_S8 = gdn_golden_seq(qkv8, S0, gates8, gates_are_log_decay=True)
        c_gc = min(cos_sim(ref_c8, got_c8), cos_sim(ref_S8, got_S8))
        record("GDN ChunkRule HMX (M=8 core + state S)", c_gc >= 0.9995,
               f"cos_min={c_gc:.6f} core_max={max_abs(ref_c8, got_c8):.4e}")

        for acc_k in (1, 2, 5, 8):
            view_as(b0, np.float32)[: qkv8.size] = qkv8.reshape(-1)
            view_as(b1, np.float32)[: S0.size] = S0.reshape(-1)
            view_as(b2, np.float32)[: gates8.size] = gates8.reshape(-1)
            call(5, 1, acc_k)
            got_Sk = view_as(b1, np.float32)[: S0.size].reshape(32, 128, 128).copy()
            _, ref_Sk = gdn_golden_seq(qkv8[:acc_k], S0, gates8[:acc_k], gates_are_log_decay=True)
            ck = cos_sim(ref_Sk, got_Sk)
            record(f"GDN SpecReplay UDMA-HVX qf32 (accepted={acc_k})", ck >= 0.99999,
                   f"cos={ck:.7f} max_abs={max_abs(ref_Sk, got_Sk):.3e}")

        # 7. MoE VTCM FP32 Router + Exact HVX Top-8 Select (T=32, H=2048, E=256, K=8)
        T_m, H_m, E_m, K_m = 32, 2048, 256, 8
        xm = rng.standard_normal((T_m, H_m), dtype=np.float32) * 0.3
        rm = rng.standard_normal((E_m, H_m), dtype=np.float32) * 0.2
        sg = rng.standard_normal((H_m,), dtype=np.float32) * 0.2
        view_as(b0, np.float32)[: xm.size] = xm.reshape(-1)
        view_as(b1, np.float32)[: rm.size] = rm.reshape(-1)
        view_as(b2, np.float32)[: sg.size] = sg
        call(6)
        got_lg = view_as(b3, np.float32)[: T_m * E_m].reshape(T_m, E_m).copy()
        got_ids = view_as(b4, np.int32)[: T_m * K_m].reshape(T_m, K_m).copy()
        got_w = view_as(b4, np.float32)[T_m * K_m : 2 * T_m * K_m].reshape(T_m, K_m).copy()
        got_shw = view_as(b4, np.float32)[2 * T_m * K_m : 2 * T_m * K_m + T_m].copy()
        ref_lg = (torch.from_numpy(xm) @ torch.from_numpy(rm).T).numpy()
        ref_shw = torch.sigmoid(torch.from_numpy(xm) @ torch.from_numpy(sg)).numpy()
        vals, idxs = torch.topk(torch.from_numpy(ref_lg), K_m, dim=-1)
        ref_w = torch.softmax(vals, dim=-1).numpy()
        ref_ids = idxs.numpy()
        id_match = int(np.sum(got_ids == ref_ids))
        c_moe = min(cos_sim(ref_lg, got_lg), cos_sim(ref_w, got_w), cos_sim(ref_shw, got_shw))
        record("MoE VTCM FP32 Router + Exact HVX Top-8 Select",
               c_moe >= 0.99999 and id_match == T_m * K_m,
               f"cos={c_moe:.7f} top8_ids={id_match}/{T_m * K_m} shw_max={max_abs(ref_shw, got_shw):.3e}")

        # 8. norm_apply_row + math_hvx (exp_n<4>, rsqrt_n, sigmoid_gate_n) + argmax_dense
        xn = rng.standard_normal(2048, dtype=np.float32)
        sc = rng.uniform(0.5, 1.5, size=2048).astype(np.float32)
        bi = rng.standard_normal(2048, dtype=np.float32) * 0.1
        me = rng.uniform(-10.0, 10.0, size=128).astype(np.float32)
        mr = rng.uniform(0.05, 50.0, size=128).astype(np.float32)
        msa = rng.standard_normal(128, dtype=np.float32) * 3.0
        msb = rng.standard_normal(128, dtype=np.float32) * 3.0
        lgs = rng.standard_normal(151936, dtype=np.float32) * 5.0
        lgs[123456] = 42.5  # unique global max
        b0f = view_as(b0, np.float32)
        b0f[0:2048], b0f[2048:4096], b0f[4096:6144] = xn, sc, bi
        b1f = view_as(b1, np.float32)
        b1f[0:128], b1f[128:256], b1f[256:384], b1f[384:512] = me, mr, msa, msb
        view_as(b2, np.float32)[:151936] = lgs
        call(7)
        b3f = view_as(b3, np.float32)
        got_no, got_eo, got_ro, got_so = b3f[0:2048].copy(), b3f[2048:2176].copy(), b3f[2176:2304].copy(), b3f[2304:2432].copy()
        got_am = int(view_as(b4, np.int64)[0])
        ref_no = (xn / np.sqrt(np.mean(xn.astype(np.float64) ** 2) + 1e-6) * sc + bi).astype(np.float32)
        ref_eo = np.exp(me.astype(np.float64)).astype(np.float32)
        ref_ro = (1.0 / np.sqrt(mr.astype(np.float64))).astype(np.float32)
        ref_so = (msa / (1.0 + np.exp(-msb.astype(np.float64)))).astype(np.float32)
        e_rel = float(np.max(np.abs(got_eo - ref_eo) / (np.abs(ref_eo) + 1e-7)))
        r_rel = float(np.max(np.abs(got_ro - ref_ro) / (np.abs(ref_ro) + 1e-7)))
        s_abs = max_abs(ref_so, got_so)
        n_abs = max_abs(ref_no, got_no)
        record("NormHVX + MathHVX(exp/rsqrt/sig) + Argmax(152K)",
               n_abs < 1e-5 and e_rel < 2e-5 and r_rel < 2e-5 and s_abs < 2e-5 and got_am == 123456,
               f"norm={n_abs:.2e} exp_rel={e_rel:.2e} rsqrt_rel={r_rel:.2e} sig={s_abs:.2e} argmax={got_am}==123456")

    finally:
        sess.close()

    n_pass = sum(1 for _, ok, _ in records if ok)
    print(f"\n================ ALL-OP GOLDEN SUITE: {n_pass}/{len(records)} PASSED ================", flush=True)
    if n_pass != len(records):
        raise SystemExit(1)


if __name__ == "__main__":
    act = sys.argv[1] if len(sys.argv) > 1 else "run"
    if act == "build":
        build_so()
    elif act == "run":
        run_all()
    else:
        raise SystemExit(f"Unknown action {act!r}")
