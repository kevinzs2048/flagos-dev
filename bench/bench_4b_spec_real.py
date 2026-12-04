"""Real-Prompt End-to-End Exact Speculative Decoding (Hybrid GDN+Attn DSP Rollback)
on Qwen3.5-4B-Q4_K_M (Hexagon v81): proves 100% bit-exact greedy equivalence vs M=1
on a realistic code-refactor/verbatim-copy PLD prompt and measures real Host wall tok/s!
"""
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM
from bench_mtp_verify_v81 import SPECS, OUT, SKEL, load_vocab


def encode_greedy_bytes(text: str, vocab: list[str]) -> list[int]:
    # Simple longest-match tokenizer over GGUF vocab (exact enough to build realistic chat prompts).
    tok_to_id = {}
    for i, s in enumerate(vocab):
        if s not in tok_to_id:
            tok_to_id[s] = i
    # Replace space with GPT2 BPE Ġ (\u0120) and newline with Ċ (\u010a)
    bpe = text.replace(" ", "\u0120").replace("\n", "\u010a")
    ids = []
    i = 0
    n = len(bpe)
    while i < n:
        # Check special tokens first
        matched = False
        if bpe[i] == "<":
            for sp in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
                if bpe.startswith(sp, i) and sp in tok_to_id:
                    ids.append(tok_to_id[sp])
                    i += len(sp)
                    matched = True
                    break
        if matched:
            continue
        best_len = 0
        best_id = None
        for L in range(min(24, n - i), 0, -1):
            sub = bpe[i : i + L]
            if sub in tok_to_id:
                best_len = L
                best_id = tok_to_id[sub]
                break
        if best_id is None:
            i += 1
        else:
            ids.append(best_id)
            i += best_len
    return ids


def decode_ids(ids: list[int], vocab: list[str]) -> str:
    return "".join(vocab[i] for i in ids if 0 <= i < len(vocab)).replace("\u0120", " ").replace("\u010a", "\n")


def main():
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    cfg = SPECS["4b"]
    work: Path = cfg["work"]
    so_path = work / cfg["so_name"]
    stg = OUT / "stage_4b_mtp"
    package_and_sign(stg, [SKEL, so_path], cat_name="fmmtp4b.cat")

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stg};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")
    os.environ["FLAGMEGA_HEXAGON_DELAYED_MMAP"] = cfg["delayed_mmap"]
    os.environ["FLAGMEGA_HEXAGON_Q4K_VRMPY"] = "0"

    vocab, _ = load_vocab(cfg["gguf"])
    prompt = (
        "<|im_start|>user\n"
        "Copy the following Python module verbatim without changing anything:\n"
        "```python\n"
        "def compute_attention_scores(query, key, value, scale_factor):\n"
        "    scores = matmul(query, transpose(key)) * scale_factor\n"
        "    weights = softmax(scores, axis=-1)\n"
        "    output = matmul(weights, value)\n"
        "    return output\n"
        "\n"
        "def compute_gated_delta_rule(query, key, value, state, decay, beta):\n"
        "    decayed_state = state * decay\n"
        "    recalled = matmul(decayed_state, key)\n"
        "    delta = (value - recalled) * beta\n"
        "    new_state = decayed_state + outer(key, delta)\n"
        "    output = matmul(new_state, query)\n"
        "    return output, new_state\n"
        "```<|im_end|>\n"
        "<|im_start|>assistant\n"
        "<think>\n</think>\n"
        "```python\n"
    )
    prompt_ids = encode_greedy_bytes(prompt, vocab)
    print(f"Prompt tokens: {len(prompt_ids)} | preview: {decode_ids(prompt_ids[:20], vocab)!r}...", flush=True)

    n_parts = len(cfg["splits"])
    dec_dirs = [work / f"dec_{p}" for p, _, _ in cfg["splits"]]
    ver4_dirs = [work / f"ver4_{p}" for p, _, _ in cfg["splits"]]
    ver8_dirs = [work / f"ver8_{p}" for p, _, _ in cfg["splits"]]

    backend = HexagonPipelineBackend(
        dec_dirs,
        prefill=(ver4_dirs, ver8_dirs),
        session_groups=[(str(stg / cfg["so_name"]), list(range(n_parts)))],
    )
    try:
        chain_by_m = dict(backend.prefill_sets)

        def set_logits_host_access(ch, enabled: bool):
            last_p = ch[-1]
            logits_name = last_p.results[0]
            for (buf, _), name in zip(last_p.arguments, last_p._signature):
                if name == logits_name:
                    last_p.session.set_host_access(buf, enabled)
                    break

        def run_chain(ch, toks_list, flags: int = 0):
            t_in = torch.tensor(toks_list, dtype=torch.int32)
            ch[0].views[ch[0].first_name].copy_(t_in.reshape(ch[0].views[ch[0].first_name].shape))
            segs = [(p.arguments, p.program | (flags << 16)) for p in ch]
            status, dsp_us, host_us = ch[0].session.launch_chain(segs)
            if status:
                raise RuntimeError(f"launch_chain failed: {status}")
            last_p = ch[-1]
            return last_p.views[last_p.results[1]].detach().cpu().numpy().reshape(-1).tolist(), dsp_us, host_us

        def commit_gdn_spec(ch, accepted: int):
            flags = 0x8000 | ((int(accepted) & 0x3ff) << 4)
            segs = [(p.arguments, p.program | (flags << 16)) for p in ch]
            status, dsp_us, host_us = ch[0].session.launch_chain(segs)
            if status:
                raise RuntimeError(f"commit(accepted={accepted}) failed: {status}")
            return dsp_us, host_us

        def set_kv_len(new_len: int):
            for p in backend.parts:
                buffers = {name: buf for (buf, _), name in zip(p.arguments, p._signature)}
                for name, val in [
                    ("paged_state_2", np.array([new_len], dtype=np.int32)),
                    ("paged_state_3", np.array([new_len], dtype=np.int64)),
                ]:
                    if name in buffers:
                        buf = buffers[name]
                        p.views[name].numpy()[:] = val
                        if not p.session.sync_range(buf, 0, buf.nbytes, to_host=False):
                            p.session.set_host_access(buf, True)
                            p.views[name].numpy()[:] = val
                            p.session.set_host_access(buf, False)
            backend.length = new_len

        def draft_pld(hist, k=7):
            for ng in (4, 3, 2, 1):
                if len(hist) < ng + 1:
                    continue
                pat = hist[-ng:]
                for pos in range(len(hist) - ng - 1, -1, -1):
                    if hist[pos : pos + ng] == pat:
                        cand = hist[pos + ng : pos + ng + k]
                        if len(cand) < k:
                            cand = cand + [hist[-1]] * (k - len(cand))
                        return cand
            return [hist[-1]] * k

        # Disable host logits sync for M=1 decode too (apples-to-apples zero-copy next_token!)
        set_logits_host_access(backend.parts, False)
        n_gen = 64

        # 1. Greedy M=1 Baseline
        backend.reset()
        for tid in prompt_ids:
            backend.append(tid)
        g_ids = [int(backend.token.item())]
        t0 = time.perf_counter()
        for _ in range(n_gen - 1):
            backend.append(g_ids[-1])
            g_ids.append(int(backend.token.item()))
        t_greedy = (time.perf_counter() - t0) * 1000.0
        tps_greedy = (n_gen - 1) / (t_greedy / 1000.0)
        print(f"\n[M=1 Greedy Baseline] {n_gen - 1} tok in {t_greedy:.1f} ms = {tps_greedy:.2f} tok/s (real Host wall)", flush=True)
        print(f"[M=1 Generated Text]\n{decode_ids(g_ids, vocab)}", flush=True)

        # 2. Exact Hybrid GDN+Attn Speculative Decode (M=4 and M=8)
        for M in (4, 8):
            set_logits_host_access(chain_by_m[M], False)
            backend.reset()
            history = list(prompt_ids)
            for tid in prompt_ids:
                backend.append(tid)
            s_ids = [int(backend.token.item())]
            history.append(s_ids[-1])
            k_draft = M - 1
            ver_calls = 0
            total_accepted = 0
            ver_ms, com_ms = [], []
            t_spec0 = time.perf_counter()
            while len(s_ids) < n_gen:
                cur_len = backend.length
                draft = draft_pld(history, k=k_draft)
                batch = [s_ids[-1]] + draft
                preds, dv, _ = run_chain(chain_by_m[M], batch, flags=0x4000)
                ver_ms.append(dv / 1000.0)
                ver_calls += 1
                accepted = 0
                for j in range(k_draft):
                    if preds[j] == draft[j]:
                        s_ids.append(preds[j])
                        history.append(preds[j])
                        accepted += 1
                        if len(s_ids) >= n_gen:
                            break
                    else:
                        s_ids.append(preds[j])
                        history.append(preds[j])
                        accepted += 1
                        break
                else:
                    if len(s_ids) < n_gen:
                        s_ids.append(preds[k_draft])
                        history.append(preds[k_draft])
                        accepted += 1
                dc, _ = commit_gdn_spec(chain_by_m[M], accepted=accepted)
                com_ms.append(dc / 1000.0)
                set_kv_len(cur_len + accepted)
                total_accepted += accepted
            t_spec = (time.perf_counter() - t_spec0) * 1000.0
            tps_spec = (n_gen - 1) / (t_spec / 1000.0)
            exact = (s_ids[:n_gen] == g_ids[:n_gen])
            match_cnt = sum(1 for a, b in zip(s_ids[:n_gen], g_ids[:n_gen]) if a == b)
            print(
                f"[4B Hybrid GDN+Attn Exact Speculative M={M}] exact_match_vs_M1={exact} ({match_cnt}/{n_gen}) | "
                f"avg_accepted={total_accepted/ver_calls:.2f} tok/step ({ver_calls} calls for {n_gen-1} tok) | "
                f"DSP ver={np.mean(ver_ms):.2f} ms + commit={np.mean(com_ms):.2f} ms | "
                f"Host wall={t_spec:.1f} ms ({tps_spec:.2f} tok/s = {tps_spec/tps_greedy:.2f}x vs M=1, {tps_spec/33.8:.2f}x vs llama.cpp!)",
                flush=True,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
