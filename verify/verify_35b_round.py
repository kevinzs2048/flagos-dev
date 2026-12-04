"""Verify pf256 vs dec256 accuracy (3 prompts) and long-context decode (0..7936) on lib35b_shared.so."""
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\hj\fm-v81")
from run_tiny_qwen35_v81 import package_and_sign, SDK_MCDM

OUT = Path(r"C:\Users\hj\fm-v81")
WORK = OUT / "art_35b_4l"
SKEL = OUT / "libhexagon_buffer_runner_skel.so"


def main():
    from flagmega.serving.hexagon_backend import HexagonPipelineBackend

    shared_so = WORK / "lib35b_shared.so"
    stg = OUT / "stage_35b_4l"
    package_and_sign(stg, [SKEL, shared_so], cat_name="fm35b.cat")

    os.environ["PATH"] = SDK_MCDM + ";" + os.environ.get("PATH", "")
    os.environ["ADSP_LIBRARY_PATH"] = str(stg) + ";" + SDK_MCDM + r"\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(OUT / "flagmega_hexagon_host.dll")

    staged_so = str(stg / shared_so.name)
    backend = HexagonPipelineBackend(
        [WORK / "dec_p0", WORK / "dec_p1"],
        prefill=[WORK / "pf256_p0", WORK / "pf256_p1"],
        session_groups=[(staged_so, [0, 1])],
    )
    try:
        prompts = [
            ("range(1..256)", list(range(1, 257))),
            ("repeat_7_42_123", ([7, 42, 123] * 86)[:256]),
            ("i*37+11", [(i * 37 + 11) % 1024 for i in range(256)]),
        ]
        print("=== PF256 vs DEC256 ACCURACY ===", flush=True)
        for name, toks in prompts:
            backend.reset()
            backend._prefill_chunk(toks, head=True)
            pf_dsp_ms = sum(p.dsp_us for p in backend.prefill_sets[256]) / 1000.0
            pf_logits = backend.logits.clone().float().reshape(-1)
            backend.reset()
            for t in toks:
                backend.append(t)
            dec_logits = backend.logits.clone().float().reshape(-1)
            cos = F.cosine_similarity(pf_logits.unsqueeze(0), dec_logits.unsqueeze(0)).item()
            p = F.softmax(dec_logits, dim=-1)
            q = F.log_softmax(pf_logits, dim=-1)
            kl = F.kl_div(q, p, reduction="sum").item()
            t_pf, t_dec = int(pf_logits.argmax()), int(dec_logits.argmax())
            match = "MATCH" if t_pf == t_dec else "DIFF"
            print(
                f"  {name:16s}: fin={bool(torch.isfinite(pf_logits).all())} | cos={cos:.6f} | KL={kl:.3e} | top1={t_pf} vs {t_dec} ({match}) | pf_dsp={pf_dsp_ms:.1f}ms",
                flush=True,
            )

        print("\n=== LONG-CONTEXT DECODE (ctx 0..7936) ===", flush=True)
        chunk = [(i * 13 + 7) % 1024 for i in range(256)]
        for ctx in [0, 512, 1024, 4096, 7936]:
            backend.reset()
            for c in range(ctx // 256):
                backend._prefill_chunk(chunk, head=False)
            for i in range(2):
                backend.append(100 + i)
            dsp_us = []
            for i in range(16):
                backend.append(200 + i)
                dsp_us.append(sum(p.dsp_us for p in backend.parts))
            out = backend.logits.float()
            avg_ms = sum(dsp_us) / len(dsp_us) / 1000.0
            min_ms = min(dsp_us) / 1000.0
            print(
                f"  ctx={ctx:4d}: DSP avg={avg_ms:.3f} ms ({1000/avg_ms:.1f} tok/s) | min={min_ms:.3f} ms | fin={bool(torch.isfinite(out).all())}",
                flush=True,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
