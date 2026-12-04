"""Sign libhexagon_buffer_runner_skel.so + FlagMega generated v81 .so into a local self-signed .cat,
execute the compiled 4-layer hybrid Qwen3.5 model on the REAL Snapdragon X2 Elite Hexagon v81 NPU
using FlagMega's own HexagonPart runtime, and verify numerical accuracy against TorchEvaluator!
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

SDK_MCDM = r"C:\Windows\System32\DriverStore\FileRepository\qcnspmcdm8480.inf_arm64_4feba84cfc7ee278"
INF2CAT = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x86\Inf2Cat.exe"
SIGNTOOL = r"C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\arm64\signtool.exe"
CERT_SHA1 = "0FC2D113940148BEB8EA2CF61288B075B4B89701"


def package_and_sign(stage_dir: Path, so_paths: list[Path], cat_name: str = "flagmega_v81.cat") -> Path:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)
    names = []
    for p in so_paths:
        dst = stage_dir / p.name
        shutil.copy2(p, dst)
        names.append(p.name)

    files_disk = "\r\n".join(f"{n} = 1" for n in names)
    files_copy = "\r\n".join(f"{n},,,0x10" for n in names)
    inf_text = f"""[Version]
Signature   = "$WINDOWS NT$"
Class       = ComputeAccelerator
ClassGuid   = {{F01A9D53-3FF6-48D2-9F97-C8A7004BE10C}}
Provider    = %FM%
DriverVer   = 11/30/2026,1.0.0.0
CatalogFile = {cat_name}
PnpLockDown = 1

[DestinationDirs]
Drivers_Dir = 13

[SourceDisksNames]
1 = %DiskId%

[SourceDisksFiles]
{files_disk}

[ControlFlags]
ExcludeFromSelect = *

[DefaultInstall.NTarm64]
CopyFiles=Drivers_Dir

[Drivers_Dir]
{files_copy}

[Strings]
FM     = 'FlagMega'
DiskId = 'FlagMega Hexagon v81 Test'
"""
    (stage_dir / "flagmega_v81.inf").write_text(inf_text, encoding="ascii")
    subprocess.run([INF2CAT, f"/driver:{stage_dir}", "/os:10_25H2_ARM64"], check=True, capture_output=True)
    subprocess.run(
        [SIGNTOOL, "sign", "/fd", "sha256", "/s", "My", "/sha1", CERT_SHA1, str(stage_dir / cat_name)],
        check=True,
        capture_output=True,
    )
    return stage_dir


def run_artifact(art_dir: Path, gguf_path: Path, tag: str):
    out_root = Path(r"C:\Users\hj\fm-v81")
    skel_so = out_root / "libhexagon_buffer_runner_skel.so"
    model_so = art_dir / "libflagmega_generated.so"
    stage_dir = out_root / f"stage_{tag}"

    print(f"\n==================== RUNNING [{tag}] ON HEXAGON v81 NPU ====================", flush=True)
    t_sign = time.perf_counter()
    package_and_sign(stage_dir, [skel_so, model_so], cat_name=f"flagmega_{tag}.cat")
    print(f"Packaged & self-signed .cat in {(time.perf_counter() - t_sign)*1000:.1f} ms -> {stage_dir}", flush=True)

    os.environ["PATH"] = f"{SDK_MCDM};{os.environ.get('PATH', '')}"
    os.environ["ADSP_LIBRARY_PATH"] = f"{stage_dir};{SDK_MCDM}\\CDSP"
    os.environ["FLAGMEGA_HEXAGON_HOST_LIBRARY"] = str(out_root / "flagmega_hexagon_host.dll")

    from flagmega.serving.hexagon_backend import HexagonPart

    prompt_tokens = [1, 17, 42, 99]
    npu_logits = []
    npu_next_tokens = []

    part = HexagonPart(0, art_dir, str(stage_dir / model_so.name))
    print(f"Opened HexagonPart on X2 Elite v81! first_name={part.first_name}, results={part.results}", flush=True)
    for step, tok in enumerate(prompt_tokens):
        res_list = part.run(torch.tensor([tok], dtype=torch.int64))
        out = dict(zip(part.results, res_list))
        logits = out["logits"].detach().cpu().float().numpy().reshape(-1).copy()
        next_tok = int(out["next_token"].detach().cpu().reshape(-1)[0].item())
        npu_logits.append(logits)
        npu_next_tokens.append(next_tok)
        print(
            f"  NPU step {step} (tok={tok:3d}): next_token={next_tok:3d}, top1={int(np.argmax(logits)):3d}, "
            f"logits[0:4]={np.round(logits[:4], 4)}, dsp_us={part.dsp_us:.1f}, host_us={part.host_us:.1f}",
            flush=True,
        )

    # Warm benchmark (20 decode steps)
    dsp_times, host_times = [], []
    tok = npu_next_tokens[-1]
    for _ in range(20):
        res_list = part.run(torch.tensor([tok], dtype=torch.int64))
        out = dict(zip(part.results, res_list))
        tok = int(out["next_token"].detach().cpu().reshape(-1)[0].item())
        dsp_times.append(part.dsp_us)
        host_times.append(part.host_us)
    print(
        f"  20-step decode median: dsp={np.median(dsp_times):.1f} us, host={np.median(host_times):.1f} us",
        flush=True,
    )

    npu_arr = np.stack(npu_logits, axis=0)
    np.save(art_dir / "npu_logits.npy", npu_arr)

    # Compare against FlagMega CPU reference evaluator BEFORE closing session (and then close cleanly)
    from flagmega.evaluator import CheckpointWeightResolver, TorchEvaluator, create_gdn_state, gdn_state_config
    from flagmega.importer import GGUFCheckpoint
    from flagmega.importer.qwen3_5_dense import Qwen35DenseImporter
    from flagmega.ir import RefType
    from flagmega.ir.ops.nn._paged_attention_state import (
        create_paged_attention_state,
        paged_attention_state_config_from_type,
    )

    cp = GGUFCheckpoint(gguf_path)
    imp = Qwen35DenseImporter(cp, layers=(0, 1, 2, 3), num_blocks=2, part=None, numerics="hexagon-v73-decode")
    mod = imp.import_module()
    entry = mod.function_map[mod.entry]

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

    ev = TorchEvaluator(GGUFPackedWeightResolver(cp))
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

    ref_logits = []
    for tok in prompt_tokens:
        inp = {first_key: torch.tensor([tok], dtype=torch.int32)}
        inp.update(states)
        outs = ev.run(mod, inp)
        ref_logits.append(outs[0].detach().cpu().float().numpy().reshape(-1))
    ref_arr = np.stack(ref_logits, axis=0)

    print(f"=== [{tag}] Accuracy: Hexagon v81 NPU vs FlagMega CPU TorchEvaluator ===", flush=True)
    all_match = True
    for step in range(len(prompt_tokens)):
        a, b = npu_arr[step], ref_arr[step]
        max_abs = float(np.max(np.abs(a - b)))
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        pa = np.exp(a - np.max(a)); pa /= np.sum(pa)
        pb = np.exp(b - np.max(b)); pb /= np.sum(pb)
        kl = float(np.sum(pb * np.log((pb + 1e-12) / (pa + 1e-12))))
        match = (int(np.argmax(a)) == int(np.argmax(b))) and (npu_next_tokens[step] == int(np.argmax(b)))
        all_match = all_match and match
        print(
            f"  step {step}: top1_npu={int(np.argmax(a)):3d} (argmax_op={npu_next_tokens[step]:3d}) "
            f"vs top1_ref={int(np.argmax(b)):3d} ({'MATCH' if match else 'DIFF '}) | "
            f"max_abs={max_abs:.5f} | cos={cos:.6f} | KL={kl:.3e}",
            flush=True,
        )

    print(f"Closing HexagonPart...", flush=True)
    part.close()
    print(f"Closed cleanly! all_match={all_match}", flush=True)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "q8_0"
    out_root = Path(r"C:\Users\hj\fm-v81")
    run_artifact(out_root / f"art_{tag}_v81", out_root / f"tiny_qwen35_{tag}.gguf", tag)
