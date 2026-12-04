# FlagMega Hexagon v81 — From-Zero Environment Reproduction Guide (Windows 11 ARM64)

This document records the exact software stack, SDK versions, Windows test-signing setup, native build commands, environment variables, and verification gates required to reproduce the **FlagMega on Qualcomm Hexagon v81 (Snapdragon X2 Elite)** environment from a fresh Windows 11 ARM64 machine.

---

## 1. Hardware & OS Baseline

| Component | Verified Specification |
|---|---|
| SoC / NPU | Qualcomm Snapdragon X2 Elite (`X2E88100`), Hexagon cDSP **v81** (`8×128B HVX + 1×HMX + 8 MB VTCM`) |
| OS | Windows 11 ARM64 (25H2) |
| Host RAM | 32 GB LPDDR5X (`~19.914 GiB` Windows MCDM locked `rpcmem` dmabuf cap) |
| MCDM FastRPC Driver | `C:\Windows\System32\DriverStore\FileRepository\qcnspmcdm8480.inf_arm64_*` (contains `libcdsprpc.dll` and `CDSP\`) |

> Find the exact MCDM driver folder on your machine:
> ```powershell
> (Get-ChildItem "C:\Windows\System32\DriverStore\FileRepository" -Directory -Filter "qcnspmcdm*").FullName
> ```

---

## 2. Required SDKs & Toolchains

Install the following components on the Windows 11 ARM64 host:

1. **Qualcomm Hexagon SDK `6.7.0.0`** (with **Hexagon Tools `21.0.04`**):
   - Example `HEXAGON_SDK_ROOT`: `C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0`
   - Example `HEXAGON_TOOLS_ROOT`: `C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools`
   - Contains `ipc\fastrpc\qaic\bin\qaic.exe`, `incs\`, `rtos\qurt\computev81\`, and `hexagon-clang.exe` / `hexagon-clang++.exe`.
2. **Visual Studio 2022 Build Tools (ARM64 C++ workload)**:
   - Example: `C:\BuildTools\VS2022\VC\Auxiliary\Build\vcvarsall.bat` (`arm64` — provides `cl.exe`, `lib.exe`, `armasm64.exe`).
3. **Windows 10/11 SDK + WDK (`10.0.26100.0`)**:
   - `Inf2Cat.exe`: `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x86\Inf2Cat.exe`
   - `signtool.exe`: `C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\arm64\signtool.exe`
4. **Python 3.11 (Native Windows ARM64 + Optional x64 for IR Compile)** — *verified on Python `3.11.18 [MSC v.1944 64 bit (ARM64)]`*:
   - **CRITICAL (Runtime)**: Running on Hexagon v81 **must use native ARM64 Python** (not x64), because `flagmega_hexagon_host.dll` and `libcdsprpc.dll` are ARM64 binaries. Running under x64 Python fails with `OSError: [WinError 193]`.
   - **Compiling FlagMega IR on Windows ARM64**: FlagMega's EGraph pass imports `ortools` (`ortools==9.10.4067`), which currently only publishes Windows **x64** wheels. On Windows 11 ARM64 (via Prism emulation), maintain a lightweight **x64 Python 3.11 venv** (`C:\Users\<you>\.test-venv-3.11-x64`) with `ortools==9.10.4067` + `torch` + `gguf` + `flagmega` strictly for the `compile` step, and run `bench` / `verify` with the **ARM64 Python 3.11 venv** (`C:\Users\<you>\.test-venv-3.11`).
5. *(Optional — only for cross-engine `llama.cpp` verification / hybrid bridge)*:
   - **LLVM** (`C:\Program Files\LLVM\bin\clang-cl.exe`), **CMake**, **Ninja**.

---

## 3. Windows cDSP Test-Signing Setup (One-Time, Administrator)

Windows on Snapdragon MCDM requires every DSP `.so` loaded via FastRPC (`libhexagon_buffer_runner_skel.so` and compiled model `.so`) to be catalog-signed (`.cat`) by a trusted certificate when test signing is enabled.

1. Enable Windows test signing (Admin PowerShell, then **reboot**):
   ```powershell
   bcdedit /set testsigning on
   ```
2. Create and trust a local self-signed code-signing certificate (Admin PowerShell):
   ```powershell
   $cert = New-SelfSignedCertificate `
     -Type CodeSigningCert `
     -Subject "CN=FlagMega Hexagon Test" `
     -CertStoreLocation "Cert:\CurrentUser\My" `
     -NotAfter (Get-Date).AddYears(5)

   $cerPath = "$env:TEMP\flagmega_test.cer"
   Export-Certificate -Cert $cert -FilePath $cerPath | Out-Null

   # Trust the test certificate for local catalog validation
   Import-Certificate -FilePath $cerPath -CertStoreLocation "Cert:\LocalMachine\Root" | Out-Null
   Import-Certificate -FilePath $cerPath -CertStoreLocation "Cert:\LocalMachine\TrustedPublisher" | Out-Null

   Write-Host "Use this CERT_SHA1 in tools/run_tiny_qwen35_v81.py:" $cert.Thumbprint
   ```
3. Update `CERT_SHA1` and `SDK_MCDM` in `tools/run_tiny_qwen35_v81.py` to match your machine's thumbprint and MCDM DriverStore path.

---

## 4. Clone Repositories & Set Up Python Environment

```powershell
# 1. Clone core compiler/runtime (hexagon-v81 branch) and dev/verification repo
git clone -b hexagon-v81 git@github.com:kevinzs2048/FlagMega.git C:\Users\<you>\FlagMega
git clone git@github.com:kevinzs2048/flagos-dev.git C:\Users\<you>\flagos-dev

# 2. Create native Windows ARM64 Python 3.11 venv
py -3.11-arm64 -m venv C:\Users\<you>\.test-venv-3.11
C:\Users\<you>\.test-venv-3.11\Scripts\Activate.ps1

# Verify architecture prints ARM64
python -c "import platform; print(platform.python_version(), platform.machine())"

# 3. Install PyTorch CPU (Windows ARM64) + FlagMega runtime dependencies
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r C:\Users\<you>\flagos-dev\hexagon\flagmega\requirements.txt

# 4. Register standalone FlagMega & gguf into the venv
#    (Either editable install or .pth files in Lib\site-packages)
pip install --no-deps -e C:\Users\<you>\FlagMega
pip install gguf

# Sanity check
python -c "import flagmega, gguf, torch, numpy; print(flagmega.__file__)"
```

---

## 5. Build Windows FastRPC Host DLL & DSP Skeleton

All Windows ARM64 FastRPC adapter sources live in `win_host/`:
- `hexagon_buffer_runner.idl` — FastRPC IDL (`load`, `invoke`, `invoke_buffers`, `unload`, `sync_buffer`)
- `hexagon_buffer_runner_dsp_win.c` — DSP-side wrapper (includes `FlagMega\src\flagmega\runtime\device\hexagon_host\transport\hexagon_buffer_runner_dsp.c` + adds `sync_buffer`)
- `flagmega_hexagon_host_win.c` — Windows ARM64 AP-side `fmh_*` runtime (`rpcmem`, `DELAYED_MMAP`, `fmh_sync_range`)
- `arm64_cache_flush.asm` — ARM64 `dc civac` + `dsb sy` cache maintenance routine (`fmh_arm64_dc_civac`)
- `libcdsprpc.def` — Import `.def` for Windows MCDM `libcdsprpc.dll`

Run the one-click build script:

```powershell
$WorkDir = "C:\Users\<you>\fm-v81"

powershell -ExecutionPolicy Bypass -File .\win_host\build_win_host.ps1 `
  -OutDir $WorkDir `
  -FlagMegaRoot "C:\Users\<you>\FlagMega" `
  -HexagonSdkRoot "C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0" `
  -HexagonToolsRoot "C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools" `
  -VsVarsAll "C:\BuildTools\VS2022\VC\Auxiliary\Build\vcvarsall.bat" `
  -Arch v81
```

Expected outputs in `$WorkDir`:
- `libhexagon_buffer_runner_skel.so` (Hexagon v81 DSP skeleton)
- `flagmega_hexagon_host.dll` (Windows ARM64 host shim)

---

## 6. (Optional) Build `llama.cpp` + `llama_prefill_bridge.dll`

Only needed if you want to run cross-engine verification (`verify/verify_cross_engine_v81.py`) or the `llama.cpp` Prefill + `FlagMega` Decode hybrid scripts (`tools/llamacpp_flagmega_hybrid.py`, `bench/bench_hybrid_models.py`).

1. Build `llama.cpp` with Hexagon backend enabled (from a `vcvarsall.bat arm64` shell):
   ```bat
   set PATH=C:\Program Files\LLVM\bin;C:\BuildTools\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\BuildTools\VS2022\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%
   set HEXAGON_SDK_ROOT=C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0
   set HEXAGON_TOOLS_ROOT=C:\Users\<you>\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04
   set WINDOWS_SDK_BIN=C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0

   cmake -S C:\Users\<you>\llama.cpp -B C:\Users\<you>\llama.cpp\build-v81 -G Ninja ^
     -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl ^
     -DPREBUILT_LIB_DIR=windows_aarch64 -DGGML_HEXAGON=ON -DGGML_OPENCL=OFF ^
     -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_OPENSSL=OFF ^
     -DHEXAGON_SDK_ROOT=%HEXAGON_SDK_ROOT% -DHEXAGON_TOOLS_ROOT=%HEXAGON_TOOLS_ROOT% ^
     -DPython3_EXECUTABLE=C:\Users\<you>\.test-venv-3.11\Scripts\python.exe

   cmake --build C:\Users\<you>\llama.cpp\build-v81 --target llama-bench test-backend-ops -j 16
   ```
2. Compile `tools/llama_prefill_bridge.c` into `$WorkDir\llama_prefill_bridge.dll` (inside `vcvarsall.bat arm64`):
   ```bat
   cl /nologo /O2 /LD ^
     /I"C:\Users\<you>\llama.cpp\include" ^
     /I"C:\Users\<you>\llama.cpp\ggml\include" ^
     "C:\Users\<you>\flagos-dev\hexagon\flagmega\tools\llama_prefill_bridge.c" ^
     "C:\Users\<you>\llama.cpp\build-v81\src\llama.lib" ^
     "C:\Users\<you>\llama.cpp\build-v81\ggml\src\ggml.lib" ^
     "C:\Users\<you>\llama.cpp\build-v81\ggml\src\ggml-base.lib" ^
     /Fe:"C:\Users\<you>\fm-v81\llama_prefill_bridge.dll" ^
     /Fo:"C:\Users\<you>\fm-v81\\"
   ```

---

## 7. Key Environment Variables

| Variable | Recommended Value | Purpose |
|---|---|---|
| `HEXAGON_SDK_ROOT` | `<path>\Hexagon_SDK\6.7.0.0\6.7.0.0` | Hexagon SDK headers, QuRT headers, `qaic` |
| `HEXAGON_TOOLS_ROOT` | `<HEXAGON_SDK_ROOT>\tools\HEXAGON_Tools\21.0.04\Tools` | `hexagon-clang++` compiler & PIC runtime libs |
| `FLAGMEGA_HEXAGON_ARCH` | `v81` (or `v73`) | Target Hexagon ISA (`v81` enables native HMX & 8 MB VTCM) |
| `FLAGMEGA_HEXAGON_Q4K_VRMPY` | `0` (**keep 0**) | Strict zero-precision-loss `qf32` Q4_K path (no lossy integer VRMPY) |
| `FLAGMEGA_HEXAGON_HOST_LIBRARY` | `<WorkDir>\flagmega_hexagon_host.dll` | Path to Windows ARM64 FastRPC host shim |
| `FLAGMEGA_HEXAGON_DELAYED_MMAP` | `0` (`1.7B`/`4B`), `1` (`15B`/`35B` multi-part) | On-demand `fastrpc_mmap` for multi-GB models exceeding 32-bit cDSP VA |
| `ADSP_LIBRARY_PATH` | `<stage_dir>;<SDK_MCDM>\CDSP` | Tells cDSP where to load signed `.so` + `.cat` and Hexagon runtime libs |
| `PATH` | Prepend `<SDK_MCDM>` | Ensures Windows finds `libcdsprpc.dll` |

> **Workspace Path Note**: Most scripts in `verify/`, `bench/`, and `tools/` currently default their working directory to `C:\Users\hj\fm-v81` (with GGUF models under `C:\Users\hj\fm-v81\models\`). On another user account, update `OUT` / `SDK` / `SDK_MCDM` / `CERT_SHA1` at the top of `tools/run_tiny_qwen35_v81.py` and the target benchmark script (or mirror the `fm-v81` layout).

---

## 8. Verified GGUF Model Files (`<WorkDir>\models\`)

| File | Size | Architecture |
|---|---|---|
| `Qwen3-1.7B-Q4_K_M.gguf` | `1.11 GB` | 28L Dense GQA (`16Q/8KV`, `head_dim=128`) |
| `Qwen3.5-4B-Q4_K_M.gguf` | `2.74 GB` | 32L Hybrid (24 GDN + 8 FullAttn) |
| `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | `9.12 GB` | 28L FullAttn MoE (`1` Dense + `27` MoE `160E` Top-16 + 1 Un-gated Shared, `32Q/2KV`, separate sigmoid attn gate, no QK-norm) |
| `Qwen3.6-35B-A3B-UD-Q4_K_S.gguf` | `20.89 GB` | 40L Hybrid MoE (30 GDN + 10 FullAttn, 256E Top-8 + Shared) |
| `MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` | `21.16 GB` | 40L Hybrid MoE (30 GDN + 10 FullAttn, 256E Top-8 + Shared) |

---

## 9. Step-by-Step Verification Checklist

Run these gates in order on a freshly set up machine:

1. **FlagMega Unit Tests (CPU, no hardware needed)**:
   ```powershell
   pytest C:\Users\<you>\FlagMega\tests\codegen\cpp\test_hexagon_program_library.py `
          C:\Users\<you>\FlagMega\tests\runtime\test_hexagon_runtime.py `
          C:\Users\<you>\FlagMega\tests\serving\test_hexagon_prefill_padding.py
   # Expected: 26 passed
   ```
2. **All-Operator Golden Suite (18/18 vs PyTorch FP32 on real Hexagon v81)**:
   ```powershell
   python verify\verify_all_ops_v81.py build
   python verify\verify_all_ops_v81.py run
   # Expected: 18/18 PASS, cos = 1.000000
   ```
3. **Dense E2E Sanity (`Qwen3-1.7B`, 28L)**:
   ```powershell
   python bench\bench_native_e2e_v81.py 1.7b
   # Expected: pp256 ~2,670 tok/s, tg32 ~77.5 tok/s, pf256 vs dec256 cos >= 0.9999
   ```
4. **Full 40L 35B MoE E2E (`MiniCPM-V-4.7-35B-A3B`, 21.16 GB)**:
   ```powershell
   python bench\bench_minicpmv47_35b_v81.py compile
   python bench\bench_minicpmv47_35b_v81.py bench
   python bench\bench_minicpmv47_35b_v81.py verify
   # Expected: Decode tg32 ~38.0 tok/s DSP / ~37.4 tok/s Host; Prefill pp1024 ~633 tok/s; cos ~0.9998
   ```
5. **Cross-Engine Verification vs Independent `llama.cpp` Pure CPU**:
   ```powershell
   python verify\verify_cross_engine_v81.py 1.7b
   # Expected: mean_cos >= 0.997, ΔPPL < 0.6%, pf256 Top-1 MATCH
   ```

---

## 10. Troubleshooting

- **`OSError: [WinError 193] %1 is not a valid Win32 application`**: You are running x64 Python instead of native ARM64 Python. Check `python -c "import platform; print(platform.machine())"` -> must print `ARM64`.
- **cDSP `load` fails with signature / `AEE_EUNSUPPORTED` error**: Verify `bcdedit` shows `testsigning Yes`, the test certificate is installed in both `LocalMachine\Root` and `LocalMachine\TrustedPublisher`, and `stage_*` contains the freshly signed `.cat` matching both `.so` files.
- **`rpcmem_alloc` fails on 35B models**: Windows 32 GB MCDM enforces a hard `~19.914 GiB` locked dmabuf limit. Close any other NPU/GPU/llama.cpp process holding `rpcmem`, and ensure `FLAGMEGA_HEXAGON_DELAYED_MMAP=1`.
- **Dual-arch (`v73` / `v81`) header check**: All 18 Hexagon headers under `FlagMega\src\flagmega\codegen\cpp\ftt\include\ftt\arch\hexagon\` must compile cleanly under both `-mv73` and `-mv81` with `-mhvx -mhvx-length=128B -mhvx-ieee-fp -O3 -std=c++17`.
