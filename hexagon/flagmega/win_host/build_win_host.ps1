<#
.SYNOPSIS
Build both Windows ARM64 FlagMega FastRPC binaries from source:
  1. libhexagon_buffer_runner_skel.so  (Hexagon DSP skeleton, v73/v81)
  2. flagmega_hexagon_host.dll         (Windows ARM64 AP host shim)

.EXAMPLE
.\build_win_host.ps1 `
  -OutDir "C:\Users\hj\fm-v81" `
  -FlagMegaRoot "C:\Users\hj\FlagMega" `
  -HexagonSdkRoot "C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0" `
  -HexagonToolsRoot "C:\Users\hj\Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools"
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$OutDir,

    [string]$FlagMegaRoot = $(if ($env:FLAGMEGA_ROOT) { $env:FLAGMEGA_ROOT } else { Join-Path $HOME "FlagMega" }),
    [string]$HexagonSdkRoot = $(if ($env:HEXAGON_SDK_ROOT) { $env:HEXAGON_SDK_ROOT } else { Join-Path $HOME "Hexagon_SDK\6.7.0.0\6.7.0.0" }),
    [string]$HexagonToolsRoot = $(if ($env:HEXAGON_TOOLS_ROOT) { $env:HEXAGON_TOOLS_ROOT } else { Join-Path $HOME "Hexagon_SDK\6.7.0.0\6.7.0.0\tools\HEXAGON_Tools\21.0.04\Tools" }),
    [string]$VsVarsAll = "C:\BuildTools\VS2022\VC\Auxiliary\Build\vcvarsall.bat",
    [string]$Arch = $(if ($env:FLAGMEGA_HEXAGON_ARCH) { $env:FLAGMEGA_HEXAGON_ARCH } else { "v81" })
)

$ErrorActionPreference = "Stop"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$TransportDir = Join-Path $FlagMegaRoot "src\flagmega\runtime\device\hexagon_host\transport"
$Qaic = Join-Path $HexagonSdkRoot "ipc\fastrpc\qaic\bin\qaic.exe"
$HexClang = Join-Path $HexagonToolsRoot "bin\hexagon-clang.exe"
$HexClangPP = Join-Path $HexagonToolsRoot "bin\hexagon-clang++.exe"

foreach ($req in @($TransportDir, $Qaic, $HexClang, $HexClangPP, $VsVarsAll)) {
    if (-not (Test-Path $req)) {
        throw "Required path not found: $req"
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDir = (Resolve-Path $OutDir).Path

$Inc1 = Join-Path $HexagonSdkRoot "incs"
$Inc2 = Join-Path $HexagonSdkRoot "incs\stddef"
$QurtBase = Join-Path $HexagonSdkRoot "rtos\qurt\compute$Arch\include"
if (-not (Test-Path $QurtBase)) {
    $QurtBase = Join-Path $HexagonSdkRoot "rtos\qurt\computev73\include"
}
$PicDir = Join-Path $HexagonToolsRoot "target\hexagon\lib\$Arch\G0\pic"
if (-not (Test-Path $PicDir)) {
    $PicDir = Join-Path $HexagonToolsRoot "target\hexagon\lib\v73\G0\pic"
}

Write-Host "[1/3] Running qaic on hexagon_buffer_runner.idl..." -ForegroundColor Cyan
& $Qaic -m dll -I $Inc1 -I $Inc2 -o $OutDir (Join-Path $Here "hexagon_buffer_runner.idl")
if ($LASTEXITCODE -ne 0) { throw "qaic failed with exit code $LASTEXITCODE" }

Write-Host "[2/3] Building libhexagon_buffer_runner_skel.so (-m$Arch)..." -ForegroundColor Cyan
$DspObj = Join-Path $OutDir "hexagon_buffer_runner_dsp.o"
$SkelObj = Join-Path $OutDir "hexagon_buffer_runner_skel.o"
$SkelC = Join-Path $OutDir "hexagon_buffer_runner_skel.c"
$SkelSo = Join-Path $OutDir "libhexagon_buffer_runner_skel.so"

$CommonDspFlags = @(
    "-O2", "-fPIC", "-m$Arch", "-fno-strict-aliasing", "-DHEXAGON_BUFFER_RUNNER",
    "-I", $OutDir, "-I", $Here, "-I", $TransportDir,
    "-I", $Inc1, "-I", $Inc2,
    "-I", (Join-Path $QurtBase "posix"), "-I", (Join-Path $QurtBase "qurt")
)

& $HexClang @CommonDspFlags -c (Join-Path $Here "hexagon_buffer_runner_dsp_win.c") -o $DspObj
if ($LASTEXITCODE -ne 0) { throw "hexagon-clang (dsp_win.c) failed" }

& $HexClang @CommonDspFlags -c $SkelC -o $SkelObj
if ($LASTEXITCODE -ne 0) { throw "hexagon-clang (skel.c) failed" }

& $HexClangPP -O3 "-m$Arch" -mhvx -nostdlib++ -shared -fPIC -G0 `
    $DspObj $SkelObj `
    (Join-Path $PicDir "libc++.a") `
    (Join-Path $PicDir "libc++abi.a") `
    "-Wl,--no-as-needed" (Join-Path $PicDir "libc.so") `
    "-Wl,-soname,libhexagon_buffer_runner_skel.so" `
    -o $SkelSo
if ($LASTEXITCODE -ne 0) { throw "hexagon-clang++ link failed" }

Write-Host "[3/3] Building flagmega_hexagon_host.dll (Windows ARM64)..." -ForegroundColor Cyan
$CmdScript = Join-Path $OutDir "_build_host_tmp.bat"
$AsmSrc = Join-Path $Here "arm64_cache_flush.asm"
$AsmObj = Join-Path $OutDir "arm64_cache_flush.obj"
$DefSrc = Join-Path $Here "libcdsprpc.def"
$RpcLib = Join-Path $OutDir "libcdsprpc.lib"
$HostC = Join-Path $Here "flagmega_hexagon_host_win.c"
$StubC = Join-Path $OutDir "hexagon_buffer_runner_stub.c"
$HostDll = Join-Path $OutDir "flagmega_hexagon_host.dll"

$BatContent = @"
@echo off
call "$VsVarsAll" arm64
if errorlevel 1 exit /b 1
armasm64 -nologo "$AsmSrc" -o "$AsmObj"
if errorlevel 1 exit /b 1
lib /nologo /def:"$DefSrc" /machine:ARM64 /out:"$RpcLib"
if errorlevel 1 exit /b 1
cl /nologo /O2 /LD /D_WIN32_WINNT=0x0A00 /I"$OutDir" /I"$Inc1" /I"$Inc2" "$HostC" "$StubC" "$AsmObj" "$RpcLib" /Fe:"$HostDll" /Fo:"$OutDir\\"
if errorlevel 1 exit /b 1
"@
Set-Content -Path $CmdScript -Value $BatContent -Encoding ASCII
try {
    & cmd.exe /c $CmdScript
    if ($LASTEXITCODE -ne 0) { throw "MSVC ARM64 host DLL build failed with exit code $LASTEXITCODE" }
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $CmdScript
}

Write-Host "SUCCESS:" -ForegroundColor Green
Write-Host "  DSP skel : $SkelSo"
Write-Host "  Host DLL : $HostDll"
