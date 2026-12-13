param(
    [string]$BuildDir = "build-sycl-win",
    [string]$Devices = "bmg-g21,bmg-g31,lnl-m,arl-h",
    [switch]$NoAot
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command icx -ErrorAction SilentlyContinue)) {
    Write-Error "Intel oneAPI icx not found in PATH. Run: & 'C:\Program Files (x86)\Intel\oneAPI\setvars.bat' (or launch from Intel oneAPI command prompt) first."
}

$aotFlag = if ($NoAot) { "OFF" } else { "ON" }

cmake -S . -B $BuildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_CXX_COMPILER=icx `
    -DMAYA_ENABLE_SYCL=ON `
    -DMAYA_SYCL_BMG_AOT=$aotFlag `
    -DMAYA_SYCL_BMG_DEVICES="$Devices"

cmake --build $BuildDir --target maya-qwen4-sycl

Write-Host "Built: $BuildDir\maya-qwen4-sycl.exe"
