# Downloads the MiniT2I ONNX model (MIT licence) and checks it against the published hashes.
param([string]$Out = (Join-Path $PSScriptRoot "..\model"))
$ErrorActionPreference = "Stop"
$base = "https://huggingface.co/cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8/resolve/main"
$files = [ordered]@{
    "minit2i.onnx"      = "0e8dc9f96ce8fdb8aa484d5f99576b18a2e6677c4b5a80ce8c20ce9eadfe251f"
    "minit2i.onnx.data" = "ad297f126bb08e3b6c5a2f9240f85c97216ac5d83cfc775bcf00cba5973ab38e"
    "vocab.json"        = "8148978e0f4b4b45e67404b98f7ae4a8b10209d55c38e51a53510439418d500b"
}
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($name in $files.Keys) {
    $path = Join-Path $Out $name
    $want = $files[$name]
    if ((Test-Path $path) -and (Get-FileHash $path).Hash -eq $want) {
        Write-Host "$name already present"; continue
    }
    Write-Host "Downloading $name"
    & curl.exe -fL --retry 3 -o "$path.part" "$base/$name"
    if ($LASTEXITCODE -ne 0) { throw "Download of $name failed" }
    if ((Get-FileHash "$path.part").Hash -ne $want) { throw "$name does not match its expected SHA-256" }
    Move-Item -Force "$path.part" $path
}
Write-Host "Model ready in $Out"
