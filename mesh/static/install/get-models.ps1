# No Data Centers, Just Friends: download the crew's models from Hugging Face (Windows, no Python).
# Run by get-models.bat. Safe to run again: finished files are skipped, half-done files resume.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$models = @(
  @{ repo = 'stelterlab/Qwen3-30B-A3B-Instruct-2507-AWQ'; rev = 'd1a5d0d183a72483152c37ebdb88d4a015a3c8ea'; dir = 'Qwen3-30B-A3B-2507-AWQ' },
  @{ repo = 'Qwen/Qwen3-1.7B'; rev = 'main'; dir = 'Qwen3-1.7B' },
  @{ repo = 'Qwen/Qwen3-0.6B'; rev = 'main'; dir = 'Qwen3-0.6B' }
)
$root = if (Test-Path 'A:\') { 'A:\models' } else { Join-Path $env:USERPROFILE 'ndcjf-models' }
Write-Host "Saving models to $root"
New-Item -ItemType Directory -Force -Path $root | Out-Null
foreach ($m in $models) {
  Write-Host ""
  Write-Host "== $($m.dir) ($($m.repo)) =="
  $files = Invoke-RestMethod -Uri "https://huggingface.co/api/models/$($m.repo)/tree/$($m.rev)?recursive=1"
  foreach ($f in $files) {
    if ($f.type -ne 'file') { continue }
    $out = Join-Path (Join-Path $root $m.dir) ($f.path -replace '/', '\')
    New-Item -ItemType Directory -Force -Path (Split-Path $out) | Out-Null
    $size = if ($f.lfs) { [int64]$f.lfs.size } else { [int64]$f.size }
    if ((Test-Path $out) -and ((Get-Item $out).Length -eq $size)) { Write-Host "  have  $($f.path)"; continue }
    Write-Host ("  get   {0} ({1:N0} MB)" -f $f.path, ($size / 1MB))
    $url = "https://huggingface.co/$($m.repo)/resolve/$($m.rev)/$($f.path)"
    & curl.exe -L --fail --retry 5 --retry-delay 3 -C - -s -S -o "$out" "$url"
    if ($LASTEXITCODE -ne 0) { throw "download failed: $($f.path)" }
  }
}
Write-Host ""
Write-Host "Done. Models are in $root"
