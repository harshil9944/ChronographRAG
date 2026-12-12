$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
New-Item -ItemType Directory -Force "reports" | Out-Null
if (-not $env:RUN_TAG) { $env:RUN_TAG = "run2" }
$log = "reports\edpb_$($env:RUN_TAG).log"
"" | Out-File $log -Encoding utf8

# The .venv points at a Python that is no longer installed, so find Python 3.12
# and run it with the .venv's installed packages (same 3.12 version).
$py = $null
try { $py = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null) } catch {}
if (-not $py -or -not (Test-Path $py)) {
  $candidates = @(
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "C:\Program Files\Python312\python.exe",
    "$env:LOCALAPPDATA\Python\pythoncore-3.12-64\python.exe",
    "C:\Python312\python.exe"
  )
  foreach ($c in $candidates) { if (Test-Path $c) { $py = $c; break } }
}
if (-not $py) {
  foreach ($cmd in (Get-Command python.exe -All -ErrorAction SilentlyContinue)) {
    $v = & $cmd.Source -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($v -eq "3.12") { $py = $cmd.Source; break }
  }
}
"Python 3.12: $py" | Tee-Object -FilePath $log -Append
if (-not $py) { "Could not find Python 3.12." | Tee-Object -FilePath $log -Append; Read-Host "Press Enter to close"; exit 1 }

$env:PYTHONPATH = (Resolve-Path ".venv\Lib\site-packages").Path
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
& $py -u "bench\run_edpb_benchmark.py" 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
Write-Host ""
Write-Host "Finished. You can close this window and tell Claude it's done."
Read-Host "Press Enter to close"
