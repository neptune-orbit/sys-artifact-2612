# Thin PowerShell wrapper around `paper/reproduce.py` using the active Python interpreter.
param(
  [ValidateSet('quick','check','plots','benchmark','full')] [string] $Mode = 'quick',
  [ValidateSet('system')] [string] $EnvMode = 'system',
  [string] $OutputDir
)
$entry = Join-Path $PSScriptRoot 'paper/reproduce.py'
$selected = if ($Mode -eq 'quick') { 'check' } else { $Mode }
$arguments = @('-B', $entry, $selected)
if ($OutputDir) { $arguments += @('--output-dir', $OutputDir) }
& python @arguments
exit $LASTEXITCODE
