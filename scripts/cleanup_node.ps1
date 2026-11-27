# Removes everything the two-node experiment left on a machine. Run it from an administrator
# PowerShell after closing the smpd window (setup_node.ps1):
#
#     powershell -ExecutionPolicy Bypass -File C:\mm4\cleanup_node.ps1
#
# 1. firewall rules added by setup_node.ps1, plus any rule Windows created for the same
#    programs (e.g. after an "Allow access" pop-up);
# 2. the temporary local user mm4mpi and its profile, and the folder C:\mm4;
# 3. the MS-MPI runtime, unless -KeepMsmpi is given (keep it on the laptop: it is also
#    needed for the single-node experiments).
param([switch]$KeepMsmpi)
$ErrorActionPreference = 'Continue'
Set-Location $env:TEMP   # do not hold C:\mm4 open

Get-Process smpd, mpiexec, distributed -ErrorAction SilentlyContinue | Stop-Process -Force

# The MS-MPI installer adds its own rules (MSMPI-SMPD, MSMPI-MPIEXEC); they go with it.
$programs = if ($KeepMsmpi) { '(?i)^C:\\mm4\\' }
            else { '(?i)\\Microsoft MPI\\Bin\\(smpd|mpiexec)\.exe$|(?i)^C:\\mm4\\' }
$rules = @(Get-NetFirewallRule -DisplayName 'MM4 MS-MPI *' -ErrorAction SilentlyContinue)
$rules += Get-NetFirewallApplicationFilter | Where-Object Program -match $programs |
    Get-NetFirewallRule
$rules | Sort-Object Name -Unique | ForEach-Object {
    Write-Host "removing firewall rule: $($_.DisplayName) ($($_.Direction))"
    Remove-NetFirewallRule -Name $_.Name
}

# Temporary local account used for MS-MPI authentication (same name and password on both
# machines) and the profile Windows created for it.
$user = Get-LocalUser -Name 'mm4mpi' -ErrorAction SilentlyContinue
if ($user) {
    Get-CimInstance Win32_UserProfile | Where-Object SID -eq $user.SID.Value |
        Remove-CimInstance
    Remove-LocalUser -Name 'mm4mpi'
    Write-Host 'removed local user mm4mpi and its profile'
}

if (Test-Path 'C:\mm4') {
    Remove-Item 'C:\mm4' -Recurse -Force
    Write-Host 'removed C:\mm4'
}

if (-not $KeepMsmpi) {
    Write-Host 'uninstalling the MS-MPI runtime'
    winget uninstall --id Microsoft.msmpi --exact --silent --disable-interactivity
}

# Report what is left (should print nothing but the final line).
Get-NetFirewallApplicationFilter | Where-Object Program -match $programs |
    ForEach-Object { Write-Host "still present: firewall rule for $($_.Program)" }
if (Test-Path 'C:\mm4') { Write-Host 'still present: C:\mm4' }
if (-not $KeepMsmpi -and (Test-Path 'C:\Program Files\Microsoft MPI')) {
    Write-Host 'still present: C:\Program Files\Microsoft MPI'
}
Write-Host 'cleanup finished'
