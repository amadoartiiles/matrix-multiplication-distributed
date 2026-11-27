# Two-node experiment, run on this laptop from a window opened with
#     runas /netonly /user:mm4mpi powershell
# so that mpiexec authenticates to both smpd processes as the temporary local user mm4mpi
# (same name and password on both machines; MS-MPI in a workgroup needs this).
# 1. two-rank self test across the machines; 2. the "multinode" experiment.
# Everything is also written to ~/mm4_work/multinode_log.txt.
param(
    [Parameter(Mandatory)][string]$LocalIp,
    [Parameter(Mandatory)][string]$RemoteIp,
    [switch]$TestOnly
)
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$log = Join-Path $HOME 'mm4_work\multinode_log.txt'
$env:MPIEXEC_DISABLE_KERB = '1'   # workgroup: no Kerberos, NTLM only
$mpiexec = 'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe'

"== self test across $LocalIp and $RemoteIp ($(Get-Date -Format s))" | Tee-Object $log
& $mpiexec -hosts 2 $LocalIp 1 $RemoteIp 1 -env MPICH_NETMASK 192.168.0.0/24 `
    C:\mm4\distributed.exe selftest 2>&1 | Tee-Object $log -Append
if ($LASTEXITCODE -ne 0) { "self test failed (exit $LASTEXITCODE)" | Tee-Object $log -Append; exit 1 }
if ($TestOnly) { exit 0 }

"== multinode experiment ($(Get-Date -Format s))" | Tee-Object $log -Append
& .venv\Scripts\python.exe scripts\run_benchmarks.py --data C:/mm4/data `
    --outputs "$HOME/mm4_work/outputs" --experiments multinode `
    --hosts $LocalIp $RemoteIp --no-selftest 2>&1 | Tee-Object $log -Append
"== finished ($(Get-Date -Format s))" | Tee-Object $log -Append
