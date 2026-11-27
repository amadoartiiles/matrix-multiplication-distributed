# Prepares one Windows machine for the two-node MS-MPI experiment and starts the MS-MPI
# process manager (smpd) in the foreground. Run it on EVERY machine from an administrator
# PowerShell, after copying the bundle (scripts/make_node_bundle.py) to C:\mm4:
#
#     powershell -ExecutionPolicy Bypass -File C:\mm4\setup_node.ps1
#
# Leave the window open while the experiment runs; close it (Ctrl+C) afterwards.
# -NoFirewall skips the firewall rules (already added, or no administrator rights).
param([switch]$NoFirewall)
$ErrorActionPreference = 'Stop'
$bin = 'C:\Program Files\Microsoft MPI\Bin'
if (-not (Test-Path "$bin\smpd.exe")) {
    throw 'MS-MPI runtime not found: run "winget install Microsoft.msmpi" first'
}
if (-not (Test-Path 'C:\mm4\distributed.exe')) { throw 'C:\mm4\distributed.exe not found' }

if (-not $NoFirewall) {
    foreach ($p in @("$bin\smpd.exe", "$bin\mpiexec.exe", 'C:\mm4\distributed.exe')) {
        $name = "MM4 MS-MPI " + [IO.Path]::GetFileName($p)
        if (-not (Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue)) {
            New-NetFirewallRule -DisplayName $name -Direction Inbound -Action Allow `
                -Program $p -Profile Any | Out-Null
        }
        Write-Host "firewall rule: $name"
    }
}

# Description of this machine, to be copied into the report.
$cpu = Get-CimInstance Win32_Processor
$cs = Get-CimInstance Win32_ComputerSystem
Write-Host "host            : $env:COMPUTERNAME"
Write-Host "cpu             : $($cpu.Name)"
Write-Host "cores / logical : $($cpu.NumberOfCores) / $($cpu.NumberOfLogicalProcessors)"
Write-Host "ram bytes       : $($cs.TotalPhysicalMemory)"
Write-Host "model           : $($cs.Manufacturer) $($cs.Model)"
Write-Host "os              : $((Get-CimInstance Win32_OperatingSystem).Caption) $((Get-CimInstance Win32_OperatingSystem).Version)"
Get-NetAdapter | Where-Object Status -eq 'Up' | ForEach-Object {
    $ip = (Get-NetIPAddress -InterfaceIndex $_.ifIndex -AddressFamily IPv4 -ErrorAction SilentlyContinue).IPAddress
    Write-Host "adapter         : $($_.Name) ($($_.InterfaceDescription)), $($_.LinkSpeed), IPv4 $ip"
}
Write-Host "power plugged   : $((Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue).BatteryStatus -ne 1)"
Write-Host ""
Write-Host "starting smpd (MS-MPI process manager) in the foreground; keep this window open"
# Keep the machine awake while this window is open (per-thread request, nothing is stored;
# it ends when the window is closed).
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000003") | Out-Null   # CONTINUOUS | SYSTEM | DISPLAY
& "$bin\smpd.exe" -d 0
