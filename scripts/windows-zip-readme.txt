Ollama cluster for Windows (amd64) -- unsigned zip build
=========================================================

This is the command-line server only: no installer, no tray app, no
automatic updates. The files are not code-signed, so Windows SmartScreen may
warn about them.

Install
-------
1. Right-click the zip, choose Properties, tick "Unblock" if it is shown, then
   extract it, for example to C:\ollama-cluster.
   This base zip runs on the CPU, and on AMD and Intel GPUs through Vulkan.
   For an NVIDIA or AMD ROCm GPU, also download the matching extra zip (see
   "GPUs" below) and extract it into the same folder, over the first one.
2. Open PowerShell in that folder and start the server:

       .\ollama.exe serve

3. In a second PowerShell window:

       .\ollama.exe run <model>

Cluster mode (off by default)
-----------------------------
Turn it on for this machine, then restart the server:

    .\ollama.exe cluster on

or start the server with the setting in its environment:

    $env:OLLAMA_CLUSTER = "1"; .\ollama.exe serve

Windows Firewall
----------------
Windows blocks incoming connections by default. Other computers can find this
one without any change, but they cannot reach its RPC worker, so it can't share
its GPU or memory until you allow it. Run this once in PowerShell as
Administrator (adjust the folder):

    New-NetFirewallRule -DisplayName "Ollama cluster" -Direction Inbound -Action Allow -Profile Private -Program "C:\ollama-cluster\ollama.exe"
    New-NetFirewallRule -DisplayName "Ollama cluster RPC worker" -Direction Inbound -Action Allow -Profile Private -Program "C:\ollama-cluster\lib\ollama\ggml-rpc-server.exe"

The rules apply to the Private network profile only. The cluster protocol is
unauthenticated: use it only on a network you trust.

GPUs
----
- NVIDIA: extract ollama-windows-amd64-cuda13.zip for a recent driver, or
  ollama-windows-amd64-cuda12.zip for an older one. If unsure, try cuda13 and
  check the server log for the GPU; extracting both is fine, the server picks
  one your driver supports. Keep your NVIDIA driver up to date.
- AMD: ollama-windows-amd64-rocm.zip covers the Radeon cards ROCm supports on
  Windows. The Vulkan backend in the base zip covers other AMD and Intel GPUs
  and needs only a current graphics driver.
- No supported GPU: the CPU backends are used.

Not included: Windows on ARM, the desktop app and the installer.
