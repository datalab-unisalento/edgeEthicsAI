# Edge Devices

Collected via SSH as `msaad` (password provided by user; not stored here) on 2026-11-24T10:00:18.

Notes:
- Device specs collected on 2026-11-24T10:00:18; Droid checked on 2026-11-25.
- 2026-12-07: Raspberry Pi 5 added (10.0.13.174); Droid specs refreshed (kernel 7.0.0-44). Droid rebooted during the 2026-12-07 runs.

| Device | Model/Type | OS | Kernel | Arch | CPU | Cores | RAM | Disk (/) | GPU / AI Accelerator |
|--------|------------|----|--------|------|-----|-------|-----|----------|----------------------|
| ASUS NUC | ASUS NUC 14 RVS | Ubuntu 26.04.1 LTS | Linux 7.0.0-44-generic x86_64 GNU/Linux | x86_64 | Intel(R) Core(TM) Ultra 7 155H | 22 | 30Gi | 468G total, 437G used, 6.8G avail | Intel Meteor Lake-P Graphics; Intel GNA; Intel NPU (Meteor Lake NPU) |
| Raspberry Pi 4B | Raspberry Pi 4 Model B Rev 1.5 | Debian GNU/Linux 13 (trixie) | Linux 6.18.50+rpt-rpi-v8 aarch64 GNU/Linux | aarch64 | Cortex-A72 | 4 | 7.6Gi | 115G total, 7.0G used, 103G avail | VideoCore VI (integrated; no discrete GPU/AI accelerator detected) |
| Raspberry Pi 3B | Raspberry Pi 3 Model B Plus Rev 1.3 | Debian GNU/Linux 13 (trixie) | Linux 6.18.50+rpt-rpi-v8 aarch64 GNU/Linux | aarch64 | Cortex-A53 | 4 | 905Mi | 29G total, 5.5G used, 22G avail | VideoCore IV (integrated; no discrete GPU/AI accelerator detected) |
| Raspberry Pi 5B | Raspberry Pi 5 Model B Rev 1.1 | Debian GNU/Linux 13 (trixie) | Linux 6.18.65+rpt-rpi-2712 aarch64 GNU/Linux | aarch64 | Cortex-A76 | 4 | 7.8Gi | 57G total, 7.4G used, 48G avail | VideoCore VII (integrated; no AI accelerator; Coral not attached on this device) |
| Jetson | NVIDIA Jetson AGX Orin Developer Kit | Ubuntu 20.04.6 LTS | Linux 5.10.120-tegra aarch64 GNU/Linux | aarch64 | ARMv8 Processor rev 1 (v8l) | 4 | 61Gi | 57G total, 45G used, 9,5G avail | Integrated NVIDIA Orin GPU/AI (Tegra family, soc_id 35; nvidia-smi not in PATH) |
| Beagle | BeagleBoard.org BeagleBone AI-64 (J721E/TDA4VM) | Debian GNU/Linux 11 (bullseye) | Linux 5.10.168-ti-arm64-r119 aarch64 GNU/Linux | aarch64 | Cortex-A72 | 2 | 2.1Gi | 15G total, 13G used, 845M avail | On-board AI accelerators (BeagleBone AI-64/TDA4VM; not enumerated by lspci/nvidia-smi) |
| Droid | Intel N97 mini PC | Ubuntu 26.04.1 LTS | Linux 7.0.0-44-generic x86_64 GNU/Linux | x86_64 | Intel(R) N97 | 4 | 7Gi | 98G total, 14G used, 80G avail | Intel integrated graphics; no NPU |
