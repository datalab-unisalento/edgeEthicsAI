# Menu IP Hostnames

Collected via SSH as `msaad` (password provided by user; not stored here).

Notes:
- Duplicate menu entries for the same host are combined.
- GPU switch host removed from device list.
- Droid checked again on 2026-11-25 and is now reachable.
- 2026-12-07: Droid went offline twice (no route to host) and rebooted during a run. Raspberry Pi 4 is reachable again. Raspberry Pi 5 added. The BeagleBone AI-64 was handed to Alessio on 2026-12-04; its address is kept for reference only.

## Latest check (2026-11-24T10:00:18)

| Device | IP | SSH Port | Hostname | Model/Type | Latest Status | Notes |
|--------|----|----------|----------|------------|---------------|-------|
| VM1 | 10.0.13.13 | 222 | `LLM-develop1` | QEMU/KVM VM | Resolved | SSH hostname returned `LLM-develop1` |
| GPU VM (datalab/msaad) | 10.0.13.7 | 224 | `LLM-ubuntu-d2` | VM (GPU passthrough) | Resolved | SSH hostname returned `LLM-ubuntu-d2` |
| ASUS NUC | 10.0.13.113 | 22 | `msaad-NUC14RVS-B` | ASUS NUC 14 RVS | Resolved | Reverse DNS and SSH agree |
| Raspberry Pi 4 | 10.0.13.177 | 22 | `raspberrypi` | Raspberry Pi 4 Model B Rev 1.5 | Resolved (2026-12-07) | Was unreachable on 2026-11-24; SSH works again |
| Raspberry Pi 2 | 10.0.13.179 | 22 | `raspberrypi` | Raspberry Pi 4 Model B Rev 1.5 | Not reachable (2026-12-07) | Last resolved 2026-11-24 |
| Raspberry Pi 3B (PI3-01, pi3/msaad) | 10.0.13.154 | 22 | `datalab-pi3-01` | Raspberry Pi 3 Model B Plus Rev 1.3 | Resolved | SSH hostname/model resolved |
| Jetson | 10.0.13.248 | 22 | `jetson-02` | NVIDIA Jetson AGX Orin Developer Kit | Resolved | SSH hostname/model resolved |
| Beagle (now with Alessio) | 10.0.13.159 (was 10.0.13.102 before the reflash; USB-C gadget at 192.168.7.2) | 22 | `BeagleBone-AI64` | BeagleBoard.org BeagleBone AI-64 | Handed to Alessio 2026-12-04 | `msaad` sudo user created 2026-12-02 |
| Droid | 10.0.13.105 | 22 | `driod-msaad` | Intel N97 mini PC | Resolved (2026-12-07), rebooted during runs | SSH hostname/specs collected on 2026-11-25; kernel 7.0.0-44 on 2026-12-07 |
| Raspberry Pi 5 | 10.0.13.174 | 22 | `raspberrypi` | Raspberry Pi 5 Model B Rev 1.1 | Resolved (2026-12-07) | Fresh install; SSH enabled by the user; repo at 09e5bc8, `uv` copied from the Pi 4 |
