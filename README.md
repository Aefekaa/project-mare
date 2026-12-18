# Maré

**A performance build based on [VODKA](https://github.com/skuza-oss/vodka) v0.7.3** (by skuza, itself a fork of larp).

Maré keeps the game's image as it is: no setting, density, draw distance or shadow is lowered. Every change is in the runtime, never in the game.

**This repository and its release ZIP contain no game files.** You need your own dump of the game.

- **Download:** the `Mare-074x-12.zip` asset of the latest [release](../../releases/latest).
- **Source:** this branch (`mare`), on top of the VODKA tag `v0.7.3`.
- **License:** GPL-3.0, as VODKA (see `LICENSE` and `licenses/`). Changed from VODKA v0.7.3 by Project Maré, December 2026.
- **VODKA's own documentation** (setup, options, launcher): [skuza-oss/vodka](https://github.com/skuza-oss/vodka).

## What is different from VODKA v0.7.3

- The 16 graphics replacements VODKA retired are back. They come with a fix for
  NVIDIA cards (zeroed outputs), the original meshlet packing for foliage and
  ground cover, and the quad-mask variant of replaced pixel programs.
- Upstream fixes ported early:
  - promoted CBV scratch fills kept across barriers that write nothing they read (hodenbaer);
  - a heap-table fast path, and promoted caches kept across read-only mesh and indirect draws (lixonik);
  - RAM fixes (fantastic-candy): reuse descriptor heap snapshots; don't copy old texture data on growth; reclaim idle staging buffers under RAM pressure; allocate host pipelines only for retained results;
  - recording-thread priority, opt-in (marquezinii).
- RAM: a working-set floor for the game (`LARP_KEEP_RAM_MB`), lower memory
  priority for background workers, and a log line when low-RAM mode changes.
- Translation threads go on with a frame's other lists while the heap pass runs.
- `LARP_BG_SHADERS=freeze`: once the world is warm (600 s), the driver's
  background shader work is committed and then stopped.
- Measuring tools, off unless asked for: a CPU sampler (`LARP_CPU_SAMPLER`) and
  memory/copy-queue meters (`LARP_MEM_LOG`).
- Built with PGO and `-C target-cpu=x86-64-v3`.

## Requirements

Only one PC has been tested. The "probably needed" lines are estimates.

| | Tested PC | Probably needed |
|---|---|---|
| CPU | Ryzen 7 5700X (8C/16T) | **AVX2 is required** (Ryzen 1000+ / Intel 4th gen+); 8 cores / 16 threads, because the game alone keeps ~7 cores busy |
| GPU | RTX 4060 8 GB, PCIe 3.0 x8, ReBAR on | 8 GB of VRAM; DLSS needs an RTX card. AMD and Intel cards are not tested |
| RAM | 16 GB DDR4-3600 | 16 GB **with a large page file**; 32 GB recommended |
| Page file | 40 GB fixed | 32 GB or more. The game commits ~19–20 GB |
| OS | Windows 11 | Windows 10/11 64-bit, DirectX 12 |
| Disk | — | ~210 GB for your game dump, plus a few GB of shader cache |

Memory measured in a 2 h 12 min city session (1080p, DLSS Balanced, 60 fps cap,
measured after loading):

| | median | p95 | max |
|---|---|---|---|
| VRAM (dedicated) | 6.7 GB | 6.9 GB | 7.0 GB |
| VRAM spilled into shared system memory | 1.1 GB | 1.2 GB | 1.3 GB |
| Game RAM, resident | 5.4 GB | 6.1 GB | 6.5 GB |
| Game RAM, committed (private) | 19.3 GB | 20.1 GB | 20.5 GB |

On 16 GB the PC runs close to full: free RAM was 2.4–5 GB in play and fell to
~0.4 GB at world entry. Stutters follow paging, so close other apps.

## Performance on the tested PC

Same session. These are not compared side by side with VODKA on the same route.

- Mean 34.3 fps, median 31.9 fps, worst 10% 25.5 fps; 37% of the time under 30.
- The city is CPU-bound: from ~46 fps with few draws to ~26 fps in the heaviest scenes.

## How to run

Edit the game path at the top of `Mare-Jogar.cmd`, then run it. It sets the
same options the tested session used:

- 60 fps cap
- 6 GB RAM floor
- lazy pipelines
- 12 pipeline workers
- background shader freeze after 600 s

## First start: give it a couple of minutes

- **Your antivirus may test the exe first.** `vodka.exe` is unsigned, so some
  antivirus programs (seen with Norton) run a copy of it in a sandbox for about
  20 seconds and then close that copy. The game window can appear and vanish.
  The real game starts right after. This can repeat on later starts.
- **Then nothing seems to happen for about 20 seconds** while about 12 GB are
  read from disk. Don't close the window.
- The first start also builds the shader cache, so it is slower.

## Building

From the `mare` branch, using MSVC and DXC from Windows Kits 10.0.26100:

```
set RUSTFLAGS=-C target-cpu=x86-64-v3
set CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
set VODKA_BUILD_ID=mare-074x-12
cargo build --release --locked -p larp --target x86_64-pc-windows-msvc
```

The released exe was also built with a PGO profile
(`-Cprofile-use=<profile>.profdata`). Without it the code is the same, just not
profile-optimized.

The released exe also differs from a plain build in one way: the build machine's
paths in panic messages were overwritten with the same-length text
`C:\Users\build` and `C:\build\mare\source\mare-074x`.
