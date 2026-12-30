# Why edgecase supports only NVIDIA RTX 30-, 40- and 50-series cards

A plain-language explanation. No prior GPU knowledge needed.

This page is about NVIDIA. AMD cards are provisional and source-build only:
no release archive ships a `gfx*` binary, and the one-line installer will not
give you a working AMD build (see the README's AMD section).

## The short version

edgecase ships one binary whose GPU code is compiled primarily for three
architectures: `sm_86`, `sm_89`, `sm_120`, the RTX 30-, 40- and 50-series.
Anything older (the GTX 10/16 series, the original RTX 20 series, Titan and
workstation cards from before 2020) will not run, because the binary contains no
machine code for those cards.

- Maxwell, Pascal and Volta (compute capability below 7.5) are impossible with
  the CUDA 13.x toolchain most builds use: the compiler does not accept them
  at all. Supporting them would mean pinning a pre-13 toolkit forever.
- Turing (RTX 20-series / GTX 16, `sm_75`) is still buildable, but is excluded
  by policy.

The release tarball is built with CUDA 12.8 (see README, "Runtime floor") for a
reproducible glibc baseline; 12.8 could emit pre-Turing code as well. It does
not, for the same policy reason: one arch set, every card in it verified. This
document explains why that trade-off is reasonable.

## Some background: what "compiled for a card" actually means

Every NVIDIA GPU generation has its own machine language, called
an architecture. NVIDIA assigns each one a code: the RTX 30-series cards (3060,
3080, 3090...) are `sm_86`, the RTX 40-series (4070, 4080, 4090) are `sm_89`,
and the newest RTX 50-series are `sm_120`. The numbers are not performance
ratings, they are generation labels, like model years.

When a developer writes GPU code, they tell the compiler (a program called
`nvcc`, part of the CUDA toolkit) exactly which generations to translate the
code into. The output is a file that contains pre-translated machine code for
each generation, called a fatbin: one package that ships several translated
editions, and the graphics driver on the user's machine picks the edition
matching its card.

edgecase's `build.sh` does exactly this: by default it builds one fatbin
containing `sm_86`, `sm_89` and `sm_120`, one binary that covers all RTX 30-,
40- and 50-series cards. (It can also build a single-generation binary with
e.g. `./build.sh sm_86` for backward compatibility.)

## Why older cards are not included

For the pre-Turing generations the compiler refuses. In CUDA toolkit 13.0
(released 2025), NVIDIA removed all support for generating code for
architectures older than compute capability 7.5. Concretely, that removes:

- Maxwell (GTX 900 and 10 series, e.g. GTX 970, GTX 1080)
- Pascal (GTX 1050/1060/1070, some Titan cards)
- Volta (Tesla V100, Titan V)

And since the original RTX 20 series is Turing (compute capability 7.5), it
sits exactly at the cutoff: still compilable, not worth claiming. The
floor is set at the Ampere generation (RTX 30-series, `sm_86`) rather than
including Turing. Turing cards that would run this workload are rare and old enough that the extra build cost buys little.

## Fallback mechanisms

CUDA offers two forward-compatibility tricks, and neither helps here:

- PTX: shipping the compiler's intermediate code and letting the driver on the
  user's machine translate it at load time. This only helps newer cards, not
  older ones, and only within the same compute-capability major version. A
  driver can JIT `compute_120` PTX onto a hypothetical future sm_125 card, but
  every major version transition in NVIDIA's history (Pascal → Volta, Ampere →
  Hopper, etc.) has required recompilation, so a next-generation card would
  need a rebuild against a newer CUDA toolkit (a build-script edit, not a code
  change). For supported cards the PTX is inert: the driver always prefers the
  exact-matching SASS, so a 50-series card loads native sm_120 code and never
  JITs.
- JIT from older toolchains: a binary built with CUDA 12.x can still target
  Maxwell/Pascal/Volta, and such a build would run there. (The release binary
  is built with 12.8; the arch list is pinned by `C29_FATBIN_ARCHS`, not forced
  by the compiler.) Carrying those cards would mean a second arch set, and
  therefore a second build of the solver, for hardware that cannot be tested,
  with the pre-Turing toolkit going away entirely in CUDA 13.

The decision, recorded alongside the related AMD-portability decision, is to
keep one multi-architecture fatbin built from a single pinned toolkit: one
build, three card generations, all verified.

## AMD GPUs (provisional)

An AMD build is included in the tarball for early testing only. It is a
per-architecture HIP binary rather than the NVIDIA fatbin, one build per gfx
target: `gfx1100` (RX 7900 XTX/XT/GRE) and `gfx1101` (RX 7800 XT). There is no
AMD-specific optimization and no performance claim, and it needs more testing on
real cards before it can be called supported.

What has actually run: both targets build, pass the solver's own proof check
(`verify failures: 0`), and produce byte-identical per-bucket census digests
across architectures and hosts. The fast seed pass needs a driver that grants
more than 64 KB of opt-in dynamic shared memory; hosts that refuse it fall back to
the shipped seed path with a banner, so AMD throughput is the shipped path's.
RDNA2 (`gfx1030`, RX 6800/6900/6700) compiles but has not run on hardware.
Intel GPUs are not supported.

## Why the miner depends on the compiler version

A mining solver is not a thin wrapper around a graphics API: edgecase's entire
Cuckaroo29 workload (the trimming kernels, edge generation and key derivation)
lives in CUDA C++ source that is fully translated to GPU machine code at build
time. Unlike a game engine that can fall back to older rendering paths, the
solver either runs as compiled-for-your-GPU code or does not run at all. That is
why the supported-card question is a build-time question, and why it comes down
to which architectures the shipped fatbin contains.

## VRAM requirements and multi-pass mode

The solver's working set is measured at 5.31 GiB (5.70 GB) for the default
full-rate path, plus the CUDA context (~0.3 GB) and whatever the desktop uses.
A 12 GB card fits comfortably. An idle headless 8 GB card also fits (~7.4 GiB
free); cards that do not fit are those where something else holds memory: a
desktop/compositor, Windows WDDM overhead, AI models, or a second miner on the
same card.

The solver probes free VRAM at startup and handles a contended card gracefully
instead of failing:

- If the full-rate layout fits, it runs exactly as before (no memory-related
  output at all).
- If it does not fit, the solver switches to a chunked 4-pass layout that needs
  only 4.58 GiB (4.92 GB) and prints a banner line
  (`[chunkalloc] auto-selected k=4 ...`) explaining what happened and how to
  override it. This costs about 31% of the hashrate but keeps the card mining.
- If even that does not fit, it prints the reason and exits cleanly, never as
  an out-of-memory crash.

You can force a mode with `[solver] memory-plan = K` in config.toml (K = 1
forces the full-rate static path, which fails on a card where it does not fit;
K = 4 forces the chunked layout on any card). Multi-pass K works with any value
1–4 when set explicitly; the automatic path only ever picks K = 4 because that
is the first step that actually saves memory (the smaller K values re-use the
same buffers and save nothing).

Measured rates (RTX 3060, 500-graph ladder, identical cycle inventory at every
setting, zero verify failures):

| mode | memory | graphs/s | penalty |
|---|---|---|---|
| default (k=1) | 5.31 GiB | 4.53 | none |
| multi-pass k=2 | 5.31 GiB | 3.94 | −13% |
| multi-pass k=3 | 5.31 GiB | 3.49 | −23% |
| multi-pass k=4 / auto | 4.58 GiB | 3.14 | −31% |

The auto-selection is verified on real hardware under real memory contention:
with 6.4 GiB of the card held by another process (4.98 GiB free, below the
full-rate layout and above the chunked one), the solver auto-selected the
chunked layout and ran cleanly at the expected k=4 rate.

## Summary table

| Card family | Example cards | Architecture | Supported | Why |
|---|---|---|---|---|
| RTX 50-series | 5070, 5080, 5090 | `sm_120` | Yes | Included in the fatbin |
| RTX 40-series | 4070, 4080, 4090 | `sm_89` | Yes | Included in the fatbin |
| RTX 30-series | 3060, 3080, 3090 | `sm_86` | Yes | Included in the fatbin; primary test hardware |
| RTX 20-series / GTX 16 | 2080, 1660 | `sm_75` (Turing) | No | Buildable, deliberately out of the arch set: untested hardware |
| GTX 10-series | 1060, 1080 | `sm_61` (Pascal) | No | Not in the arch set; removed from CUDA 13.x entirely |
| GTX 900-series | 970, 980 | `sm_52` (Maxwell) | No | Not in the arch set; removed from CUDA 13.x entirely |
| Titan V / V100 | none | `sm_70` (Volta) | No | Not in the arch set; removed from CUDA 13.x entirely |
| AMD RDNA3 | RX 7900 XTX/XT/GRE (`gfx1100`), 7800 XT (`gfx1101`) | HIP per-gfx build | Provisional | Binary provided as-is: no AMD tuning, more testing needed |
| AMD RDNA2 | RX 6800/6900/6700 (`gfx1030`) | HIP per-gfx build | No | Compiles; has not run on hardware |
| AMD CDNA / Intel | none | wave64 / none | No | Wave64 lane geometry is not supported; no Intel path |
