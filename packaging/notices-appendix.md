## Non-crate components

### Tari crates (BSD-3-Clause, The Tari Project)

`tari_common`, `tari_common_types`, `tari_transaction_components` and
`tari_hashing` are linked into the Rust host for coinbase construction
(ConsensusManager, output/kernel conversions). They are pinned to public
upstream `tari-project/tari` at tag `v6.3.0` in `Cargo.toml` and `Cargo.lock`,
and appear in the crate table above with their license texts.

`tari_core`, `minotari_app_grpc`, `tari_node_components` and
`minotari_app_utilities` are not dependencies in any profile — neither the
release graph nor dev-dependencies — and neither they nor their dependencies
(randomx-rs and the rest) appear in `Cargo.lock`. The base-node client is the
vendored-proto tonic client in `src/grpc_client.rs`; wallet-address parsing is
local code in `src/work.rs`.

### Vendored protocol definitions (BSD-3-Clause)

`proto/*.proto` are copied verbatim from `tari-project/tari @ v6.1.0-pre.1`
(unchanged in the pinned `v6.3.0`), with copyright headers and a provenance
comment at each file top. They are compiled into the host binary via `build.rs`
(tonic-build) and are not crates, so they do not appear in the table above.
Re-vendor on Tari schema changes.

### Reproduced upstream routines (BSD-3-Clause, The Tari Project)

Three upstream routines are reproduced in the tree instead of being pulled in
as crates, under the same BSD-3-Clause and The Tari Project copyright. They
were copied from `v6.1.0-pre.1` and are unchanged in the pinned `v6.3.0`:

- `grpc_output_with_payref` in `src/work.rs`, a copy of `minotari_app_grpc`'s
  `conversions::transaction_output::grpc_output_with_payref` with two
  documented divergences (the `block_hash` parameter is dropped, and sidechain
  outputs are rejected rather than converted).
- The `TransactionKernel` -> gRPC conversion in `src/work.rs`, a verbatim field
  mapping from `minotari_app_grpc`'s `conversions::transaction_kernel`.
- `mining_hash` in `src/work.rs`, rewritten from the published
  domain-separated BLAKE2b-256 header hash that `tari_node_components`
  implements.

Each carries the upstream path, tag and its divergences in a doc comment.

### nexus shared crate (BSD-3-Clause)

Shared host infrastructure linked into the Rust host: config utilities, HTTP API
core, config watcher, notifications, stratum framing, the `[[pool]]`
work-source failover engine, and donation slots. Pinned by rev in
`Cargo.toml`/`Cargo.lock`; public repo (github.com/PotR3288/nexus), original
BSD-3-Clause code shared with xtminer.

### Clean-room solver and oracle (PotR3288 own work, BSD-3-Clause)

`solver/p81/` (trim, seed, recovery, finder kernels) and `solver/cleanroom/`
(key derivation, edge construction, cycle verification, packing, difficulty)
are original implementations written for this project and released under the
same BSD-3-Clause license.

### Runtime and toolchain components

These are supplied by the machine that runs the binary, not redistributed here:

- **CUDA runtime and driver** — installed by the user from NVIDIA; governed by
  the NVIDIA CUDA Toolkit EULA. No CUDA library is bundled in the release
  archives.
- **libstdc++ / libgcc** — dynamically linked system libraries, GPLv3 with the
  GCC Runtime Library Exception.
- **glibc** — LGPL-2.1-or-later, dynamically linked system library.

## Design ideas

- The multi-pass low-memory seeding design and the measured-survival
  capacity-planning concept behind the `C29_MULTIPASS` / `memory-plan` features
  trace to Macotaur (big-chief-1889, BSD-3-Clause) as ideas; this is an
  independent reimplementation in Rust/CUDA with no code copied.
- The Cuckaroo29 algorithm family (siphash edge generation, bucket-and-trim
  cascade, path-reversal cycle recovery) traces to John Tromp's reference
  implementations; this solver is an independent implementation.
