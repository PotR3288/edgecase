// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: Apache-2.0
//! Codegen for the vendored base-node gRPC client.
//!
//! Compiles proto/base_node.proto (+ its imports, all vendored from
//! tari-project/tari v6.1.0-pre.1, unchanged in the pinned v6.3.0) into OUT_DIR
//! via tonic-build.
//! The generated module is pulled in by src/grpc_client.rs through
//! `tonic::include_proto!("tari.rpc")`, the same package name upstream's
//! minotari_app_grpc uses, so message types are field-for-field identical to
//! what the node speaks.
//!
//! Client-only codegen: edgecase is a gRPC client; no server traits needed.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tonic_build::configure()
        .build_client(true)
        // Required so that older `protoc` versions (e.g. the one shipped for
        // riscv64 linux) accept the proto3 `optional` keyword instead of
        // failing the build, mirrored from upstream's minotari_app_grpc
        // build.rs verbatim.
        .protoc_arg("--experimental_allow_proto3_optional")
        .compile_protos(&["proto/base_node.proto"], &["proto"])?;

    Ok(())
}
