// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
//! Vendored base-node gRPC client.
//!
//! Replaces `minotari_app_grpc`'s BaseNodeClient with a tonic client generated
//! from the vendored protos in `proto/` (copied verbatim from
//! tari-project/tari @ v6.1.0-pre.1, unchanged in the pinned v6.3.0, see
//! build.rs). The generated module keeps upstream's package
//! name (`tari.rpc`), so message types are field-for-field identical to what
//! `minotari_app_grpc::tari_rpc` produced, since both are generated from the
//! same .proto files.
//!
//! Auth: edgecase hardcoded `GrpcAuthentication::None` all along (no token, no
//! interceptor), a plain Channel is the whole transport story. If config ever
//! gains an auth key, add a tonic interceptor here and nowhere else.

// Vendored generated code: edgecase uses only a slice of the RPC surface, so
// unused message types are expected dead code; every generated client method
// returns Result<_, tonic::Status>, which is inherently large (same as upstream).
#[allow(dead_code)]
#[allow(clippy::result_large_err)]
pub mod tari_rpc {
    tonic::include_proto!("tari.rpc");
}

// Re-export every generated message type + oneof module at this module's top
// level so `use crate::grpc_client as grpc;` in work.rs resolves exactly the
// names the old `use minotari_app_grpc::tari_rpc as grpc;` did. (No collision:
// the generated client struct lives inside the `base_node_client` submodule,
// not at package top level.)
pub use tari_rpc::*;

use tonic::transport::{Channel, Endpoint};

/// Same 64 MiB ceiling work.rs used with the upstream client, block templates
/// and assembled blocks grow with chain state, and a mid-cycle decode failure
/// here would look like a node outage.
const MAX_GRPC_MESSAGE_SIZE: usize = 64 << 20;

/// Base-node gRPC client (the four RPCs edgecase uses). Same name as the old
/// `minotari_app_utilities::parse_miner_input::BaseNodeGrpcClient` alias target,
/// so work.rs churn is a type rename.
pub struct BaseNodeClient {
    inner: tari_rpc::base_node_client::BaseNodeClient<Channel>,
}

// tonic's Status is a large Err variant (code + message + metadata enum); every
// generated client method carries it, so this wrapper does too.
#[allow(clippy::result_large_err)]
impl BaseNodeClient {
    /// Connect to the base node at `addr`. Production configs carry an explicit
    /// scheme (`http://host:port`); tonic 0.13's Endpoint requires one, so a
    /// bare host:port is normalized, same rule as the oracle harness
    /// (a bare address fails with "transport error" even on an open port).
    pub async fn connect(addr: &str) -> anyhow::Result<Self> {
        let addr = if addr.starts_with("http") {
            addr.to_string()
        } else {
            format!("http://{addr}")
        };
        let channel = Endpoint::new(addr)?.connect().await?;
        Ok(Self {
            inner: tari_rpc::base_node_client::BaseNodeClient::new(channel)
                .max_encoding_message_size(MAX_GRPC_MESSAGE_SIZE)
                .max_decoding_message_size(MAX_GRPC_MESSAGE_SIZE),
        })
    }

    /// GetNewBlockTemplate: fetch a mining template for the requested PoW algo.
    pub async fn get_new_block_template(
        &mut self,
        request: impl tonic::IntoRequest<NewBlockTemplateRequest>,
    ) -> Result<tonic::Response<NewBlockTemplateResponse>, tonic::Status> {
        self.inner.get_new_block_template(request).await
    }

    /// GetNewBlock: MMR assembly for a template (the request IS the template,
    /// coinbase output + kernel already appended by fetch_work).
    pub async fn get_new_block(
        &mut self,
        request: impl tonic::IntoRequest<NewBlockTemplate>,
    ) -> Result<tonic::Response<GetNewBlockResult>, tonic::Status> {
        self.inner.get_new_block(request).await
    }

    /// SubmitBlock: submit the assembled block with a solution. The node's
    /// verdict (accept / reject status) is what work.rs surfaces to the console.
    pub async fn submit_block(
        &mut self,
        request: impl tonic::IntoRequest<Block>,
    ) -> Result<tonic::Response<SubmitBlockResponse>, tonic::Status> {
        self.inner.submit_block(request).await
    }

    /// GetTipInfo: chain tip/metadata; the staleness probe that runs while
    /// solvers are mid-cycle.
    pub async fn get_tip_info(
        &mut self,
        request: impl tonic::IntoRequest<Empty>,
    ) -> Result<tonic::Response<TipInfoResponse>, tonic::Status> {
        self.inner.get_tip_info(request).await
    }
}
