// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause

//! Machine-readable device inventory, `edgecase --list-devices`.
//!
//! A supervisor (Tari Universe's GPU adapter, a HiveOS wrapper, a rig
//! dashboard) has to know which GPUs exist and whether they can mine C29
//! *before* it starts the miner, because the device selection is passed on the
//! command line. Parsing a human table is a contract nobody signed; this emits
//! one JSON object with a schema tag and exits.
//!
//! Data comes from `nvidia-smi --query-gpu=...`, which reports the driver's own
//! view: index, name, memory, compute capability, PCI bus id, UUID. Nothing
//! here touches CUDA, the probe must work on a box whose solver binary is
//! missing or stale, because "the miner cannot enumerate devices" is exactly
//! the condition a supervisor is trying to tell apart from "this box has no
//! GPUs".
//!
//! Support verdicts mirror the project's hardware floor (see
//! `docs/supported-gpus.md`): Ampere `sm_86` and newer, at least
//! [`MIN_MEMORY_MB`] of VRAM. They are advisory: the solver still decides,
//! but they let a caller grey out a card instead of launching a doomed run.

use serde::Serialize;

/// Schema tag for the emitted object. Bump only on a breaking change.
pub const SCHEMA: &str = "edgecase.devices/1";

/// Lowest CUDA compute capability the solver is built for (Ampere, `sm_86`).
pub const MIN_COMPUTE_CAPABILITY: (u32, u32) = (8, 6);

/// VRAM floor for a C29 run, in MiB. Matches Universe's
/// `MIN_GPU_MEMORY_MB_FOR_C29`.
pub const MIN_MEMORY_MB: u64 = 6144;

/// One device, in the shape a supervisor consumes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GpuDevice {
    pub device_id: u32,
    pub name: String,
    pub vendor: String,
    /// VRAM in MiB, when the driver reported it.
    pub memory_mb: Option<u64>,
    /// As the driver prints it (`"8.6"`), kept verbatim so a caller can show
    /// the raw value instead of a lossy re-formatting.
    pub compute_capability: Option<String>,
    pub pci_bus_id: Option<String>,
    pub uuid: Option<String>,
    /// Whether this device clears the project's hardware floor.
    pub c29_supported: bool,
    /// Why it does not, in words a UI can show. `None` when supported.
    pub unsupported_reason: Option<String>,
}

impl GpuDevice {
    /// Verdict from the reported capability + memory. Unknown values do not
    /// fail a device: a probe that cannot see a number must not disable a card
    /// that has been mining for weeks.
    fn verdict(compute: Option<&str>, memory_mb: Option<u64>) -> (bool, Option<String>) {
        let mut reasons: Vec<String> = Vec::new();
        if let Some(text) = compute
            && let Some((major, minor)) = parse_compute_capability(text)
            && (major, minor) < MIN_COMPUTE_CAPABILITY
        {
            reasons.push(format!(
                "compute capability {text} is below the sm_{}{} floor",
                MIN_COMPUTE_CAPABILITY.0, MIN_COMPUTE_CAPABILITY.1
            ));
        }
        if let Some(mb) = memory_mb
            && mb < MIN_MEMORY_MB
        {
            reasons.push(format!(
                "{mb} MiB VRAM is below the {MIN_MEMORY_MB} MiB C29 floor"
            ));
        }
        if reasons.is_empty() {
            (true, None)
        } else {
            (false, Some(reasons.join("; ")))
        }
    }
}

/// `"8.6"` → `(8, 6)`. Anything unexpected returns `None` rather than guessing.
pub fn parse_compute_capability(text: &str) -> Option<(u32, u32)> {
    let (major, minor) = text.trim().split_once('.')?;
    Some((major.trim().parse().ok()?, minor.trim().parse().ok()?))
}

/// Parse the `--format=csv,noheader,nounits` output of
/// `--query-gpu=index,name,memory.total,compute_cap,pci.bus_id,uuid`.
///
/// The name is the only field that may itself contain a comma, so the row is
/// split from the right and whatever remains is the name.
pub fn parse_nvidia_smi_csv(text: &str) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
        if parts.len() < 6 {
            continue;
        }
        let Ok(device_id) = parts[0].parse::<u32>() else {
            continue;
        };
        let name = parts[1..parts.len() - 4].join(", ");
        // Field order: index, name…, memory.total, compute_cap, pci.bus_id, uuid.
        let memory_mb = parse_memory_mb(parts[parts.len() - 4]);
        let compute_capability = non_empty(parts[parts.len() - 3]);
        let pci_bus_id = non_empty(parts[parts.len() - 2]);
        let uuid = non_empty(parts[parts.len() - 1]);
        let (c29_supported, unsupported_reason) =
            GpuDevice::verdict(compute_capability.as_deref(), memory_mb);
        devices.push(GpuDevice {
            device_id,
            name,
            vendor: "nvidia".to_string(),
            memory_mb,
            compute_capability,
            pci_bus_id,
            uuid,
            c29_supported,
            unsupported_reason,
        });
    }
    devices.sort_by_key(|d| d.device_id);
    devices
}

/// `"12288 MiB"`, `"12288"`, or `"[N/A]"` → number or `None`.
fn parse_memory_mb(text: &str) -> Option<u64> {
    let text = text.trim();
    let digits: String = text.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse().ok()
}

/// nvidia-smi prints `[N/A]` (and, for some fields, `N/A`) for unsupported
/// queries, those must become `None`, not the literal string.
fn non_empty(text: &str) -> Option<String> {
    let text = text.trim();
    if text.is_empty() || text == "N/A" || text.contains("[N/A]") || text == "Unknown" {
        None
    } else {
        Some(text.to_string())
    }
}

/// Parse `rocminfo` output into device entries for AMD GPU agents only (CPU
/// agents are skipped (a supervisor listing GPUs does not want the host CPU).
///
/// rocminfo prints one block per HSA agent, headed by an `Agent N` line; each
/// block carries `Name:`, `Marketing Name:`, `Uuid:` and, under `ISA Info:`,
/// the ISA target triple (`amdgcn-amd-amdhsa--gfx1100`). The gfx target is
/// what a per-arch solver build is named after, so it goes into
/// `compute_capability` (extracted from the triple; everything after the
/// final `--`); [`GpuDevice::verdict`] cannot parse it as a CUDA capability and treats it as unknown, which keeps the device
/// eligible (a probe that cannot see a number must not disable a card).
/// `device_id` is the 0-based ordinal among GPU agents only: that is what a
/// HIP solver's `--device N` means.
pub fn parse_rocminfo(text: &str) -> Vec<GpuDevice> {
    /// Accumulated state for one HSA agent block.
    #[derive(Default)]
    struct AgentBlock {
        is_gpu: bool,
        name: String,
        marketing: String,
        uuid: Option<String>,
        isa_target: Option<String>,
        in_isa: bool,
    }

    impl AgentBlock {
        /// Bank this block as a device entry, or `None` for non-GPU agents.
        fn bank(self, ordinal: u32) -> Option<GpuDevice> {
            if !self.is_gpu {
                return None;
            }
            let name = if self.marketing.is_empty() {
                self.name.clone()
            } else {
                self.marketing
            };
            let (c29_supported, unsupported_reason) =
                GpuDevice::verdict(self.isa_target.as_deref(), None);
            Some(GpuDevice {
                device_id: ordinal,
                name,
                vendor: "amd".to_string(),
                memory_mb: None, // pool sizes are parseable but fragile; unknown stays eligible
                compute_capability: self.isa_target,
                pci_bus_id: None,
                uuid: self.uuid,
                c29_supported,
                unsupported_reason,
            })
        }
    }

    let mut devices = Vec::new();
    let mut gpu_ordinal: u32 = 0;
    let mut block = AgentBlock::default();

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("Agent ")
            && !rest.is_empty()
            && rest.chars().all(|c| c.is_ascii_digit())
        {
            // New agent block: bank the previous one, then reset.
            if let Some(d) = block.bank(gpu_ordinal) {
                gpu_ordinal += 1;
                devices.push(d);
            }
            block = AgentBlock::default();
            continue;
        }
        // Inside the ISA section only the target triple matters; elsewhere
        // the agent-level identity fields do. `Marketing Name:` never matches
        // a bare `Name:` prefix, so the order of these checks is safe.
        if block.in_isa {
            if let Some(v) = trimmed.strip_prefix("Name:") {
                // The triple is amdgcn-amd-amdhsa--gfx1100; the gfx target,
                // which per-arch solver builds are named after, is everything
                // after the final `--`. A bare target (no `--`) passes through.
                let v = v.trim();
                let target = v.rsplit("--").next().unwrap_or(v).to_string();
                // A GPU agent lists its concrete ISA first and generic
                // fallbacks after it (gfx1100, then gfx11-generic). The
                // per-arch build is named for the CONCRETE target: keep the
                // first non-generic one seen; a generic never displaces it.
                match &block.isa_target {
                    None => block.isa_target = Some(target),
                    Some(cur) if cur.ends_with("-generic") && !target.ends_with("-generic") => {
                        block.isa_target = Some(target); // concrete beats generic, even listed later
                    }
                    _ => {}
                }
            }
        } else {
            match trimmed {
                "ISA Info:" => block.in_isa = true,
                _ => {
                    if let Some(v) = trimmed.strip_prefix("Marketing Name:") {
                        block.marketing = v.trim().to_string();
                    } else if let Some(v) = trimmed.strip_prefix("Uuid:") {
                        block.uuid = non_empty(v);
                    } else if let Some(v) = trimmed.strip_prefix("Device Type:") {
                        block.is_gpu = v.trim() == "GPU";
                    } else if let Some(v) = trimmed.strip_prefix("Name:") {
                        block.name = v.trim().to_string();
                    }
                }
            }
        }
    }
    // Last block: the output ends without a following `Agent N` header.
    if let Some(d) = block.bank(gpu_ordinal) {
        devices.push(d);
    }
    devices
}

/// The whole `--list-devices` payload.
#[derive(Debug, Serialize)]
pub struct DeviceReport {
    pub schema: &'static str,
    pub miner: &'static str,
    /// Which driver tool produced this (`nvidia-smi` today; AMD needs another).
    pub source: &'static str,
    pub count: usize,
    pub devices: Vec<GpuDevice>,
    /// Set only when the probe itself failed (no driver tool, non-zero exit).
    /// An empty `devices` list with no error means "the driver sees no GPUs".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

const QUERY: &str = "index,name,memory.total,compute_cap,pci.bus_id,uuid";

/// Runs the driver probes and builds the report. NVIDIA first: a successful
/// nvidia-smi run reports exactly what it listed, unchanged. When nvidia-smi
/// lists nothing or cannot run at all, falls back to `rocminfo` so an AMD-only
/// host gets a real inventory instead of "nvidia-smi could not be run". A
/// rocminfo failure is only surfaced as an error when nvidia-smi itself never
/// ran cleanly) on a box whose NVIDIA probe succeeded (even with zero GPUs)
/// the missing ROCm tooling is not an inventory failure. An empty `devices`
/// list with no error means "the drivers see no GPUs".
pub fn probe() -> DeviceReport {
    let mut nvidia_error: Option<String> = None;
    let mut nvidia_ran_ok = false;

    match std::process::Command::new("nvidia-smi")
        .args([
            &format!("--query-gpu={QUERY}"),
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(out) if out.status.success() => {
            nvidia_ran_ok = true;
            let devices = parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout));
            if !devices.is_empty() {
                return DeviceReport {
                    schema: SCHEMA,
                    miner: "edgecase",
                    source: "nvidia-smi",
                    count: 0,
                    devices: Vec::new(),
                    error: None,
                }
                .with_devices(devices);
            }
        }
        Ok(out) => {
            nvidia_error = Some(format!(
                "nvidia-smi exited {}: {}",
                out.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&out.stderr).trim()
            ))
        }
        Err(e) => nvidia_error = Some(format!("nvidia-smi could not be run: {e}")),
    }

    let mut amd_error: Option<String> = None;
    match std::process::Command::new("rocminfo").output() {
        Ok(out) if out.status.success() => {
            let devices = parse_rocminfo(&String::from_utf8_lossy(&out.stdout));
            if !devices.is_empty() {
                return DeviceReport {
                    schema: SCHEMA,
                    miner: "edgecase",
                    source: "rocminfo",
                    count: 0,
                    devices: Vec::new(),
                    error: None,
                }
                .with_devices(devices);
            }
        }
        Ok(out) => {
            amd_error = Some(format!(
                "rocminfo exited {}: {}",
                out.status.code().unwrap_or(-1),
                String::from_utf8_lossy(&out.stderr).trim()
            ))
        }
        Err(e) => amd_error = Some(format!("rocminfo could not be run: {e}")),
    }

    // Neither probe produced a device. Report the failures, but only when the
    // NVIDIA side never ran cleanly (see fn doc for why). Compute `source`
    // before the match moves the error options out of scope.
    let source = if nvidia_ran_ok || nvidia_error.is_some() {
        "nvidia-smi"
    } else {
        "rocminfo"
    };
    let error = if nvidia_ran_ok {
        None
    } else {
        match (nvidia_error, amd_error) {
            (Some(a), Some(b)) => Some(format!("{a}; {b}")),
            (a, b) => a.or(b),
        }
    };
    DeviceReport {
        schema: SCHEMA,
        miner: "edgecase",
        source,
        count: 0,
        devices: Vec::new(),
        error,
    }
}

impl DeviceReport {
    fn with_devices(mut self, devices: Vec<GpuDevice>) -> Self {
        self.count = devices.len();
        self.devices = devices;
        self
    }

    /// Single-line-per-object JSON (pretty-printed: a human may read it too).
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_else(|e| {
            format!(
                "{{\"schema\":\"{}\",\"devices\":[],\"count\":0,\"error\":\"serialize failed: {e}\"}}",
                SCHEMA
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RTX3060: &str =
        "0, NVIDIA GeForce RTX 3060, 12288, 8.6, 00000000:01:00.0, GPU-aaaa-1111\n";
    const RTX4090: &str =
        "1, NVIDIA GeForce RTX 4090, 24564, 8.9, 00000000:02:00.0, GPU-bbbb-2222\n";
    /// Old card: Kepler-class capability, well under the floor.
    const GTX780: &str = "2, NVIDIA GeForce GTX 780, 3072, 3.5, 00000000:03:00.0, GPU-cccc-3333\n";

    #[test]
    fn parses_a_single_gpu() {
        let devices = parse_nvidia_smi_csv(RTX3060);
        assert_eq!(devices.len(), 1);
        let d = &devices[0];
        assert_eq!(d.device_id, 0);
        assert_eq!(d.name, "NVIDIA GeForce RTX 3060");
        assert_eq!(d.vendor, "nvidia");
        assert_eq!(d.memory_mb, Some(12288));
        assert_eq!(d.compute_capability.as_deref(), Some("8.6"));
        assert_eq!(d.pci_bus_id.as_deref(), Some("00000000:01:00.0"));
        assert_eq!(d.uuid.as_deref(), Some("GPU-aaaa-1111"));
        assert!(d.c29_supported, "an RTX 3060 must be eligible");
        assert_eq!(d.unsupported_reason, None);
    }

    #[test]
    fn sorts_by_device_id_and_keeps_names_with_commas() {
        // Some workstation names carry a comma; the row must not mis-split.
        let text = "1, NVIDIA RTX A6000, Ada, 49140, 8.6, 00000000:02:00.0, GPU-x\n0, NVIDIA GeForce RTX 3060, 12288, 8.6, 00000000:01:00.0, GPU-y\n";
        let devices = parse_nvidia_smi_csv(text);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].device_id, 0, "sorted by index");
        assert_eq!(devices[1].name, "NVIDIA RTX A6000, Ada");
        assert_eq!(devices[1].memory_mb, Some(49140));
    }

    #[test]
    fn too_old_cards_are_reported_as_unsupported_with_a_reason() {
        let devices = parse_nvidia_smi_csv(GTX780);
        let d = &devices[0];
        assert!(!d.c29_supported);
        let reason = d.unsupported_reason.as_deref().expect("reason");
        assert!(reason.contains("3.5"), "reason was: {reason}");
        assert!(reason.contains("below the"), "reason was: {reason}");
    }

    #[test]
    fn low_vram_is_unsupported_even_on_a_new_architecture() {
        let text = "0, NVIDIA GeForce RTX 3050 Laptop, 4096, 8.6, 00000000:01:00.0, GPU-z\n";
        let devices = parse_nvidia_smi_csv(text);
        assert!(!devices[0].c29_supported);
        assert!(
            devices[0]
                .unsupported_reason
                .as_deref()
                .expect("reason")
                .contains("4096 MiB")
        );
    }

    #[test]
    fn unknown_fields_do_not_disable_a_device() {
        // `[N/A]` is what nvidia-smi prints for an unsupported query; a card
        // whose capability cannot be read must stay eligible (never silently
        // drop a rig that was working yesterday).
        let text = "0, NVIDIA GeForce RTX 3060, 12288, [N/A], 00000000:01:00.0, GPU-a\n";
        let devices = parse_nvidia_smi_csv(text);
        assert!(devices[0].c29_supported);
        assert_eq!(devices[0].compute_capability, None);
    }

    #[test]
    fn junk_lines_are_skipped_not_fatal() {
        let text = "\nNo devices were found\n0, NVIDIA GeForce RTX 3060, 12288, 8.6, b, c\n";
        let devices = parse_nvidia_smi_csv(text);
        assert_eq!(devices.len(), 1, "only the real row survives");
    }

    #[test]
    fn empty_output_is_an_empty_list() {
        assert!(parse_nvidia_smi_csv("").is_empty());
    }

    #[test]
    fn report_json_carries_the_schema_and_count() {
        let report = DeviceReport {
            schema: SCHEMA,
            miner: "edgecase",
            source: "nvidia-smi",
            count: 0,
            devices: Vec::new(),
            error: None,
        }
        .with_devices(parse_nvidia_smi_csv(&format!("{RTX3060}{RTX4090}")));
        let json = report.to_json();
        let parsed: serde_json::Value = serde_json::from_str(&json).expect("valid JSON");
        assert_eq!(parsed["schema"], SCHEMA);
        assert_eq!(parsed["miner"], "edgecase");
        assert_eq!(parsed["count"], 2);
        assert_eq!(parsed["devices"][1]["name"], "NVIDIA GeForce RTX 4090");
        assert_eq!(parsed["devices"][1]["c29_supported"], true);
        assert!(parsed.get("error").is_none(), "no error key on success");
    }

    #[test]
    fn probe_failure_is_reported_in_the_payload() {
        let report = DeviceReport {
            schema: SCHEMA,
            miner: "edgecase",
            source: "nvidia-smi",
            count: 0,
            devices: Vec::new(),
            error: Some("nvidia-smi could not be run: not found".to_string()),
        };
        let parsed: serde_json::Value = serde_json::from_str(&report.to_json()).expect("JSON");
        assert_eq!(parsed["count"], 0);
        assert!(
            parsed["error"]
                .as_str()
                .expect("error")
                .contains("not found")
        );
    }

    // rocminfo output: excerpt of a real gfx1100 capture (ROCm 7.2 under WSL):
    // one CPU agent, then the GPU agent; only the fields the parser reads are
    // kept. The CPU block carries its own ISA section on purpose: it must not
    // leak into the device list.
    const ROCMINFO_XTX: &str = "\
WSL environment detected.
=====================    
HSA System Attributes    
=====================    
Runtime Version:         1.18

==========               
HSA Agents               
==========               
*******                  
Agent 1                  
*******                  
  Name:                    AMD Ryzen 9 9950X3D 16-Core Processor
  Uuid:                    CPU-XX                             
  Marketing Name:          AMD Ryzen 9 9950X3D 16-Core Processor
  Vendor Name:             CPU                                
  Device Type:             CPU                                
  ISA Info:                
    ISA 1                    
      Name:                    x86_64-linux-gnu               
*******                  
Agent 2                  
*******                  
  Name:                    gfx1100                            
  Uuid:                    GPU-13e255a1b929e15b               
  Marketing Name:          AMD Radeon RX 7900 XTX             
  Vendor Name:             AMD                                
  Device Type:             GPU                                
  ISA Info:                
    ISA 1                    
      Name:                    amdgcn-amd-amdhsa--gfx1100         
    ISA 2                    
      Name:                    amdgcn-amd-amdhsa--gfx11-generic   
";

    #[test]
    fn parses_an_amd_gpu_and_skips_the_cpu_agent() {
        let devices = parse_rocminfo(ROCMINFO_XTX);
        assert_eq!(devices.len(), 1, "only the GPU agent is a device");
        let d = &devices[0];
        // The GPU is HSA Agent 2 but HIP device 0 (ordinal among GPUs only).
        assert_eq!(d.device_id, 0);
        assert_eq!(d.name, "AMD Radeon RX 7900 XTX", "marketing name wins");
        assert_eq!(d.vendor, "amd");
        // The agent lists the concrete ISA first and gfx11-generic as a
        // fallback: selection must land on the concrete target, which is what
        // c29_solver_gfxNNN builds are named after; selecting gfx11-generic
        // would find no matching build.
        assert_eq!(d.compute_capability.as_deref(), Some("gfx1100"));
        assert_eq!(d.uuid.as_deref(), Some("GPU-13e255a1b929e15b"));
        // The gfx target is not a CUDA capability: verdict must treat it as
        // unknown and keep the card eligible, never disable it.
        assert!(d.c29_supported);
        assert_eq!(d.unsupported_reason, None);
    }

    #[test]
    fn rocminfo_without_gpu_agents_is_empty() {
        let cpu_only = "Agent 1\n*******\n  Name: CPU\n  Device Type:             CPU\n";
        assert!(parse_rocminfo(cpu_only).is_empty());
        assert!(parse_rocminfo("").is_empty());
    }

    #[test]
    fn rocminfo_junk_lines_are_skipped_not_fatal() {
        let text = "\nNo agents found\nAgent X\n  Name: broken\n";
        assert!(parse_rocminfo(text).is_empty(), "no GPU block, no device");
    }
}
