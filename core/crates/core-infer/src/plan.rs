//! The inference planner (INF-011..016).
//!
//! The cost model is memory-bandwidth bound: generating one token reads every
//! active weight once, so a layer costs `bytes / bandwidth` on the device that
//! holds it. Each remote node in a pipeline adds a round trip to the
//! coordinator plus the activation transfer. Prompt processing is compute
//! bound: two FLOPs per parameter per token.
//!
//! Single-node plans (full GPU, partial offload, MoE expert offload) are always
//! scored next to distributed ones (INF-012), and among plans whose predicted
//! speed is within [`TIE_TOLERANCE`] the one with fewer nodes wins (INF-011).

use serde::{Deserialize, Serialize};

use crate::profile::{KvType, ModelProfile};

/// Relative speed difference treated as a tie.
pub const TIE_TOLERANCE: f64 = 0.02;
/// INF-016: warn when link costs cut predicted generation speed by more than this.
pub const LINK_WARNING_SHARE: f64 = 0.30;
/// Most worker nodes the planner enumerates subsets over.
pub const MAX_WORKERS: usize = 12;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeSpec {
    pub id: String,
    pub name: String,
    pub backend: String,
    /// Usable accelerator memory.
    pub vram_bytes: u64,
    /// Accelerator memory bandwidth, bytes per second.
    pub vram_bw: f64,
    /// System RAM usable for offloaded weights.
    pub ram_bytes: u64,
    pub ram_bw: f64,
    /// Effective compute, TFLOP/s.
    pub tflops: f64,
    /// One-way latency to the coordinator, seconds.
    pub link_latency_s: f64,
    /// Link throughput to the coordinator, bytes per second.
    pub link_bw: f64,
    pub coordinator: bool,
    pub build_hash: String,
    pub on_battery: bool,
    /// INF-006: the user allowed this node to join on battery.
    pub battery_allowed: bool,
    pub thermal_critical: bool,
    /// INF-013: user pinned or excluded the node.
    pub pinned: bool,
    pub excluded: bool,
}

impl NodeSpec {
    pub fn new(id: &str, vram_gb: f64, vram_bw_gbs: f64) -> Self {
        Self {
            id: id.into(),
            name: id.into(),
            backend: "cpu".into(),
            vram_bytes: gb(vram_gb),
            vram_bw: vram_bw_gbs * 1e9,
            ram_bytes: 0,
            ram_bw: 20e9,
            tflops: 5.0,
            link_latency_s: 0.0,
            link_bw: 1e9,
            coordinator: false,
            build_hash: "b0".into(),
            on_battery: false,
            battery_allowed: false,
            thermal_critical: false,
            pinned: false,
            excluded: false,
        }
    }
}

pub fn gb(v: f64) -> u64 {
    (v * 1024.0 * 1024.0 * 1024.0) as u64
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanRequest {
    pub ctx: u64,
    /// Smallest context the planner may fall back to.
    pub min_ctx: u64,
    /// Fixed KV type, or `None` to let the planner pick.
    pub kv_type: Option<KvType>,
    pub batch: u32,
    pub ubatch: u32,
    /// Compute buffers and runtime overhead per device.
    pub overhead_bytes: u64,
}

impl Default for PlanRequest {
    fn default() -> Self {
        Self {
            ctx: 16384,
            min_ctx: 4096,
            kv_type: None,
            batch: 2048,
            ubatch: 512,
            overhead_bytes: gb(0.5),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PlanKind {
    SingleGpu,
    /// Some layers stay in system RAM (`-ngl`).
    PartialOffload {
        gpu_layers: usize,
    },
    /// Expert tensors of the first `cpu_moe_layers` layers stay in RAM (`--n-cpu-moe`).
    MoeOffload {
        cpu_moe_layers: usize,
    },
    Distributed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Assignment {
    pub node: String,
    pub first_layer: usize,
    pub layers: usize,
    /// Predicted accelerator memory in use.
    pub vram_bytes: u64,
    pub vram_budget: u64,
    /// Predicted system RAM holding offloaded weights.
    pub ram_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub kind: PlanKind,
    /// Pipeline order; the coordinator comes first.
    pub nodes: Vec<Assignment>,
    pub tensor_split: Vec<f64>,
    pub ctx: u64,
    pub kv_type: KvType,
    pub batch: u32,
    pub ubatch: u32,
    pub predicted_gen_tps: f64,
    pub predicted_pp_tps: f64,
    pub warnings: Vec<String>,
}

impl Plan {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// `llama-server` arguments. `rpc` maps worker ids to the local end of
    /// their TLS tunnel (INF-003); the coordinator runs the model itself.
    pub fn server_args(&self, model: &str, rpc: &[(String, String)]) -> Vec<String> {
        let mut a: Vec<String> = vec!["-m".into(), model.into(), "-c".into(), self.ctx.to_string()];
        a.extend(["-ctk", self.kv_type.flag(), "-ctv", self.kv_type.flag()].map(String::from));
        a.extend([
            "-b".into(),
            self.batch.to_string(),
            "-ub".into(),
            self.ubatch.to_string(),
        ]);
        match &self.kind {
            PlanKind::PartialOffload { gpu_layers } => {
                a.extend(["-ngl".into(), gpu_layers.to_string()])
            }
            PlanKind::MoeOffload { cpu_moe_layers } => {
                a.extend(["-ngl", "999", "--n-cpu-moe"].map(String::from));
                a.push(cpu_moe_layers.to_string());
            }
            PlanKind::SingleGpu => a.extend(["-ngl", "999"].map(String::from)),
            PlanKind::Distributed => {
                let endpoints: Vec<&str> = self
                    .nodes
                    .iter()
                    .filter_map(|n| {
                        rpc.iter()
                            .find(|(id, _)| *id == n.node)
                            .map(|(_, ep)| ep.as_str())
                    })
                    .collect();
                a.extend(["-ngl", "999", "--split-mode", "layer"].map(String::from));
                a.extend(["--rpc".into(), endpoints.join(",")]);
                let split: Vec<String> = self
                    .tensor_split
                    .iter()
                    .map(|s| format!("{s:.4}"))
                    .collect();
                a.extend(["--tensor-split".into(), split.join(",")]);
            }
        }
        a
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rejection {
    pub node: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Planning {
    /// Best plan first.
    pub plans: Vec<Plan>,
    pub rejected: Vec<Rejection>,
}

impl Planning {
    pub fn best(&self) -> Option<&Plan> {
        self.plans.first()
    }
}

/// Nodes that may not take part, and why (INF-004, INF-006, INF-013).
pub fn eligibility(nodes: &[NodeSpec]) -> (Vec<&NodeSpec>, Vec<Rejection>) {
    let build = nodes
        .iter()
        .find(|n| n.coordinator)
        .map(|n| n.build_hash.clone());
    let mut ok = Vec::new();
    let mut rejected = Vec::new();
    for n in nodes {
        let reason = if n.excluded {
            Some("excluded by the user".to_string())
        } else if n.thermal_critical {
            Some("thermal state is critical".into())
        } else if n.on_battery && !n.battery_allowed {
            Some("on battery; allow it for this device to join".into())
        } else if build.as_ref().is_some_and(|b| *b != n.build_hash) {
            Some(format!(
                "llama.cpp build {} differs from the coordinator's; update it",
                n.build_hash
            ))
        } else {
            None
        };
        match reason {
            Some(reason) => rejected.push(Rejection {
                node: n.id.clone(),
                reason,
            }),
            None => ok.push(n),
        }
    }
    (ok, rejected)
}

pub fn plan(model: &ModelProfile, nodes: &[NodeSpec], req: &PlanRequest) -> Planning {
    let (eligible, rejected) = eligibility(nodes);
    let Some(coord) = eligible.iter().copied().find(|n| n.coordinator) else {
        return Planning {
            plans: Vec::new(),
            rejected,
        };
    };
    let workers: Vec<&NodeSpec> = eligible
        .iter()
        .copied()
        .filter(|n| !n.coordinator)
        .take(MAX_WORKERS)
        .collect();
    let kv_types: Vec<KvType> = req
        .kv_type
        .map(|k| vec![k])
        .unwrap_or_else(|| KvType::ALL.to_vec());
    let mut ctx = req.ctx.min(model.train_context.max(req.min_ctx));
    loop {
        for &kv in &kv_types {
            let mut plans = Vec::new();
            for n in std::iter::once(coord).chain(workers.iter().copied()) {
                // Only the coordinator serves; a worker alone is offered as a hint
                // the UI can use to suggest a different coordinator.
                if n.coordinator && !workers.iter().any(|w| w.pinned) {
                    plans.extend(single_node(model, n, ctx, kv, req));
                }
            }
            for mask in 1u32..(1 << workers.len()) {
                let subset: Vec<&NodeSpec> = workers
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, w)| *w)
                    .collect();
                if workers
                    .iter()
                    .any(|w| w.pinned && !subset.iter().any(|s| s.id == w.id))
                {
                    continue;
                }
                plans.extend(distributed(model, coord, &subset, ctx, kv, req));
            }
            if !plans.is_empty() {
                rank(&mut plans);
                return Planning { plans, rejected };
            }
        }
        if ctx <= req.min_ctx {
            return Planning {
                plans: Vec::new(),
                rejected,
            };
        }
        ctx = (ctx / 2).max(req.min_ctx);
    }
}

fn rank(plans: &mut [Plan]) {
    plans.sort_by(|a, b| {
        let (x, y) = (a.predicted_gen_tps, b.predicted_gen_tps);
        if (x - y).abs() <= TIE_TOLERANCE * x.max(y) {
            a.node_count().cmp(&b.node_count()).then(y.total_cmp(&x))
        } else {
            y.total_cmp(&x)
        }
    });
}

struct Costs {
    gen_s: f64,
    pp_s: f64,
}

fn layer_cost(model: &ModelProfile, l: usize, ctx: u64, kv: KvType, bw: f64, tflops: f64) -> Costs {
    let read = model.layer_bytes[l] as f64
        - model.expert_bytes[l] as f64 * (1.0 - model.active_expert_share());
    // Attention reads the KV cache; on average half full during a session.
    let kv_read = model.kv_bytes_per_layer(ctx, kv) as f64 / 2.0;
    Costs {
        gen_s: (read + kv_read) / bw,
        pp_s: 2.0 * model.layer_params[l] as f64 / (tflops * 1e12),
    }
}

#[allow(clippy::too_many_arguments)] // internal; grouping would only rename the parameters
fn finish(
    model: &ModelProfile,
    kind: PlanKind,
    nodes: Vec<Assignment>,
    ctx: u64,
    kv: KvType,
    req: &PlanRequest,
    gen_s: f64,
    pp_s: f64,
    link_s: f64,
) -> Plan {
    let total: usize = nodes.iter().map(|n| n.layers).sum::<usize>().max(1);
    let tensor_split = nodes
        .iter()
        .map(|n| n.layers as f64 / total as f64)
        .collect();
    let mut warnings = Vec::new();
    let gen_tps = 1.0 / (gen_s + link_s);
    if link_s > 0.0 && gen_tps < (1.0 - LINK_WARNING_SHARE) / gen_s {
        warnings.push(format!(
            "network links cut predicted generation speed by {:.0}%; wired Ethernet is recommended",
            100.0 * link_s / (gen_s + link_s)
        ));
    }
    if ctx < req.ctx {
        warnings.push(format!("context reduced from {} to {ctx} to fit", req.ctx));
    }
    let _ = model;
    Plan {
        kind,
        nodes,
        tensor_split,
        ctx,
        kv_type: kv,
        batch: req.batch,
        ubatch: req.ubatch,
        predicted_gen_tps: gen_tps,
        predicted_pp_tps: 1.0 / (pp_s + link_s / req.ubatch as f64),
        warnings,
    }
}

fn single_node(
    model: &ModelProfile,
    n: &NodeSpec,
    ctx: u64,
    kv: KvType,
    req: &PlanRequest,
) -> Vec<Plan> {
    let mut out = Vec::new();
    let layers = model.n_layers();
    let kv_layer = model.kv_bytes_per_layer(ctx, kv);
    let fixed = req.overhead_bytes + model.other_bytes;
    let vram_for = |l: usize| model.layer_bytes[l] + kv_layer;
    let all_vram: u64 = (0..layers).map(vram_for).sum::<u64>() + fixed;
    let assignment = |vram: u64, ram: u64, on_gpu: usize| Assignment {
        node: n.id.clone(),
        first_layer: 0,
        layers: on_gpu,
        vram_bytes: vram,
        vram_budget: n.vram_bytes,
        ram_bytes: ram,
    };
    let out_s = model.output_bytes as f64 / n.vram_bw;
    let all_gpu = |l| layer_cost(model, l, ctx, kv, n.vram_bw, n.tflops);
    if all_vram <= n.vram_bytes {
        let (g, p) = (0..layers)
            .map(all_gpu)
            .fold((out_s, 0.0), |(g, p), c| (g + c.gen_s, p + c.pp_s));
        out.push(finish(
            model,
            PlanKind::SingleGpu,
            vec![assignment(all_vram, 0, layers)],
            ctx,
            kv,
            req,
            g,
            p,
            0.0,
        ));
        return out;
    }
    // Partial offload: the last layers stay on the GPU, the first in RAM.
    if fixed <= n.vram_bytes {
        let mut used = fixed;
        let mut gpu = 0;
        for l in (0..layers).rev() {
            if used + vram_for(l) > n.vram_bytes {
                break;
            }
            used += vram_for(l);
            gpu += 1;
        }
        let cpu = layers - gpu;
        let ram: u64 = (0..cpu).map(|l| model.layer_bytes[l]).sum();
        if ram <= n.ram_bytes {
            let mut g = out_s;
            let mut p = 0.0;
            for l in 0..layers {
                let c = if l < cpu {
                    layer_cost(model, l, ctx, kv, n.ram_bw, n.tflops / 4.0)
                } else {
                    all_gpu(l)
                };
                g += c.gen_s;
                p += c.pp_s;
            }
            out.push(finish(
                model,
                PlanKind::PartialOffload { gpu_layers: gpu },
                vec![assignment(used, ram, gpu)],
                ctx,
                kv,
                req,
                g,
                p,
                0.0,
            ));
        }
        // MoE offload: keep attention on the GPU and move experts of the first
        // N layers to RAM, where only the active experts are read.
        if model.is_moe() {
            let dense_vram: u64 = (0..layers)
                .map(|l| vram_for(l) - model.expert_bytes[l])
                .sum::<u64>()
                + fixed;
            if dense_vram <= n.vram_bytes {
                let mut vram = dense_vram;
                let mut on_gpu = 0;
                for l in (0..layers).rev() {
                    if vram + model.expert_bytes[l] > n.vram_bytes {
                        break;
                    }
                    vram += model.expert_bytes[l];
                    on_gpu += 1;
                }
                let cpu_moe = layers - on_gpu;
                let ram: u64 = (0..cpu_moe).map(|l| model.expert_bytes[l]).sum();
                if ram <= n.ram_bytes {
                    let share = model.active_expert_share();
                    let mut g = out_s;
                    let mut p = 0.0;
                    for (l, expert_bytes) in model.expert_bytes.iter().enumerate() {
                        let c = all_gpu(l);
                        p += c.pp_s;
                        g += c.gen_s;
                        if l < cpu_moe {
                            let experts = *expert_bytes as f64 * share;
                            g += experts / n.ram_bw - experts / n.vram_bw;
                        }
                    }
                    out.push(finish(
                        model,
                        PlanKind::MoeOffload {
                            cpu_moe_layers: cpu_moe,
                        },
                        vec![assignment(vram, ram, layers)],
                        ctx,
                        kv,
                        req,
                        g,
                        p,
                        0.0,
                    ));
                }
            }
        }
    }
    out
}

fn distributed(
    model: &ModelProfile,
    coord: &NodeSpec,
    workers: &[&NodeSpec],
    ctx: u64,
    kv: KvType,
    req: &PlanRequest,
) -> Option<Plan> {
    let layers = model.n_layers();
    let kv_layer = model.kv_bytes_per_layer(ctx, kv);
    let worst_layer = model.layer_bytes.iter().max().copied().unwrap_or(0) + kv_layer;
    if worst_layer == 0 {
        return None;
    }
    let mut members: Vec<&NodeSpec> = std::iter::once(coord)
        .chain(workers.iter().copied())
        .collect();
    let capacity = |n: &NodeSpec| {
        let fixed = req.overhead_bytes + if n.coordinator { model.other_bytes } else { 0 };
        (n.vram_bytes.saturating_sub(fixed) / worst_layer) as usize
    };
    // Fill the fastest devices first; that minimises the summed read time.
    let mut by_speed: Vec<usize> = (0..members.len()).collect();
    by_speed.sort_by(|a, b| members[*b].vram_bw.total_cmp(&members[*a].vram_bw));
    let mut counts = vec![0usize; members.len()];
    let mut left = layers;
    for &i in &by_speed {
        let take = capacity(members[i]).min(left);
        counts[i] = take;
        left -= take;
    }
    if left > 0 {
        return None;
    }
    // Every member carries at least one layer, so that a distributed plan is
    // scored against single-node plans even when one device could hold it all
    // (INF-012); take the layer from the member holding the most.
    for i in 1..counts.len() {
        if counts[i] == 0 {
            if capacity(members[i]) == 0 {
                return None;
            }
            let donor = (0..counts.len()).max_by_key(|j| counts[*j]).unwrap_or(0);
            if counts[donor] < 2 {
                return None;
            }
            counts[donor] -= 1;
            counts[i] = 1;
        }
    }
    // Pipeline order: coordinator, then workers by descending layer count.
    let mut order: Vec<usize> = (1..members.len()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(counts[*i]));
    order.insert(0, 0);
    members = order.iter().map(|i| members[*i]).collect();
    let counts: Vec<usize> = order.iter().map(|i| counts[*i]).collect();
    let mut nodes = Vec::new();
    let mut first = 0;
    let (mut gen_s, mut pp_s, mut link_s) = (model.output_bytes as f64 / coord.vram_bw, 0.0, 0.0);
    let activation = model.embedding_length as f64 * 4.0;
    for (n, count) in members.iter().zip(&counts) {
        let mut vram = req.overhead_bytes + if n.coordinator { model.other_bytes } else { 0 };
        for l in first..first + count {
            vram += model.layer_bytes[l] + kv_layer;
            let c = layer_cost(model, l, ctx, kv, n.vram_bw, n.tflops);
            gen_s += c.gen_s;
            pp_s += c.pp_s;
        }
        if !n.coordinator {
            link_s += 2.0 * n.link_latency_s + 2.0 * activation / n.link_bw;
        }
        if vram > n.vram_bytes {
            return None;
        }
        nodes.push(Assignment {
            node: n.id.clone(),
            first_layer: first,
            layers: *count,
            vram_bytes: vram,
            vram_budget: n.vram_bytes,
            ram_bytes: 0,
        });
        first += count;
    }
    Some(finish(
        model,
        PlanKind::Distributed,
        nodes,
        ctx,
        kv,
        req,
        gen_s,
        pp_s,
        link_s,
    ))
}

/// The four-device reference cluster from section 7.1 with assumed figures.
pub fn reference_cluster() -> Vec<NodeSpec> {
    let mut laptop = NodeSpec::new("laptop-3050", 5.0, 192.0);
    laptop.coordinator = true;
    laptop.backend = "cuda".into();
    laptop.ram_bytes = gb(12.0);
    laptop.ram_bw = 40e9;
    laptop.tflops = 9.0;
    let mut ally = NodeSpec::new("rog-ally", 5.0, 100.0);
    ally.backend = "vulkan".into();
    ally.link_latency_s = 0.0004;
    ally.link_bw = 110e6;
    let mut mac = NodeSpec::new("macbook-air-m1", 4.0, 68.0);
    mac.backend = "metal".into();
    mac.link_latency_s = 0.0004;
    mac.link_bw = 110e6;
    let mut old = NodeSpec::new("laptop-1050", 1.5, 112.0);
    old.backend = "vulkan".into();
    old.link_latency_s = 0.0004;
    old.link_bw = 110e6;
    old.tflops = 1.8;
    vec![laptop, ally, mac, old]
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn dense_24b() -> ModelProfile {
        ModelProfile::synthetic_dense(24.0, 4.0, 40, 5120, 8, 32)
    }

    #[test]
    fn inf_011_reference_cluster_fits_a_24b_model_across_nodes() {
        let p = plan(
            &dense_24b(),
            &reference_cluster(),
            &PlanRequest {
                ctx: 8192,
                min_ctx: 4096,
                ..Default::default()
            },
        );
        let best = p.best().expect("fits");
        assert_eq!(best.kind, PlanKind::Distributed);
        assert!(best.node_count() >= 3, "{best:#?}");
        assert_eq!(best.nodes[0].node, "laptop-3050", "coordinator first");
        assert_eq!(best.nodes.iter().map(|n| n.layers).sum::<usize>(), 40);
        assert!((best.tensor_split.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        for n in &best.nodes {
            assert!(n.vram_bytes <= n.vram_budget, "{n:?}");
        }
        let args = best.server_args(
            "m.gguf",
            &[
                ("rog-ally".into(), "127.0.0.1:50101".into()),
                ("macbook-air-m1".into(), "127.0.0.1:50102".into()),
            ],
        );
        let rpc = args.iter().position(|a| a == "--rpc").unwrap();
        assert!(
            args[rpc + 1].starts_with("127.0.0.1:"),
            "RPC only via local tunnel ends (INF-003)"
        );
    }

    #[test]
    fn inf_012_single_node_wins_when_it_fits() {
        let model = ModelProfile::synthetic_dense(3.0, 4.5, 28, 3072, 8, 24);
        let p = plan(&model, &reference_cluster(), &PlanRequest::default());
        let best = p.best().unwrap();
        assert_eq!(best.kind, PlanKind::SingleGpu, "{best:#?}");
        assert!(
            p.plans.iter().any(|pl| pl.kind == PlanKind::Distributed),
            "distribution was scored too"
        );
    }

    #[test]
    fn inf_012_moe_expert_offload_beats_the_cluster() {
        // 30B-A3B style: 17 GB of weights, 8 of 128 experts active.
        let model =
            ModelProfile::synthetic_dense(30.0, 4.5, 48, 2048, 4, 32).with_experts(0.9, 128, 8);
        let mut nodes = reference_cluster();
        nodes[0].ram_bytes = gb(24.0);
        let p = plan(
            &model,
            &nodes,
            &PlanRequest {
                ctx: 8192,
                ..Default::default()
            },
        );
        let best = p.best().expect("fits");
        assert!(
            matches!(best.kind, PlanKind::MoeOffload { .. }),
            "{:#?}",
            p.plans
                .iter()
                .map(|p| (&p.kind, p.predicted_gen_tps))
                .collect::<Vec<_>>()
        );
        assert!(
            best.server_args("m.gguf", &[])
                .contains(&"--n-cpu-moe".to_string())
        );
    }

    #[test]
    fn inf_011_ties_go_to_fewer_nodes() {
        let model = ModelProfile::synthetic_dense(8.0, 4.0, 32, 4096, 8, 32);
        let mut a = NodeSpec::new("a", 4.0, 100.0);
        a.coordinator = true;
        let b = NodeSpec::new("b", 4.0, 100.0);
        let c = NodeSpec::new("c", 4.0, 100.0);
        let p = plan(
            &model,
            &[a, b, c],
            &PlanRequest {
                ctx: 4096,
                ..Default::default()
            },
        );
        assert_eq!(p.best().unwrap().node_count(), 2, "{:#?}", p.plans);
    }

    #[test]
    fn inf_004_inf_006_ineligible_nodes_are_explained() {
        let mut nodes = reference_cluster();
        nodes[1].on_battery = true;
        nodes[2].build_hash = "b1".into();
        nodes[3].thermal_critical = true;
        let p = plan(&dense_24b(), &nodes, &PlanRequest::default());
        assert_eq!(p.rejected.len(), 3);
        assert!(p.rejected[0].reason.contains("battery"));
        assert!(p.rejected[1].reason.contains("differs"));
        nodes[1].battery_allowed = true;
        let (ok, _) = eligibility(&nodes);
        assert!(ok.iter().any(|n| n.id == "rog-ally"));
    }

    #[test]
    fn inf_013_pinned_nodes_are_always_used() {
        let model = ModelProfile::synthetic_dense(3.0, 4.5, 28, 3072, 8, 24);
        let mut nodes = reference_cluster();
        nodes[2].pinned = true;
        let p = plan(&model, &nodes, &PlanRequest::default());
        for pl in &p.plans {
            assert!(pl.nodes.iter().any(|n| n.node == "macbook-air-m1"));
        }
    }

    #[test]
    fn inf_016_slow_links_warn() {
        let mut nodes = reference_cluster();
        for n in nodes.iter_mut().skip(1) {
            n.link_latency_s = 0.02; // congested Wi-Fi
        }
        let p = plan(
            &dense_24b(),
            &nodes,
            &PlanRequest {
                ctx: 8192,
                ..Default::default()
            },
        );
        let cluster = p
            .plans
            .iter()
            .find(|pl| pl.kind == PlanKind::Distributed)
            .unwrap();
        assert!(
            cluster.warnings.iter().any(|w| w.contains("Ethernet")),
            "{cluster:#?}"
        );
        // With links this slow, the planner falls back to one machine.
        assert_ne!(p.best().unwrap().kind, PlanKind::Distributed);
    }

    #[test]
    fn context_shrinks_before_giving_up() {
        let p = plan(
            &dense_24b(),
            &reference_cluster(),
            &PlanRequest {
                ctx: 131072,
                min_ctx: 4096,
                kv_type: Some(KvType::F16),
                ..Default::default()
            },
        );
        let best = p.best().unwrap();
        assert!(best.ctx < 131072);
        assert!(best.warnings.iter().any(|w| w.contains("context reduced")));
        let too_big = ModelProfile::synthetic_dense(70.0, 4.0, 80, 8192, 8, 64);
        assert!(
            plan(&too_big, &reference_cluster(), &PlanRequest::default())
                .plans
                .is_empty()
        );
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn inf_011_every_plan_fits_its_nodes(
            params in 1.0f64..40.0,
            bits in 2.5f64..8.0,
            layers in 8usize..64,
            vrams in proptest::collection::vec(0.5f64..12.0, 1..5),
            ctx in 1024u64..65536,
        ) {
            let model = ModelProfile::synthetic_dense(params, bits, layers, 4096, 8, 32);
            let nodes: Vec<NodeSpec> = vrams.iter().enumerate().map(|(i, v)| {
                let mut n = NodeSpec::new(&format!("n{i}"), *v, 50.0 + 30.0 * i as f64);
                n.coordinator = i == 0;
                n.ram_bytes = gb(8.0);
                n.link_latency_s = 0.001;
                n
            }).collect();
            let p = plan(&model, &nodes, &PlanRequest { ctx, min_ctx: 1024, ..Default::default() });
            for pl in &p.plans {
                let mut covered = 0;
                for a in &pl.nodes {
                    let node = nodes.iter().find(|n| n.id == a.node).unwrap();
                    prop_assert!(a.vram_bytes <= node.vram_bytes);
                    prop_assert!(a.ram_bytes <= node.ram_bytes);
                    if pl.kind == PlanKind::Distributed {
                        prop_assert_eq!(a.first_layer, covered);
                        covered += a.layers;
                    }
                }
                if pl.kind == PlanKind::Distributed {
                    prop_assert_eq!(covered, layers);
                }
                prop_assert!(pl.predicted_gen_tps.is_finite() && pl.predicted_gen_tps > 0.0);
            }
            // Ranked: no later plan is meaningfully faster than the first.
            if let Some(best) = p.best() {
                for pl in &p.plans {
                    prop_assert!(pl.predicted_gen_tps <= best.predicted_gen_tps * (1.0 + TIE_TOLERANCE) + 1e-9);
                }
            }
        }
    }
}
