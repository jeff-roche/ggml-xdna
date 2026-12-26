use crate::{native_prefill, sys};
use std::ffi::{CStr, OsStr};
use std::sync::atomic::{AtomicBool, Ordering};

/// Tracks whether the most recent `ggml_cgraph` inspected by `should_bypass`
/// contains routed MoE ops (`GGML_OP_MUL_MAT_ID`) so WP-25 Gate G25D can apply
/// the calibrated `M >= 128` default token threshold on MoE graphs.
static LAST_GRAPH_IS_MOE: AtomicBool = AtomicBool::new(false);

pub(crate) fn last_graph_is_moe() -> bool {
    LAST_GRAPH_IS_MOE.load(Ordering::Relaxed)
}

/// Minimum total eligible 2D dense/shared weight elements required for an MoE
/// model to auto-admit into XDNA 2 subspace offload (`GGML_XDNA_BYPASS_MOE=auto`).
/// Set to `1.2B` so hybrid-linear MoEs like `Qwen4-35B-A3B` (~1.49B–2.3B 2D dense)
/// and `Mistral 5 Nano` (~3.8B–4.8B 2D dense) auto-admit while small pure-routed
/// MoEs (`OLMoE-1B-7B` ~0.5B 2D dense) cleanly auto-bypass with 0 GiB PRIME.
pub(crate) const DEFAULT_MIN_MOE_DENSE_ELEMS: u64 = 1_200_000_000;

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Strict non-dense weight name exclusions shared by MoE routing and prefill admission.
pub(crate) fn is_excluded_weight_name(name: &[u8]) -> bool {
    if name.is_empty() {
        return false;
    }
    contains_bytes(name, b"token_embd")
        || contains_bytes(name, b"_embd")
        || contains_bytes(name, b"ple_")
        || contains_bytes(name, b"_exps")
        || contains_bytes(name, b"ffn_gate_inp")
        || contains_bytes(name, b"indexer")
        || name.starts_with(b"v.")
        || name.starts_with(b"mm.")
        || name == b"output.weight"
        || name == b"output"
}

fn is_eligible_2d_dense_quant(t: sys::ggml_type) -> bool {
    matches!(
        t,
        sys::ggml_type_GGML_TYPE_Q4_K
            | sys::ggml_type_GGML_TYPE_Q8_0
            | sys::ggml_type_GGML_TYPE_Q2_K
            | sys::ggml_type_GGML_TYPE_Q4_0
            | sys::ggml_type_GGML_TYPE_MXFP4
    )
}

fn eligible_2d_dense_elems(
    tensor: &sys::ggml_tensor,
    min_weight_elems: u64,
    min_weight_k: u64,
    n_align: u64,
) -> u64 {
    if tensor.op != sys::ggml_op_GGML_OP_NONE
        || !tensor.view_src.is_null()
        || tensor.ne[2] != 1
        || tensor.ne[3] != 1
    {
        return 0;
    }
    let k = tensor.ne[0];
    let n = tensor.ne[1];
    if k <= 0
        || n < 512
        || (k as u64) < min_weight_k
        || k % 64 != 0
        || !(n as u64).is_multiple_of(n_align)
    {
        return 0;
    }
    let name = unsafe { CStr::from_ptr(tensor.name.as_ptr()) }.to_bytes();
    if is_excluded_weight_name(name) || !is_eligible_2d_dense_quant(tensor.type_) {
        return 0;
    }
    let elems = (k as u64).saturating_mul(n as u64);
    if elems < min_weight_elems {
        0
    } else {
        elems
    }
}

fn is_loop_control_tensor(tensor: &sys::ggml_tensor) -> bool {
    if tensor.op != sys::ggml_op_GGML_OP_NONE || !tensor.view_src.is_null() {
        return false;
    }
    let name = unsafe { CStr::from_ptr(tensor.name.as_ptr()) }.to_bytes();
    contains_bytes(name, b".loop_")
}

#[allow(clippy::too_many_arguments)]
fn should_bypass_with_policy<'a>(
    setting: Option<&OsStr>,
    force: bool,
    min_moe_dense_elems: u64,
    min_weight_elems: u64,
    min_weight_k: u64,
    n_align: u64,
    active_catalog: bool,
    tensors: impl Iterator<Item = &'a sys::ggml_tensor>,
) -> bool {
    if setting == Some(OsStr::new("0")) {
        return false;
    }
    let force_bypass = setting == Some(OsStr::new("1"));
    let mut has_mul_mat_id = false;
    let mut has_moe_weight = false;
    let mut has_loop_tensors = false;
    let mut eligible_dense_elems: u64 = 0;

    for tensor in tensors {
        if tensor.op == sys::ggml_op_GGML_OP_MUL_MAT_ID {
            has_mul_mat_id = true;
        } else if is_moe_weight_tensor(tensor) {
            has_moe_weight = true;
        } else {
            if is_loop_control_tensor(tensor) {
                has_loop_tensors = true;
            }
            eligible_dense_elems = eligible_dense_elems.saturating_add(eligible_2d_dense_elems(
                tensor,
                min_weight_elems,
                min_weight_k,
                n_align,
            ));
        }
    }

    if !has_mul_mat_id && !has_moe_weight {
        return false;
    }
    if force_bypass {
        return true;
    }
    if has_mul_mat_id {
        // Graph-level coexistence: admit MUL_MAT_ID graphs whenever a catalog
        // was leased for this model's 2D dense subspace; bypass otherwise.
        return !active_catalog;
    }
    if force {
        return false;
    }
    // Looped architectures (e.g. inkling2_loop: layers 6..17 looped 3x) execute 2x
    // effective dense applications per stored physical weight.
    let effective_dense_elems = if has_loop_tensors {
        eligible_dense_elems.saturating_mul(2)
    } else {
        eligible_dense_elems
    };
    effective_dense_elems < min_moe_dense_elems
}

fn is_moe_weight_tensor(tensor: &sys::ggml_tensor) -> bool {
    if tensor.op != sys::ggml_op_GGML_OP_NONE || !tensor.view_src.is_null() {
        return false;
    }
    let name = unsafe { CStr::from_ptr(tensor.name.as_ptr()) }.to_bytes();
    // The router can stay on Vulkan even when expert weights are on the CPU.
    name.ends_with(b".ffn_gate_inp.weight") || (tensor.ne[2] > 1 && name.ends_with(b"_exps.weight"))
}

pub(crate) unsafe extern "C" fn bypass(
    tensors: *const *const sys::ggml_tensor,
    count: usize,
) -> bool {
    if tensors.is_null() || count == 0 {
        return false;
    }
    let tensors = std::slice::from_raw_parts(tensors, count);
    let setting = std::env::var_os("GGML_XDNA_BYPASS_MOE");
    let force = std::env::var("GGML_XDNA_FORCE").as_deref() == Ok("1");
    let min_moe_dense_elems = std::env::var("GGML_XDNA_MIN_MOE_DENSE_ELEMS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_MIN_MOE_DENSE_ELEMS);
    let min_weight_elems = native_prefill::min_weight_elems();
    let min_weight_k = native_prefill::min_weight_k();
    let n_align = native_prefill::weight_n_align();
    let active_catalog = native_prefill::has_active_catalog();
    // Only update graph-level MoE tracking when inspecting graph compute nodes
    // (weight allocation calls pass only GGML_OP_NONE leaf tensors).
    if tensors
        .iter()
        .filter_map(|t| t.as_ref())
        .any(|t| t.op != sys::ggml_op_GGML_OP_NONE)
    {
        let has_mul_mat_id = tensors
            .iter()
            .filter_map(|t| t.as_ref())
            .any(|t| t.op == sys::ggml_op_GGML_OP_MUL_MAT_ID);
        LAST_GRAPH_IS_MOE.store(has_mul_mat_id, Ordering::Relaxed);
    }
    should_bypass_with_policy(
        setting.as_deref(),
        force,
        min_moe_dense_elems,
        min_weight_elems,
        min_weight_k,
        n_align,
        active_catalog,
        tensors.iter().filter_map(|t| t.as_ref()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weight(name: &str, ne: [i64; 4], ty: sys::ggml_type) -> sys::ggml_tensor {
        let mut tensor = sys::ggml_tensor {
            ne,
            type_: ty,
            ..Default::default()
        };
        for (dst, src) in tensor.name.iter_mut().zip(name.bytes()) {
            *dst = src as _;
        }
        tensor
    }

    #[test]
    fn small_routed_moe_auto_bypasses_and_honors_explicit_overrides() {
        // OLMoE-1B-7B profile: ~0.5B 2D dense elements (< 1.2B floor).
        let mut tensors = Vec::new();
        for l in 0..16 {
            for proj in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                tensors.push(weight(
                    &format!("blk.{l}.{proj}.weight"),
                    [2048, 2048, 1, 1],
                    sys::ggml_type_GGML_TYPE_Q4_K,
                ));
            }
            tensors.push(weight(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                [2048, 64, 1, 1],
                sys::ggml_type_GGML_TYPE_F32,
            ));
            tensors.push(weight(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                [2048, 1024, 64, 1],
                sys::ggml_type_GGML_TYPE_Q4_K,
            ));
        }
        // auto (None / "auto") bypasses OLMoE
        assert!(should_bypass_with_policy(
            None,
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            tensors.iter()
        ));
        assert!(should_bypass_with_policy(
            Some(OsStr::new("auto")),
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            tensors.iter()
        ));
        // GGML_XDNA_BYPASS_MOE=1 forces bypass
        assert!(should_bypass_with_policy(
            Some(OsStr::new("1")),
            true,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            true,
            tensors.iter()
        ));
        // GGML_XDNA_BYPASS_MOE=0 or GGML_XDNA_FORCE=1 overrides floor
        assert!(!should_bypass_with_policy(
            Some(OsStr::new("0")),
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            tensors.iter()
        ));
        assert!(!should_bypass_with_policy(
            None,
            true,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            tensors.iter()
        ));
    }

    #[test]
    fn qwen4_and_mistral5_nano_auto_admit_while_excluding_routers_indexers_and_ple() {
        // Qwen4-35B-A3B profile: ~1.49B Q8_0 2D dense + shared experts.
        let mut qwen4 = vec![
            weight(
                "token_embd.weight",
                [2048, 248320, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ),
            weight(
                "per_layer_token_embd.weight",
                [2048, 1024000, 1, 1],
                sys::ggml_type_GGML_TYPE_Q4_K,
            ),
            weight(
                "output.weight",
                [2048, 248320, 1, 1],
                sys::ggml_type_GGML_TYPE_Q6_K,
            ),
        ];
        for l in 0..30 {
            qwen4.push(weight(
                &format!("blk.{l}.attn_qkv_gate.weight"),
                [2048, 12288, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            qwen4.push(weight(
                &format!("blk.{l}.ssm_out.weight"),
                [4096, 2048, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
        }
        for l in 30..40 {
            qwen4.push(weight(
                &format!("blk.{l}.attn_q.weight"),
                [2048, 8192, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            qwen4.push(weight(
                &format!("blk.{l}.attn_output.weight"),
                [4096, 2048, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            for kv in ["attn_k", "attn_v"] {
                qwen4.push(weight(
                    &format!("blk.{l}.{kv}.weight"),
                    [2048, 512, 1, 1],
                    sys::ggml_type_GGML_TYPE_Q8_0,
                ));
            }
        }
        for l in 0..40 {
            for name in ["ffn_gate_shexp", "ffn_up_shexp"] {
                qwen4.push(weight(
                    &format!("blk.{l}.{name}.weight"),
                    [2048, 512, 1, 1],
                    sys::ggml_type_GGML_TYPE_Q8_0,
                ));
            }
            qwen4.push(weight(
                &format!("blk.{l}.ffn_down_shexp.weight"),
                [512, 2048, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            qwen4.push(weight(
                &format!("blk.{l}.ffn_gate_exps.weight"),
                [2048, 512, 256, 1],
                sys::ggml_type_GGML_TYPE_Q4_K,
            ));
        }
        assert!(!should_bypass_with_policy(
            None,
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            qwen4.iter()
        ));

        // Mistral 5 Nano profile: router (3072x512) and indexer (3072x512 Q8_0) must be excluded.
        let router = weight(
            "blk.3.ffn_gate_inp.weight",
            [3072, 512, 1, 1],
            sys::ggml_type_GGML_TYPE_Q8_0,
        );
        let indexer = weight(
            "blk.3.indexer.attn_q_b.weight",
            [3072, 512, 1, 1],
            sys::ggml_type_GGML_TYPE_Q8_0,
        );
        let vision = weight(
            "v.blk.0.attn_q.weight",
            [1024, 1024, 1, 1],
            sys::ggml_type_GGML_TYPE_Q8_0,
        );
        let mm = weight(
            "mm.0.weight",
            [3072, 3072, 1, 1],
            sys::ggml_type_GGML_TYPE_Q8_0,
        );
        let ple = weight(
            "blk.0.ple_proj.weight",
            [2048, 2048, 1, 1],
            sys::ggml_type_GGML_TYPE_Q8_0,
        );
        assert_eq!(eligible_2d_dense_elems(&router, 1_048_576, 1024, 256), 0);
        assert_eq!(eligible_2d_dense_elems(&indexer, 1_048_576, 1024, 256), 0);
        assert_eq!(eligible_2d_dense_elems(&vision, 1_048_576, 1024, 256), 0);
        assert_eq!(eligible_2d_dense_elems(&mm, 1_048_576, 1024, 256), 0);
        assert_eq!(eligible_2d_dense_elems(&ple, 1_048_576, 1024, 256), 0);

        let shexp = weight(
            "blk.3.ffn_up_shexp.weight",
            [3072, 4096, 1, 1],
            sys::ggml_type_GGML_TYPE_Q8_0,
        );
        assert_eq!(
            eligible_2d_dense_elems(&shexp, 1_048_576, 1024, 256),
            3072 * 4096
        );
    }

    #[test]
    fn inkling2_looped_moe_auto_admits_with_n_align_256() {
        let mut tensors = Vec::new();
        for l in 0..24 {
            tensors.push(weight(
                &format!("blk.{l}.attn_q.weight"),
                [2304, 3072, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            tensors.push(weight(
                &format!("blk.{l}.attn_gate.weight"),
                [2304, 3072, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            tensors.push(weight(
                &format!("blk.{l}.attn_k.weight"),
                [2304, 1024, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            tensors.push(weight(
                &format!("blk.{l}.attn_v.weight"),
                [2304, 1024, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            tensors.push(weight(
                &format!("blk.{l}.attn_output.weight"),
                [3072, 2304, 1, 1],
                sys::ggml_type_GGML_TYPE_Q8_0,
            ));
            tensors.push(weight(
                &format!("blk.{l}.ffn_gate_inp.weight"),
                [2304, 128, 1, 1],
                sys::ggml_type_GGML_TYPE_F32,
            ));
            tensors.push(weight(
                &format!("blk.{l}.ffn_gate_up_exps.weight"),
                [2304, 2304, 128, 1],
                sys::ggml_type_GGML_TYPE_Q4_K,
            ));
            if (6..18).contains(&l) {
                tensors.push(weight(
                    &format!("blk.{l}.loop_q_ctrl_gain.weight"),
                    [64, 2304, 1, 1],
                    sys::ggml_type_GGML_TYPE_F32,
                ));
            }
        }
        // With n_align=256 and 2x looped effective count (1.246B >= 1.2B), Inkling-2-Mini auto-admits.
        assert!(!should_bypass_with_policy(
            None,
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            tensors.iter()
        ));
    }

    #[test]
    fn dense_weights_and_batched_tensors_do_not_enable_bypass() {
        let dense = [
            weight(
                "blk.0.ffn_gate.weight",
                [4096, 14336, 1, 1],
                sys::ggml_type_GGML_TYPE_Q4_K,
            ),
            weight(
                "blk.0.attn_q.weight",
                [4096, 4096, 1, 1],
                sys::ggml_type_GGML_TYPE_Q4_K,
            ),
            weight(
                "blk.0.ssm_conv1d.weight",
                [4, 128, 16, 1],
                sys::ggml_type_GGML_TYPE_F32,
            ),
        ];
        assert!(!should_bypass_with_policy(
            None,
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            dense.iter()
        ));
        assert!(!should_bypass_with_policy(
            Some(OsStr::new("1")),
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            dense.iter()
        ));
    }

    #[test]
    fn indexed_graph_coexists_only_with_active_catalog_unless_forced() {
        let mut indexed = weight("", [2048, 8, 512, 1], sys::ggml_type_GGML_TYPE_F32);
        indexed.op = sys::ggml_op_GGML_OP_MUL_MAT_ID;
        // Without an active catalog, MUL_MAT_ID graph bypasses in auto mode
        assert!(should_bypass_with_policy(
            None,
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            [&indexed].into_iter()
        ));
        // With an active catalog, MUL_MAT_ID graph coexists in auto mode
        assert!(!should_bypass_with_policy(
            None,
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            true,
            [&indexed].into_iter()
        ));
        // Explicit "1" always bypasses; explicit "0" never bypasses
        assert!(should_bypass_with_policy(
            Some(OsStr::new("1")),
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            true,
            [&indexed].into_iter()
        ));
        assert!(!should_bypass_with_policy(
            Some(OsStr::new("0")),
            false,
            DEFAULT_MIN_MOE_DENSE_ELEMS,
            1_048_576,
            1024,
            256,
            false,
            [&indexed].into_iter()
        ));
    }
}
