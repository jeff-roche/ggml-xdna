use crate::sys;
use std::ffi::{CStr, OsStr};

fn should_bypass<'a>(
    setting: Option<&OsStr>,
    tensors: impl Iterator<Item = &'a sys::ggml_tensor>,
) -> bool {
    setting != Some(OsStr::new("0")) && tensors.into_iter().any(is_moe_tensor)
}

fn is_moe_tensor(tensor: &sys::ggml_tensor) -> bool {
    if tensor.op == sys::ggml_op_GGML_OP_MUL_MAT_ID {
        return true;
    }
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
    should_bypass(
        setting.as_deref(),
        tensors.iter().filter_map(|t| t.as_ref()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(name: &str, ne: [i64; 4]) -> sys::ggml_tensor {
        let mut tensor = sys::ggml_tensor {
            ne,
            ..Default::default()
        };
        for (dst, src) in tensor.name.iter_mut().zip(name.bytes()) {
            *dst = src as _;
        }
        tensor
    }

    #[test]
    fn expert_and_router_weights_enable_bypass_unless_opted_out() {
        let attention = tensor("blk.0.attn_q.weight", [2048, 2048, 1, 1]);
        let experts = tensor("blk.0.ffn_gate_up_exps.weight", [2048, 1536, 64, 1]);
        let router = tensor("blk.0.ffn_gate_inp.weight", [2048, 64, 1, 1]);
        for moe in [&experts, &router] {
            assert!(should_bypass(None, [&attention, moe].into_iter()));
            assert!(should_bypass(
                Some(OsStr::new("1")),
                [&attention, moe].into_iter()
            ));
            assert!(!should_bypass(
                Some(OsStr::new("0")),
                [&attention, moe].into_iter()
            ));
        }
    }

    #[test]
    fn dense_weights_and_batched_tensors_do_not_enable_bypass() {
        let dense = [
            tensor("blk.0.ffn_gate.weight", [4096, 14336, 1, 1]),
            tensor("blk.0.attn_q.weight", [4096, 4096, 1, 1]),
            tensor("blk.0.ssm_conv1d.weight", [4, 128, 16, 1]),
        ];
        assert!(!should_bypass(None, dense.iter()));
        assert!(!should_bypass(Some(OsStr::new("1")), dense.iter()));
    }

    #[test]
    fn indexed_graph_enables_safety_net_without_weight_metadata() {
        let mut indexed = tensor("", [2048, 8, 512, 1]);
        indexed.op = sys::ggml_op_GGML_OP_MUL_MAT_ID;
        assert!(should_bypass(None, [&indexed].into_iter()));
        assert!(!should_bypass(
            Some(OsStr::new("0")),
            [&indexed].into_iter()
        ));
    }
}
