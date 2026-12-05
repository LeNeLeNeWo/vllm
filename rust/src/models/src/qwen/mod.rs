// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Qwen: the Qwen4 renderer, the Qwen tool and reasoning parsers, the Qwen
//! tiktoken pattern, and the multimodal entries of the Qwen-VL lineage.

use vllm_chat::ModelRegistry;
use vllm_chat::multimodal::MmModality;

use self::reasoning::qwen3::Qwen3ReasoningParser;
use self::reasoning::qwen4::Qwen4ReasoningParser;
use self::renderer::Qwen4ChatRenderer;
use self::tool::qwen::Qwen3JsonToolParser;

// The Qwen Coder XML tool format, exported to the families that adopt it with
// their own markers (MiMo, Seed-OSS, Step 5).
pub(crate) use self::tool::qwen_coder::{Qwen3CoderToolParser, QwenCoderConfig};

mod reasoning {
    pub(super) mod qwen3;
    pub(super) mod qwen4;
}
mod renderer;
mod tool {
    pub(super) mod qwen;
    pub(super) mod qwen_coder;
}

/// Qwen BPE pattern from the checkpoint's `pretokenize_regex`.
pub(crate) const QWEN_BPE_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry.tokenizer.set_tiktoken_pattern("qwen4_moe", QWEN_BPE_PATTERN);
    registry
        .renderers
        .register::<Qwen4ChatRenderer>("qwen4")
        .auto_by_model_type("qwen4_moe", "qwen4");
    registry
        .tool_parsers
        .register::<Qwen3CoderToolParser>("qwen3_coder")
        // An alias of `qwen3_coder` for the same XML format.
        .register::<Qwen3CoderToolParser>("qwen3_xml")
        // Qwen4 uses the `qwen3_coder` XML format.
        .register::<Qwen3CoderToolParser>("qwen4")
        // The `<tool_call>`-wrapped JSON format of Qwen2.5, QwQ and Qwen3.
        .register::<Qwen3JsonToolParser>("qwen3_json")
        // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
        .auto_by_model_id("qwen4", "qwen4")
        .auto_by_model_id("qwen3-coder", "qwen3_coder")
        .auto_by_model_id("qwen3.5", "qwen3_coder")
        .auto_by_model_id("qwq", "qwen3_json")
        .auto_by_model_id("qwen2.5", "qwen3_json")
        .auto_by_model_id("qwen3", "qwen3_json");
    registry
        .reasoning_parsers
        .register::<Qwen3ReasoningParser>("qwen3")
        .register::<Qwen4ReasoningParser>("qwen4")
        // QwQ uses DeepSeek-R1's format, under the `deepseek` family's name.
        .auto_by_model_id("qwq", "deepseek_r1")
        // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
        .auto_by_model_id("qwen4", "qwen4")
        .auto_by_model_id("qwen3", "qwen3");
    // Checkpoints that reuse another family's `llm-multimodal` spec unchanged.
    // The target spec still sees this model's own metadata.
    registry
        .multimodal
        // Qwen4 MoE ships Qwen4Exp's vision tower and preprocessing unchanged.
        .alias_model_type("qwen4_moe", "qwen4_exp");
    // Python's `Qwen3VLProcessingInfo` and the subclasses served by the
    // `qwen3_vl` spec.
    for model_type in [
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "qwen4_moe",
    ] {
        registry.multimodal.set_default_item_limit(model_type, MmModality::Video, 32);
    }
}
