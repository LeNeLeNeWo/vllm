// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Kimi: the K3 renderer, the `kimi_k3` unified parser, the K2 tool and
//! reasoning parsers, and the Kimi tiktoken pattern.

use vllm_chat::ModelRegistry;

use self::reasoning::kimi::KimiReasoningParser;
use self::reasoning::kimi_k2::KimiK2ReasoningParser;
use self::renderer::{KIMI_K31_MODEL_TYPE, KimiK3ChatRenderer};
use self::tool::kimi_k2::KimiK2ToolParser;
use self::unified::kimi_k3::KimiK3UnifiedParser;

mod reasoning {
    pub(super) mod kimi;
    pub(super) mod kimi_k2;
}
mod renderer;
mod tool {
    pub(super) mod kimi_k2;
}
mod unified {
    pub(super) mod kimi_k3;
}

/// Kimi BPE pattern from `moonshotai/Kimi-K2-Instruct/tokenization_kimi.py`.
pub(crate) const KIMI_BPE_PATTERN: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(crate) fn register(registry: &mut ModelRegistry) {
    // Kimi; `deepseek_v3` is the model type of a third-party Kimi repackaging.
    for model_type in [
        "kimi",
        "kimi_k2",
        "kimi_k25",
        "kimi_k3",
        "kimi_k31",
        "deepseek_v3",
    ] {
        registry.tokenizer.set_tiktoken_pattern(model_type, KIMI_BPE_PATTERN);
    }
    registry
        .renderers
        .register::<KimiK3ChatRenderer>("kimi_k3")
        .auto_by_model_type("kimi_k3", "kimi_k3")
        .auto_by_model_type(KIMI_K31_MODEL_TYPE, "kimi_k3");
    registry
        .tool_parsers
        .register::<KimiK2ToolParser>("kimi_k2")
        .auto_by_model_id("kimi-k2", "kimi_k2");
    registry
        .reasoning_parsers
        .register::<KimiReasoningParser>("kimi")
        .register::<KimiK2ReasoningParser>("kimi_k2")
        .auto_by_model_id("kimi-k2", "kimi_k2")
        .auto_by_model_id("kimi", "kimi");
    registry
        .unified_parsers
        .register::<KimiK3UnifiedParser>("kimi_k3")
        .auto_by_model_id("kimi-k3", "kimi_k3")
        .auto_by_model_id("kimi_k3", "kimi_k3");
    // Checkpoints that reuse another family's `llm-multimodal` spec unchanged.
    // The target spec still sees this model's own metadata.
    registry
        .multimodal
        // Kimi K3.1 ships K3's vision tower and preprocessing unchanged.
        .alias_model_type("kimi_k31", "kimi_k3");
}
