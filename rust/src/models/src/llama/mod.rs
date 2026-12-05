// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Llama 3 and 4: the JSON tool parsers.

use vllm_chat::ModelRegistry;

use self::tool::llama::Llama3JsonToolParser;

mod tool {
    pub(super) mod llama;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register::<Llama3JsonToolParser>("llama3_json")
        .register::<Llama3JsonToolParser>("llama4_json")
        .auto_by_model_id("llama-4", "llama4_json")
        .auto_by_model_id("llama-3.2", "llama3_json")
        .auto_by_model_id("llama-3.1", "llama3_json");
}
