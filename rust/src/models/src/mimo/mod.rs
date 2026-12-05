// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! MiMo: the `mimo` tool and reasoning parsers.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::MiMoReasoningParser;

use self::tool::mimo::MiMoToolParser;

mod tool {
    pub(super) mod mimo;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register::<MiMoToolParser>("mimo")
        .auto_by_model_id("mimo-v2", "mimo");
    registry
        .reasoning_parsers
        .register::<MiMoReasoningParser>("mimo")
        .auto_by_model_id("mimo-v2", "mimo");
}
