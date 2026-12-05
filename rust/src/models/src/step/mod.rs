// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Step: the Step3, Step3.5, and Step5 reasoning parsers, the `step5` tool
//! parser, and the Step3-VL multimodal spec.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::{
    DeepSeekV3ReasoningParser, Step3ReasoningParser, Step3p5ReasoningParser,
};

use self::tool::step5::Step5ToolParser;

mod multimodal {
    pub(super) mod step3_vl;
    #[cfg(test)]
    mod tests;
}
mod tool {
    pub(super) mod step5;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register::<Step5ToolParser>("step5")
        .auto_by_model_id("step-5", "step5")
        .auto_by_model_id("step5", "step5");
    registry
        .reasoning_parsers
        .register::<Step3ReasoningParser>("step3")
        .register::<Step3p5ReasoningParser>("step3p5")
        .register::<DeepSeekV3ReasoningParser>("step5")
        // step3p5 patterns must precede `step3`: substring matching would
        // otherwise route step3p5 IDs to step3.
        .auto_by_model_id("step-3p5", "step3p5")
        .auto_by_model_id("step3p5", "step3p5")
        .auto_by_model_id("step-3.5", "step3p5")
        .auto_by_model_id("step3", "step3")
        .auto_by_model_id("step-5", "step5")
        .auto_by_model_id("step5", "step5");
    registry.multimodal.register(&multimodal::step3_vl::Step3VLVisionSpec); // Step3-VL, Step5-VL
}
