// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! DeepSeek: the V3.2, V4, and V4.1 renderers, and the DeepSeek tool and
//! reasoning parsers.

use vllm_chat::ModelRegistry;

use self::reasoning::deepseek_r1::DeepSeekR1ReasoningParser;
use self::reasoning::deepseek_v3::DeepSeekV3ReasoningParser;
use self::renderer::deepseek_v4::DeepSeekV4ChatRenderer;
use self::renderer::deepseek_v32::DeepSeekV32ChatRenderer;
use self::renderer::deepseek_v41::DeepSeekV41ChatRenderer;
use self::tool::deepseek_dsml::{
    DeepSeekV4ToolParser, DeepSeekV32ToolParser, DeepSeekV41ToolParser,
};
use self::tool::deepseek_json::{DeepSeekV3ToolParser, DeepSeekV31ToolParser};

mod reasoning {
    pub(super) mod deepseek_r1;
    pub(super) mod deepseek_v3;
}
mod renderer {
    pub(super) mod deepseek_v32;
    pub(super) mod deepseek_v4;
    pub(super) mod deepseek_v41;
    mod encoding;
}
mod tool {
    pub(super) mod deepseek_dsml;
    pub(super) mod deepseek_json;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        .register::<DeepSeekV32ChatRenderer>("deepseek_v32")
        .auto_by_model_type("deepseek_v32", "deepseek_v32")
        .register::<DeepSeekV4ChatRenderer>("deepseek_v4")
        .auto_by_model_type("deepseek_v4", "deepseek_v4")
        .register::<DeepSeekV41ChatRenderer>("deepseek_v41")
        .auto_by_model_type("deepseek_v41", "deepseek_v41");
    registry
        .tool_parsers
        .register::<DeepSeekV3ToolParser>("deepseek_v3")
        .register::<DeepSeekV31ToolParser>("deepseek_v31")
        .register::<DeepSeekV32ToolParser>("deepseek_v32")
        .register::<DeepSeekV4ToolParser>("deepseek_v4")
        .register::<DeepSeekV41ToolParser>("deepseek_v41")
        .auto_by_model_id("deepseek-r1", "deepseek_v3")
        .auto_by_model_id("deepseek-v4.1", "deepseek_v41")
        .auto_by_model_id("deepseek-v4", "deepseek_v4")
        .auto_by_model_id("deepseek_v4", "deepseek_v4")
        .auto_by_model_id("deepseek-v3.2", "deepseek_v32")
        .auto_by_model_id("deepseek-v3.1", "deepseek_v31")
        .auto_by_model_id("deepseek-v3", "deepseek_v3");
    registry
        .reasoning_parsers
        .register::<DeepSeekR1ReasoningParser>("deepseek_r1")
        .register::<DeepSeekV3ReasoningParser>("deepseek_v3")
        // DeepSeek V4 and V4.1 use the same bare `<think>...</think>`
        // delimiters as V3.
        .register::<DeepSeekV3ReasoningParser>("deepseek_v4")
        .register::<DeepSeekV3ReasoningParser>("deepseek_v41")
        .auto_by_model_id("deepseek-r1", "deepseek_r1")
        .auto_by_model_id("deepseek-v4.1", "deepseek_v41")
        .auto_by_model_id("deepseek-v4", "deepseek_v4")
        .auto_by_model_id("deepseek_v4", "deepseek_v4")
        .auto_by_model_id("deepseek-v3", "deepseek_v3");
}
