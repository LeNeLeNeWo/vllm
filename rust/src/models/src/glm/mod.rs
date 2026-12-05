// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! GLM: the GLM-5.3 renderer, and the GLM-4.5 and GLM-4.7 tool and reasoning
//! parsers.

use vllm_chat::ModelRegistry;

use self::reasoning::glm45::Glm45ReasoningParser;
use self::reasoning::glm47::Glm47ReasoningParser;
use self::renderer::{GLM5_NEXT_MODEL_TYPE, Glm5NextChatRenderer};
use self::tool::glm_xml::{Glm45MoeToolParser, Glm47MoeToolParser};

mod reasoning {
    pub(super) mod glm45;
    pub(super) mod glm47;
}
mod renderer;
mod tool {
    pub(super) mod glm_xml;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
        // templates differ, so only its multimodal `glm5_next` maps here.
        .register::<Glm5NextChatRenderer>("glm5_next")
        .auto_by_model_type(GLM5_NEXT_MODEL_TYPE, "glm5_next");
    registry
        .tool_parsers
        .register::<Glm45MoeToolParser>("glm45")
        .register::<Glm47MoeToolParser>("glm47")
        .auto_by_model_id("glm-5", "glm47")
        .auto_by_model_id("glm-4.7", "glm47")
        .auto_by_model_id("glm-4.6", "glm45")
        .auto_by_model_id("glm-4.5", "glm45");
    registry
        .reasoning_parsers
        .register::<Glm45ReasoningParser>("glm45")
        .register::<Glm47ReasoningParser>("glm47")
        .auto_by_model_id("glm-5", "glm47")
        .auto_by_model_id("glm-4.7", "glm47")
        .auto_by_model_id("glm-4.6", "glm45")
        .auto_by_model_id("glm-4.5", "glm45");
}
