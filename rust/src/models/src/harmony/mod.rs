// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Harmony (gpt-oss): the `harmony` renderer and the `openai_gptoss`
//! unified parser.

use vllm_chat::ModelRegistry;

use self::renderer::HarmonyChatRenderer;
use self::unified::harmony::HarmonyUnifiedParser;

mod renderer;
mod unified {
    pub(super) mod harmony;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .renderers
        .register::<HarmonyChatRenderer>("harmony")
        .auto_by_model_type("gpt_oss", "harmony");
    registry
        .unified_parsers
        // Harmony (gpt-oss), under Python's reasoning parser name.
        .register::<HarmonyUnifiedParser>("openai_gptoss")
        // Python's gpt-oss tool parser name.
        .alias("openai", "openai_gptoss")
        .auto_by_model_id("gpt-oss", "openai_gptoss");
}
