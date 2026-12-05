// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Reasoning parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use trait_set::trait_set;

pub use vllm_parser::reasoning::{
    CohereCmdReasoningParser, DeepSeekR1ReasoningParser, DeepSeekV3ReasoningParser,
    DeepSeekV4ReasoningParser, DeepSeekV41ReasoningParser, Glm45ReasoningParser,
    Glm47ReasoningParser, KimiK2ReasoningParser, KimiReasoningParser, MiMoReasoningParser,
    MiniMaxM2ReasoningParser, MiniMaxM3ReasoningParser, MistralReasoningParser,
    NemotronV3ReasoningParser, Qwen3ReasoningParser, ReasoningDelta, ReasoningError,
    ReasoningParser, SeedOssReasoningParser, Step3ReasoningParser, Step3p5ReasoningParser,
};
use vllm_parser::reasoning::{CreateReasoningParser, ReasoningParserContext};
use vllm_tokenizer::DynTokenizer;

use crate::parser::registered;
use crate::registry::Registry;

/// Canonical public names for registered reasoning parsers.
pub mod names {
    pub const COHERE_CMD: &str = "cohere_cmd";
    pub const DEEPSEEK_R1: &str = "deepseek_r1";
    pub const DEEPSEEK_V3: &str = "deepseek_v3";
    pub const DEEPSEEK_V4: &str = "deepseek_v4";
    pub const DEEPSEEK_V41: &str = "deepseek_v41";
    pub const GLM45: &str = "glm45";
    pub const GLM47: &str = "glm47";
    pub const KIMI: &str = "kimi";
    pub const KIMI_K2: &str = "kimi_k2";
    pub const MIMO: &str = "mimo";
    pub const MINIMAX_M2: &str = "minimax_m2";
    pub const MINIMAX_M3: &str = "minimax_m3";
    pub const MISTRAL: &str = "mistral";
    pub const NEMOTRON_V3: &str = "nemotron_v3";
    pub const QWEN3: &str = "qwen3";
    pub const QWEN4: &str = "qwen4";
    pub const SEED_OSS: &str = "seed_oss";
    pub const STEP3: &str = "step3";
    pub const STEP3P5: &str = "step3p5";
    pub const STEP5: &str = "step5";
}

trait_set! {
    /// Constructor of one registered reasoning parser implementation.
    pub trait CreateReasoningParserFn =
        Fn(ReasoningParserContext) -> vllm_parser::reasoning::Result<Box<dyn ReasoningParser>>
            + Send
            + Sync
            + 'static;
}

/// A shared [`CreateReasoningParserFn`], as a registry stores it.
pub type ReasoningParserCreator = Arc<dyn CreateReasoningParserFn>;

/// Registry and model matcher for reasoning parsers.
pub type ReasoningParserRegistry = Registry<ReasoningParserCreator>;

/// Register the built-in reasoning parsers and their model-ID mappings.
pub(crate) fn register_builtin(registry: &mut ReasoningParserRegistry) {
    registry
        .register::<CohereCmdReasoningParser>(names::COHERE_CMD)
        .register::<DeepSeekR1ReasoningParser>(names::DEEPSEEK_R1)
        .register::<DeepSeekV3ReasoningParser>(names::DEEPSEEK_V3)
        .register::<DeepSeekV4ReasoningParser>(names::DEEPSEEK_V4)
        .register::<DeepSeekV41ReasoningParser>(names::DEEPSEEK_V41)
        .register::<Glm45ReasoningParser>(names::GLM45)
        .register::<Glm47ReasoningParser>(names::GLM47)
        .register::<KimiReasoningParser>(names::KIMI)
        .register::<KimiK2ReasoningParser>(names::KIMI_K2)
        .register::<MiMoReasoningParser>(names::MIMO)
        .register::<MiniMaxM2ReasoningParser>(names::MINIMAX_M2)
        .register::<MiniMaxM3ReasoningParser>(names::MINIMAX_M3)
        .register::<MistralReasoningParser>(names::MISTRAL)
        .register::<NemotronV3ReasoningParser>(names::NEMOTRON_V3)
        .register::<Qwen3ReasoningParser>(names::QWEN3)
        .register::<DeepSeekV3ReasoningParser>(names::QWEN4)
        .register::<SeedOssReasoningParser>(names::SEED_OSS)
        .register::<Step3ReasoningParser>(names::STEP3)
        .register::<Step3p5ReasoningParser>(names::STEP3P5)
        .register::<DeepSeekV3ReasoningParser>(names::STEP5);

    registry
        .auto_by_model_id("deepseek-r1", names::DEEPSEEK_R1)
        .auto_by_model_id("deepseek-v4.1", names::DEEPSEEK_V41)
        .auto_by_model_id("deepseek-v4", names::DEEPSEEK_V4)
        .auto_by_model_id("deepseek_v4", names::DEEPSEEK_V4)
        .auto_by_model_id("deepseek-v3", names::DEEPSEEK_V3)
        .auto_by_model_id("qwq", names::DEEPSEEK_R1)
        .auto_by_model_id("mimo-v2", names::MIMO)
        // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
        .auto_by_model_id("qwen4", names::QWEN4)
        .auto_by_model_id("qwen3", names::QWEN3)
        .auto_by_model_id("glm-5", names::GLM47)
        .auto_by_model_id("glm-4.7", names::GLM47)
        .auto_by_model_id("glm-4.6", names::GLM45)
        .auto_by_model_id("glm-4.5", names::GLM45)
        .auto_by_model_id("kimi-k2", names::KIMI_K2)
        .auto_by_model_id("kimi", names::KIMI)
        // step3p5 patterns must precede `step3`: substring matching would
        // otherwise route step3p5 IDs to step3.
        .auto_by_model_id("step-3p5", names::STEP3P5)
        .auto_by_model_id("step3p5", names::STEP3P5)
        .auto_by_model_id("step-3.5", names::STEP3P5)
        .auto_by_model_id("step3", names::STEP3)
        .auto_by_model_id("step-5", names::STEP5)
        .auto_by_model_id("step5", names::STEP5)
        .auto_by_model_id("seed-oss", names::SEED_OSS)
        .auto_by_model_id("seedoss", names::SEED_OSS)
        .auto_by_model_id("minimax-m3", names::MINIMAX_M3)
        .auto_by_model_id("mm-m3", names::MINIMAX_M3)
        .auto_by_model_id("minimax", names::MINIMAX_M2)
        .auto_by_model_id("mm-m2", names::MINIMAX_M2)
        .auto_by_model_id("cohere", names::COHERE_CMD)
        .auto_by_model_id("command", names::COHERE_CMD)
        .auto_by_model_id("nano", names::NEMOTRON_V3)
        .auto_by_model_id("nemotron", names::NEMOTRON_V3);
}

impl ReasoningParserRegistry {
    /// Register one parser type by its [`CreateReasoningParser`] constructor.
    pub fn register<T: CreateReasoningParser>(&mut self, name: &str) -> &mut Self {
        self.register_creator(name, |ctx| {
            Ok(Box::new(T::create(ctx)?) as Box<dyn ReasoningParser>)
        })
    }

    /// Register a constructor closure, for a parser built with captured
    /// configuration.
    pub fn register_creator(
        &mut self,
        name: &str,
        creator: impl CreateReasoningParserFn,
    ) -> &mut Self {
        self.insert(name, Arc::new(creator))
    }

    /// Construct a parser from an exact name.
    pub fn create(
        &self,
        name: &str,
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ReasoningParser>> {
        create(name, registered(self, "reasoning", name)?, tokenizer)
    }
}

/// Build a reasoning parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &ReasoningParserCreator,
    tokenizer: DynTokenizer,
) -> crate::Result<Box<dyn ReasoningParser>> {
    creator.as_ref()(ReasoningParserContext { tokenizer }).map_err(|error| {
        crate::Error::ParserInitialization {
            kind: "reasoning",
            name: name.to_string(),
            error: error.into(),
        }
    })
}

#[cfg(test)]
mod tests;
