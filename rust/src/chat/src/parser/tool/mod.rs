// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use trait_set::trait_set;

use vllm_tokenizer::DynTokenizer;

use vllm_parser::tool::{CreateToolParser, ToolParserContext};
pub use vllm_parser::tool::{
    DeepSeekV3ToolParser, DeepSeekV4ToolParser, DeepSeekV31ToolParser, DeepSeekV32ToolParser,
    DeepSeekV41ToolParser, Glm45MoeToolParser, Glm47MoeToolParser, Granite4ToolParser,
    HermesToolParser, Internlm2ToolParser, KimiK2ToolParser, Llama3JsonToolParser, MiMoToolParser,
    MinimaxM2ToolParser, MinimaxM3ToolParser, MistralToolParser, Qwen3CoderToolParser,
    Qwen3JsonToolParser, SeedOssToolParser, Step5ToolParser, ToolParser, ToolParserError,
};

use crate::parser::registered;
use crate::registry::Registry;
use crate::request::ChatTool;

/// Canonical public names for registered tool parsers.
pub mod names {
    pub const DEEPSEEK_V3: &str = "deepseek_v3";
    pub const DEEPSEEK_V31: &str = "deepseek_v31";
    pub const DEEPSEEK_V32: &str = "deepseek_v32";
    pub const DEEPSEEK_V4: &str = "deepseek_v4";
    pub const DEEPSEEK_V41: &str = "deepseek_v41";
    pub const GLM45: &str = "glm45";
    pub const GLM47: &str = "glm47";
    pub const GRANITE4: &str = "granite4";
    pub const HERMES: &str = "hermes";
    // Matches the Python CLI name `--tool-call-parser internlm`, which Python
    // also routes to `Internlm2ToolParser` despite the version-agnostic name.
    pub const INTERNLM: &str = "internlm";
    pub const KIMI_K2: &str = "kimi_k2";
    pub const LLAMA3_JSON: &str = "llama3_json";
    pub const LLAMA4_JSON: &str = "llama4_json";
    pub const MIMO: &str = "mimo";
    pub const MINIMAX_M2: &str = "minimax_m2";
    pub const MINIMAX_M3: &str = "minimax_m3";
    pub const MISTRAL: &str = "mistral";
    pub const QWEN3_CODER: &str = "qwen3_coder";
    // The `<tool_call>`-wrapped JSON format of Qwen2.5, QwQ and Qwen3.
    pub const QWEN3_JSON: &str = "qwen3_json";
    // An alias of `qwen3_coder` for the same XML format.
    pub const QWEN3_XML: &str = "qwen3_xml";
    // Qwen4 uses the `qwen3_coder` XML format.
    pub const QWEN4: &str = "qwen4";
    pub const SEED_OSS: &str = "seed_oss";
    pub const STEP5: &str = "step5";
}

trait_set! {
    /// Constructor of one registered tool parser implementation.
    pub trait CreateToolParserFn =
        Fn(ToolParserContext<'_>) -> vllm_parser::tool::Result<Box<dyn ToolParser>>
            + Send
            + Sync
            + 'static;
}

/// A shared [`CreateToolParserFn`], as a registry stores it.
pub type ToolParserCreator = Arc<dyn CreateToolParserFn>;

/// Registry and model matcher for tool parsers.
pub type ToolParserRegistry = Registry<ToolParserCreator>;

/// Register the built-in tool parsers and their model-ID mappings.
pub(crate) fn register_builtin(registry: &mut ToolParserRegistry) {
    registry
        .register::<DeepSeekV3ToolParser>(names::DEEPSEEK_V3)
        .register::<DeepSeekV31ToolParser>(names::DEEPSEEK_V31)
        .register::<DeepSeekV32ToolParser>(names::DEEPSEEK_V32)
        .register::<DeepSeekV4ToolParser>(names::DEEPSEEK_V4)
        .register::<DeepSeekV41ToolParser>(names::DEEPSEEK_V41)
        .register::<Glm45MoeToolParser>(names::GLM45)
        .register::<Glm47MoeToolParser>(names::GLM47)
        .register::<Granite4ToolParser>(names::GRANITE4)
        .register::<HermesToolParser>(names::HERMES)
        .register::<Internlm2ToolParser>(names::INTERNLM)
        .register::<KimiK2ToolParser>(names::KIMI_K2)
        .register::<Llama3JsonToolParser>(names::LLAMA3_JSON)
        .register::<Llama3JsonToolParser>(names::LLAMA4_JSON)
        .register::<MiMoToolParser>(names::MIMO)
        .register::<MinimaxM2ToolParser>(names::MINIMAX_M2)
        .register::<MinimaxM3ToolParser>(names::MINIMAX_M3)
        .register_creator(names::MISTRAL, MistralToolParser::create)
        .register::<Qwen3CoderToolParser>(names::QWEN3_CODER)
        .register::<Qwen3CoderToolParser>(names::QWEN3_XML)
        .register::<Qwen3CoderToolParser>(names::QWEN4)
        .register::<Qwen3JsonToolParser>(names::QWEN3_JSON)
        .register::<Step5ToolParser>(names::STEP5)
        .register::<SeedOssToolParser>(names::SEED_OSS);

    registry
        .auto_by_model_id("mistral-", names::MISTRAL)
        .auto_by_model_id("mixtral-", names::MISTRAL)
        .auto_by_model_id("mimo-v2", names::MIMO)
        // Qwen4 MoE checkpoints are `Qwen4-*`; Qwen4Exp ones are `Qwen3.x-*`.
        .auto_by_model_id("qwen4", names::QWEN4)
        .auto_by_model_id("qwen3-coder", names::QWEN3_CODER)
        .auto_by_model_id("qwen3.5", names::QWEN3_CODER)
        .auto_by_model_id("qwq", names::QWEN3_JSON)
        .auto_by_model_id("qwen2.5", names::QWEN3_JSON)
        .auto_by_model_id("qwen3", names::QWEN3_JSON)
        .auto_by_model_id("hermes", names::HERMES)
        // Narrow to `internlm2` substring so it matches `internlm2-chat-7b`
        // and `internlm2_5-7b-chat` but NOT `internlm-chat-7b` (InternLM v1,
        // routes to Llama), `internlm3-*` (also Llama-architecture per
        // vllm/model_executor/models/registry.py:146), or `Intern-S1` /
        // `Intern-S1-Pro` (separate intern-s1 parser, see PR #40115).
        .auto_by_model_id("internlm2", names::INTERNLM)
        .auto_by_model_id("llama-4", names::LLAMA4_JSON)
        .auto_by_model_id("llama-3.2", names::LLAMA3_JSON)
        .auto_by_model_id("llama-3.1", names::LLAMA3_JSON)
        .auto_by_model_id("deepseek-r1", names::DEEPSEEK_V3)
        .auto_by_model_id("deepseek-v4.1", names::DEEPSEEK_V41)
        .auto_by_model_id("deepseek-v4", names::DEEPSEEK_V4)
        .auto_by_model_id("deepseek_v4", names::DEEPSEEK_V4)
        .auto_by_model_id("deepseek-v3.2", names::DEEPSEEK_V32)
        .auto_by_model_id("deepseek-v3.1", names::DEEPSEEK_V31)
        .auto_by_model_id("deepseek-v3", names::DEEPSEEK_V3)
        .auto_by_model_id("glm-5", names::GLM47)
        .auto_by_model_id("glm-4.7", names::GLM47)
        .auto_by_model_id("glm-4.6", names::GLM45)
        .auto_by_model_id("glm-4.5", names::GLM45)
        .auto_by_model_id("granite-4", names::GRANITE4)
        .auto_by_model_id("kimi-k2", names::KIMI_K2)
        .auto_by_model_id("minimax-m3", names::MINIMAX_M3)
        .auto_by_model_id("mm-m3", names::MINIMAX_M3)
        .auto_by_model_id("minimax", names::MINIMAX_M2)
        .auto_by_model_id("mm-m2", names::MINIMAX_M2)
        .auto_by_model_id("step-5", names::STEP5)
        .auto_by_model_id("step5", names::STEP5)
        .auto_by_model_id("seed-oss", names::SEED_OSS)
        .auto_by_model_id("seedoss", names::SEED_OSS);
}

impl ToolParserRegistry {
    /// Register one parser type by its [`CreateToolParser`] constructor.
    pub fn register<T: CreateToolParser>(&mut self, name: &str) -> &mut Self {
        self.register_creator(name, |ctx| {
            Ok(Box::new(T::create(ctx)?) as Box<dyn ToolParser>)
        })
    }

    /// Register a constructor closure, for a parser built with captured
    /// configuration or of a type chosen at construction.
    pub fn register_creator(&mut self, name: &str, creator: impl CreateToolParserFn) -> &mut Self {
        self.insert(name, Arc::new(creator))
    }

    /// Construct a parser from an exact name.
    pub fn create(
        &self,
        name: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ToolParser>> {
        create(name, registered(self, "tool", name)?, tools, tokenizer)
    }

    /// Resolve a parser from model ID and then construct it.
    pub fn create_for_model(
        &self,
        model_id: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
    ) -> crate::Result<Box<dyn ToolParser>> {
        let name = self.resolve_auto(None, model_id).ok_or_else(|| {
            crate::Error::ParserUnavailableForModel {
                kind: "tool",
                model_id: model_id.to_string(),
            }
        })?;
        self.create(name, tools, tokenizer)
    }
}

/// Build a tool parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &ToolParserCreator,
    tools: &[ChatTool],
    tokenizer: DynTokenizer,
) -> crate::Result<Box<dyn ToolParser>> {
    creator.as_ref()(ToolParserContext { tools, tokenizer }).map_err(|error| {
        crate::Error::ParserInitialization {
            kind: "tool",
            name: name.to_string(),
            error: error.into(),
        }
    })
}

#[cfg(test)]
mod tests;
