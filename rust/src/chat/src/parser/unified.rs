// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Unified parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use trait_set::trait_set;

use vllm_parser::unified::{CreateUnifiedParser, UnifiedParserContext};
pub use vllm_parser::unified::{HfTemplateError, HfUnifiedParser, ResponseTemplate, UnifiedParser};
use vllm_tokenizer::DynTokenizer;

use crate::parser::registered;
use crate::registry::Registry;
use crate::request::ChatTool;

/// Canonical public names for registered unified parsers.
pub mod names {
    /// Executes the checkpoint's Hugging Face `response_template`.
    pub const HF: &str = "hf";
}

trait_set! {
    /// Constructor of one registered unified parser implementation, given the
    /// model's `response_template` or why it is unavailable.
    pub trait CreateUnifiedParserFn =
        Fn(UnifiedParserContext<'_>) -> vllm_parser::unified::Result<Box<dyn UnifiedParser>>
            + Send
            + Sync
            + 'static;
}

/// A shared [`CreateUnifiedParserFn`], as a registry stores it.
pub type UnifiedParserCreator = Arc<dyn CreateUnifiedParserFn>;

/// Registry and model matcher for unified parsers.
pub type UnifiedParserRegistry = Registry<UnifiedParserCreator>;

impl UnifiedParserRegistry {
    /// Register one parser type by its [`CreateUnifiedParser`] constructor.
    pub fn register<T: CreateUnifiedParser>(&mut self, name: &str) -> &mut Self {
        self.register_creator(name, |ctx| {
            Ok(Box::new(T::create(ctx)?) as Box<dyn UnifiedParser>)
        })
    }

    /// Register a constructor closure, for a parser built with captured
    /// configuration.
    pub fn register_creator(
        &mut self,
        name: &str,
        creator: impl CreateUnifiedParserFn,
    ) -> &mut Self {
        self.insert(name, Arc::new(creator))
    }

    /// Construct a parser from an exact name, given the model's
    /// `response_template` or why it is unavailable.
    pub fn create(
        &self,
        name: &str,
        tools: &[ChatTool],
        tokenizer: DynTokenizer,
        response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
    ) -> crate::Result<Box<dyn UnifiedParser>> {
        create(
            name,
            registered(self, "unified", name)?,
            tools,
            tokenizer,
            response_template,
        )
    }
}

/// Build a unified parser with the creator resolved for `name`.
pub(crate) fn create(
    name: &str,
    creator: &UnifiedParserCreator,
    tools: &[ChatTool],
    tokenizer: DynTokenizer,
    response_template: &std::result::Result<Arc<ResponseTemplate>, HfTemplateError>,
) -> crate::Result<Box<dyn UnifiedParser>> {
    creator.as_ref()(UnifiedParserContext {
        tools,
        tokenizer,
        response_template,
    })
    .map_err(|error| crate::Error::ParserInitialization {
        kind: "unified",
        name: name.to_string(),
        error: error.into(),
    })
}
