// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Tool parser registration and selection boundary for `vllm-chat`.

use std::sync::Arc;

use trait_set::trait_set;

use vllm_tokenizer::DynTokenizer;

use vllm_parser::tool::{CreateToolParser, ToolParserContext};
pub use vllm_parser::tool::{ToolParser, ToolParserError};

use crate::parser::registered;
use crate::registry::Registry;
use crate::request::ChatTool;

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
