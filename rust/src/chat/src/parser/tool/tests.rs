// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;

use vllm_parser::tool::{CreateToolParser, Result, ToolParserContext, ToolParserOutput};
use vllm_tokenizer::test_utils::TestTokenizer;
use vllm_tokenizer::{DecodedText, DynTokenizer};

use super::{ToolParser, ToolParserRegistry};
use crate::Error;

fn tokenizer() -> DynTokenizer {
    Arc::new(TestTokenizer::new())
}

struct FakeToolParser;

impl CreateToolParser for FakeToolParser {
    fn create(_ctx: ToolParserContext<'_>) -> Result<Self> {
        Ok(Self)
    }
}

impl ToolParser for FakeToolParser {
    fn preserve_special_tokens(&self) -> bool {
        true
    }

    fn parse_into(&mut self, _chunk: DecodedText, _output: &mut ToolParserOutput) -> Result<()> {
        Ok(())
    }

    fn finish(&mut self) -> Result<ToolParserOutput> {
        Ok(ToolParserOutput::default())
    }

    fn reset(&mut self) -> String {
        String::new()
    }
}

#[test]
fn default_factory_starts_empty() {
    let factory = ToolParserRegistry::default();
    assert!(factory.list().is_empty());
}

#[test]
fn factory_contains_and_creates_registered_parsers() {
    let mut factory = ToolParserRegistry::default();
    factory.register::<FakeToolParser>("fake");

    assert!(factory.contains("fake"));
    assert!(factory.list().contains(&"fake".to_string()));
    factory.create("fake", &[], tokenizer()).unwrap();
}

#[test]
fn factory_rejects_unknown_parser_names() {
    let factory = ToolParserRegistry::default();
    let error = match factory.create("missing", &[], tokenizer()) {
        Ok(_) => panic!("expected parser lookup to fail"),
        Err(error) => error,
    };
    assert!(matches!(error, Error::ParserUnavailableByName { .. }));
}

#[test]
fn factory_rejects_unknown_models() {
    let factory = ToolParserRegistry::default();
    let error = match factory.create_for_model("definitely-unknown-model", &[], tokenizer()) {
        Ok(_) => panic!("expected model lookup to fail"),
        Err(error) => error,
    };
    assert!(matches!(error, Error::ParserUnavailableForModel { .. }));
}

#[test]
fn factory_creates_registered_parser_for_model() {
    let mut factory = ToolParserRegistry::default();
    factory
        .register::<FakeToolParser>("fake")
        .auto_by_model_id("fake-model", "fake");

    factory.create_for_model("my-fake-model-v1", &[], tokenizer()).unwrap();
}
