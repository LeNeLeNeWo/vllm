// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::convert::Infallible;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

use serde_json::Value;
use serde_with::{DeserializeFromStr, SerializeDisplay};
use trait_set::trait_set;
use vllm_text::tokenizer::DynTokenizer;

use super::{
    ChatRenderer, DeepSeekV4ChatRenderer, DeepSeekV32ChatRenderer, DeepSeekV41ChatRenderer,
    DynChatRenderer, ErgoChatRenderer, Glm5NextChatRenderer, HarmonyChatRenderer,
    InklingChatRenderer, KimiK3ChatRenderer, Qwen4ChatRenderer,
};
use crate::error::{Error, Result};
use crate::registry::{ModelRegistry, Registry};

/// `--tokenizer-mode`: `auto`, or a renderer name (`hf` is the built-in Jinja
/// renderer).
#[derive(Debug, Clone, PartialEq, Eq, Default, DeserializeFromStr, SerializeDisplay)]
pub enum RendererSelection {
    /// Use model-based auto-detection.
    #[default]
    Auto,
    /// Force one renderer by name.
    Explicit(String),
}

impl RendererSelection {
    pub const AUTO_LITERAL: &str = "auto";
    /// The built-in Hugging Face chat-template renderer, which is not a
    /// registry entry.
    pub const HF_LITERAL: &str = "hf";
}

impl FromStr for RendererSelection {
    type Err = Infallible;

    /// Renderer names are matched case-insensitively.
    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        Ok(if value.eq_ignore_ascii_case(Self::AUTO_LITERAL) {
            Self::Auto
        } else {
            Self::Explicit(value.to_ascii_lowercase())
        })
    }
}

impl fmt::Display for RendererSelection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str(Self::AUTO_LITERAL),
            Self::Explicit(name) => f.write_str(name),
        }
    }
}

impl ModelRegistry {
    /// Validate an explicit renderer name without loading the model.
    pub fn validate_renderer_selection(&self, renderer: &RendererSelection) -> Result<()> {
        self.renderers.resolve(renderer, "", "").map(|_| ())
    }
}

/// Canonical public names for registered renderers.
pub mod names {
    pub const DEEPSEEK_V32: &str = "deepseek_v32";
    pub const DEEPSEEK_V4: &str = "deepseek_v4";
    pub const DEEPSEEK_V41: &str = "deepseek_v41";
    pub const ERGO: &str = "ergo";
    pub const GLM5_NEXT: &str = "glm5_next";
    pub const HARMONY: &str = "harmony";
    pub const INKLING: &str = "inkling";
    pub const KIMI_K3: &str = "kimi_k3";
    pub const QWEN4: &str = "qwen4";
}

/// Model facts a renderer is built from. Passed by value: one renderer is
/// built per model load, so it takes ownership instead of cloning.
pub struct RendererContext<'a> {
    /// The checkpoint's config `model_type`, empty when it has none.
    pub model_type: &'a str,
    pub tokenizer: DynTokenizer,
    pub default_chat_template_kwargs: HashMap<String, Value>,
}

/// Construction of a registered renderer. Separate from [`ChatRenderer`],
/// whose unregistered implementations (the tokenizerless backend, test
/// renderers) could not provide a meaningful `create`.
pub trait CreateChatRenderer: ChatRenderer + Sized + 'static {
    fn create(ctx: RendererContext<'_>) -> Result<Self>;
}

trait_set! {
    /// Constructor of one registered renderer.
    pub trait CreateChatRendererFn =
        Fn(RendererContext<'_>) -> Result<DynChatRenderer> + Send + Sync + 'static;
}

/// A shared [`CreateChatRendererFn`], as a registry stores it.
pub type RendererCreator = Arc<dyn CreateChatRendererFn>;

/// Registry and model matcher for renderers.
pub type RendererRegistry = Registry<RendererCreator>;

impl RendererRegistry {
    /// Register one renderer type by its [`CreateChatRenderer`] constructor.
    pub fn register<T: CreateChatRenderer>(&mut self, name: &str) -> &mut Self {
        self.register_creator(name, |ctx| Ok(Arc::new(T::create(ctx)?) as DynChatRenderer))
    }

    /// Register a constructor closure, for a renderer built with captured
    /// configuration.
    pub fn register_creator(
        &mut self,
        name: &str,
        creator: impl CreateChatRendererFn,
    ) -> &mut Self {
        self.insert(name, Arc::new(creator))
    }

    /// The renderer `selection` names for the model, with its canonical name,
    /// or `None` for the built-in HF renderer.
    pub fn resolve(
        &self,
        selection: &RendererSelection,
        model_type: &str,
        model_id: &str,
    ) -> Result<Option<(&str, &RendererCreator)>> {
        let name = match selection {
            RendererSelection::Auto => match self.resolve_auto(Some(model_type), model_id) {
                Some(name) => name,
                None => return Ok(None),
            },
            RendererSelection::Explicit(name) if name == RendererSelection::HF_LITERAL => {
                return Ok(None);
            }
            RendererSelection::Explicit(name) => name,
        };
        match self.get_named(name) {
            Some(entry) => Ok(Some(entry)),
            None => {
                let mut available_names = vec![
                    RendererSelection::AUTO_LITERAL.to_string(),
                    RendererSelection::HF_LITERAL.to_string(),
                ];
                available_names.extend(self.list());
                Err(Error::RendererUnavailableByName {
                    name: name.to_string(),
                    available_names,
                })
            }
        }
    }
}

/// Register the built-in renderers and their `model_type` mappings.
pub(crate) fn register_builtin(registry: &mut RendererRegistry) {
    registry
        .register::<DeepSeekV32ChatRenderer>(names::DEEPSEEK_V32)
        .auto_by_model_type("deepseek_v32", names::DEEPSEEK_V32)
        .register::<DeepSeekV4ChatRenderer>(names::DEEPSEEK_V4)
        .auto_by_model_type("deepseek_v4", names::DEEPSEEK_V4)
        .register::<DeepSeekV41ChatRenderer>(names::DEEPSEEK_V41)
        .auto_by_model_type("deepseek_v41", names::DEEPSEEK_V41)
        .register::<HarmonyChatRenderer>(names::HARMONY)
        .auto_by_model_type("gpt_oss", names::HARMONY)
        .register::<InklingChatRenderer>(names::INKLING)
        .auto_by_model_type("inkling_mm_model", names::INKLING)
        .auto_by_model_type(super::inkling::INKLING2_MODEL_TYPE, names::INKLING)
        .auto_by_model_type(super::inkling::INKLING2_LOOP_MODEL_TYPE, names::INKLING)
        .register::<KimiK3ChatRenderer>(names::KIMI_K3)
        .auto_by_model_type("kimi_k3", names::KIMI_K3)
        .auto_by_model_type(super::kimi_k3::KIMI_K31_MODEL_TYPE, names::KIMI_K3)
        // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
        // templates differ, so only its multimodal `glm5_next` maps here.
        .register::<Glm5NextChatRenderer>(names::GLM5_NEXT)
        .auto_by_model_type(super::glm5_next::GLM5_NEXT_MODEL_TYPE, names::GLM5_NEXT)
        .register::<Qwen4ChatRenderer>(names::QWEN4)
        .auto_by_model_type("qwen4_moe", names::QWEN4)
        .register::<ErgoChatRenderer>(names::ERGO)
        .auto_by_model_type("ergo", names::ERGO);
}

#[cfg(test)]
mod tests {
    use thiserror_ext::AsReport as _;

    use super::{RendererRegistry, RendererSelection, register_builtin};
    use crate::registry::test_registry;

    fn builtin() -> RendererRegistry {
        let mut registry = RendererRegistry::default();
        register_builtin(&mut registry);
        registry
    }

    fn resolved_name(registry: &RendererRegistry, selection: &str, model_type: &str) -> String {
        let selection = selection.parse().unwrap();
        match registry.resolve(&selection, model_type, "test-model").unwrap() {
            Some((name, _)) => name.to_string(),
            None => RendererSelection::HF_LITERAL.to_string(),
        }
    }

    #[test]
    fn renderer_selection_display_round_trips() {
        for selection in [
            RendererSelection::Auto,
            RendererSelection::Explicit("hf".to_string()),
            RendererSelection::Explicit("test_renderer".to_string()),
        ] {
            assert_eq!(
                selection.to_string().parse::<RendererSelection>().unwrap(),
                selection
            );
        }
        assert_eq!(
            "AUTO".parse::<RendererSelection>().unwrap(),
            RendererSelection::Auto
        );
        assert_eq!(
            "Test_Renderer".parse::<RendererSelection>().unwrap(),
            RendererSelection::Explicit("test_renderer".to_string())
        );
    }

    #[test]
    fn auto_resolves_by_model_type_and_falls_back_to_hf() {
        let registry = test_registry().renderers;
        assert_eq!(
            resolved_name(&registry, "auto", "test_model_type"),
            "test_renderer"
        );
        assert_eq!(resolved_name(&registry, "auto", "other"), "hf");
        assert_eq!(resolved_name(&registry, "hf", "test_model_type"), "hf");
        assert_eq!(
            resolved_name(&registry, "test_renderer", "other"),
            "test_renderer"
        );
    }

    #[test]
    fn auto_resolves_glm5_next_from_model_type_only() {
        // GLM-5.3 shares `glm_moe_dsa` with GLM-5 through GLM-5.2, whose
        // templates differ, so it needs an explicit `glm5_next`.
        assert_eq!(resolved_name(&builtin(), "auto", "glm5_next"), "glm5_next");
        assert_eq!(resolved_name(&builtin(), "auto", "glm_moe_dsa"), "hf");
    }

    #[test]
    fn auto_resolves_looped_inkling2_to_inkling() {
        assert_eq!(
            resolved_name(&builtin(), "auto", "inkling2_loop"),
            "inkling"
        );
    }

    #[test]
    fn auto_resolves_ergo_from_model_type() {
        assert_eq!(resolved_name(&builtin(), "auto", "ergo"), "ergo");
    }

    #[test]
    fn renderer_selection_expected_error_message() {
        let error = test_registry()
            .validate_renderer_selection(&"unknown".parse().unwrap())
            .unwrap_err();
        expect_test::expect![
            "unknown renderer `unknown` (expected one of: auto, hf, test_renderer)"
        ]
        .assert_eq(&error.to_report_string());
    }
}
