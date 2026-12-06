// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;

use crate::tiktoken::CL100K_BASE_PATTERN;

/// Model-specific tokenizer facts that checkpoint files do not carry.
#[derive(Debug, Clone, Default)]
pub struct TokenizerRegistry {
    /// BPE split regex for bare `*.tiktoken` files, by config `model_type`.
    tiktoken_patterns: HashMap<String, String>,
    /// Every model type whose pattern was set again, replacing the earlier
    /// one, in registration order.
    duplicate_tiktoken_patterns: Vec<String>,
}

impl TokenizerRegistry {
    /// Split a bare `*.tiktoken` file of a model whose config `model_type` is
    /// `model_type` with `pattern`.
    pub fn set_tiktoken_pattern(&mut self, model_type: &str, pattern: &str) -> &mut Self {
        let previous = self.tiktoken_patterns.insert(model_type.to_string(), pattern.to_string());
        if previous.is_some() {
            self.duplicate_tiktoken_patterns.push(model_type.to_string());
        }
        self
    }

    /// The registered patterns by model type, in no particular order.
    pub fn tiktoken_patterns(&self) -> impl Iterator<Item = (&str, &str)> {
        (self.tiktoken_patterns.iter())
            .map(|(model_type, pattern)| (model_type.as_str(), pattern.as_str()))
    }

    /// Every model type whose pattern was set more than once, for the model
    /// registry's validation.
    pub fn duplicate_tiktoken_patterns(&self) -> impl Iterator<Item = &str> {
        self.duplicate_tiktoken_patterns.iter().map(String::as_str)
    }

    /// The pattern registered for `model_type`, or `cl100k_base`'s.
    pub fn tiktoken_pattern(&self, model_type: Option<&str>) -> &str {
        model_type
            .and_then(|model_type| self.tiktoken_patterns.get(model_type))
            .map_or(CL100K_BASE_PATTERN, String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::TokenizerRegistry;
    use crate::tiktoken::CL100K_BASE_PATTERN;

    #[test]
    fn tiktoken_pattern_falls_back_to_cl100k_base() {
        let mut registry = TokenizerRegistry::default();
        registry.set_tiktoken_pattern("test_model_type", "test-pattern");

        assert_eq!(
            registry.tiktoken_pattern(Some("test_model_type")),
            "test-pattern"
        );
        assert_eq!(
            registry.tiktoken_pattern(Some("other_model_type")),
            CL100K_BASE_PATTERN
        );
        assert_eq!(registry.tiktoken_pattern(None), CL100K_BASE_PATTERN);
    }
}
