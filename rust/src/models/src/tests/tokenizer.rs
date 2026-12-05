// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use vllm_tokenizer::CL100K_BASE_PATTERN;

use crate::kimi::KIMI_BPE_PATTERN;
use crate::qwen::QWEN_BPE_PATTERN;

#[test]
fn builtin_tiktoken_patterns() {
    let registry = crate::test_utils::registry().tokenizer;
    for model_type in ["kimi_k25", "kimi_k3", "kimi_k31", "deepseek_v3"] {
        assert_eq!(
            registry.tiktoken_pattern(Some(model_type)),
            KIMI_BPE_PATTERN,
            "{model_type}"
        );
    }
    assert_eq!(
        registry.tiktoken_pattern(Some("qwen4_moe")),
        QWEN_BPE_PATTERN
    );
    assert_eq!(registry.tiktoken_pattern(Some("gpt2")), CL100K_BASE_PATTERN);
}
