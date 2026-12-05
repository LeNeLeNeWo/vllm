// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! InternLM2: the `internlm` tool parser.

use vllm_chat::ModelRegistry;

use self::tool::internlm2::Internlm2ToolParser;

mod tool {
    pub(super) mod internlm2;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        // Matches the Python CLI name `--tool-call-parser internlm`, which Python
        // also routes to `Internlm2ToolParser` despite the version-agnostic name.
        .register::<Internlm2ToolParser>("internlm")
        // Narrow to `internlm2` substring so it matches `internlm2-chat-7b`
        // and `internlm2_5-7b-chat` but NOT `internlm-chat-7b` (InternLM v1,
        // routes to Llama), `internlm3-*` (also Llama-architecture per
        // vllm/model_executor/models/registry.py:146), or `Intern-S1` /
        // `Intern-S1-Pro` (separate intern-s1 parser, see PR #40115).
        .auto_by_model_id("internlm2", "internlm");
}
