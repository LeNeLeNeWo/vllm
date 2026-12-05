// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! MiniMax M2 and M3: the tool and reasoning parsers.

use vllm_chat::ModelRegistry;
use vllm_parser::reasoning::{MiniMaxM2ReasoningParser, MiniMaxM3ReasoningParser};
use vllm_parser::tool::{MinimaxM2ToolParser, MinimaxM3ToolParser};

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .tool_parsers
        .register::<MinimaxM2ToolParser>("minimax_m2")
        .register::<MinimaxM3ToolParser>("minimax_m3")
        .auto_by_model_id("minimax-m3", "minimax_m3")
        .auto_by_model_id("mm-m3", "minimax_m3")
        .auto_by_model_id("minimax", "minimax_m2")
        .auto_by_model_id("mm-m2", "minimax_m2");
    registry
        .reasoning_parsers
        .register::<MiniMaxM2ReasoningParser>("minimax_m2")
        .register::<MiniMaxM3ReasoningParser>("minimax_m3")
        .auto_by_model_id("minimax-m3", "minimax_m3")
        .auto_by_model_id("mm-m3", "minimax_m3")
        .auto_by_model_id("minimax", "minimax_m2")
        .auto_by_model_id("mm-m2", "minimax_m2");
}
