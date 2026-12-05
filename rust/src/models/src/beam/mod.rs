// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Beam: the `beam` unified parser.

use vllm_chat::ModelRegistry;

use self::unified::beam::BeamUnifiedParser;

mod unified {
    pub(super) mod beam;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .unified_parsers
        // Beam checkpoints: `hf` with Beam's tool-call grammar, built from the
        // model's template the same way.
        // Opt-in only: no model patterns map to it. `hf` itself is part of the
        // generic frontend, registered by `ModelRegistry::new`.
        .register::<BeamUnifiedParser>("beam");
}
