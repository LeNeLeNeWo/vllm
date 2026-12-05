// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HY: the HY3 and HY4 unified parsers and the HY4-VL multimodal spec.

use vllm_chat::ModelRegistry;

use self::unified::hy::{HyV3UnifiedParser, HyV4UnifiedParser};

mod multimodal {
    pub(super) mod hy_v4_vl;
    #[cfg(test)]
    mod tests;
}
mod reasoning {
    pub(super) mod hy;
}
mod tool {
    pub(super) mod hy;
}
mod unified {
    pub(super) mod hy;
}

pub(crate) fn register(registry: &mut ModelRegistry) {
    registry
        .unified_parsers
        .register::<HyV3UnifiedParser>("hy_v3")
        .register::<HyV4UnifiedParser>("hy_v4")
        .auto_by_model_id("hy3", "hy_v3")
        .auto_by_model_id("hy4", "hy_v4");
    registry.multimodal.register(&multimodal::hy_v4_vl::Hy4VLSpec); // HY4-VL (image + video)
}
