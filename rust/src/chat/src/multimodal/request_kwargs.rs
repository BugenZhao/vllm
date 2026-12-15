// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Model-specific rules for request `mm_processor_kwargs`: which processors
//! honor the per-request pixel bounds, and the Qwen-VL size aliases completed
//! before the merge. `llm-multimodal` does not expose which keys a processor
//! reads, so these mirror the pinned processors.

use std::collections::HashMap;

use llm_multimodal::{Modality, PreProcessorConfig};
use serde_json::Value;

/// Whether the processor of an image or video lane honors request pixel
/// bounds (`min_pixels`, `max_pixels` and the `size` edges they alias): the
/// Qwen-VL processors, except
/// - a Qwen3-VL video lane that falls back to an image-only processor config,
///   whose processor keeps its default video bounds;
/// - a lane with resizing disabled (`do_resize: false`), whose processor still
///   plans the grid by the bounds and then fails on the unresized image, where
///   HF keeps the image's own grid.
pub(super) fn honors_pixel_bounds(
    spec_name: &str,
    modality: Modality,
    config: &PreProcessorConfig,
) -> bool {
    let image_only_video = modality == Modality::Video
        && spec_name == "qwen3_vl"
        && (config.image_processor_type.as_deref())
            .map(str::to_ascii_lowercase)
            .is_some_and(|kind| kind.contains("imageprocessor") && !kind.contains("video"));
    completes_size_aliases(spec_name) && !image_only_video && config.do_resize != Some(false)
}

/// Whether request kwargs for a spec get the Qwen-VL size aliases completed,
/// as Python does for `Qwen2VLProcessingInfo` and its subclasses.
pub(super) fn completes_size_aliases(spec_name: &str) -> bool {
    matches!(spec_name, "qwen_vl" | "qwen3_vl")
}

/// Complete the equivalent Qwen-VL size controls (`size.shortest_edge` and
/// `min_pixels`, `size.longest_edge` and `max_pixels`) in request kwargs before
/// they are merged, like Python's
/// `Qwen2VLProcessingInfo._complete_mm_processor_size_aliases`: a request that
/// sets one form then overrides both forms in the server config. Each of the
/// flat kwargs, `images_kwargs` and `videos_kwargs` is completed on its own.
pub(super) fn complete_size_aliases(kwargs: &HashMap<String, Value>) -> HashMap<String, Value> {
    fn complete(kwargs: &mut serde_json::Map<String, Value>) {
        let mut size = match kwargs.get("size") {
            None | Some(Value::Null) => serde_json::Map::new(),
            Some(Value::Object(size)) => size.clone(),
            Some(_) => return,
        };
        for (edge_key, pixel_key) in [
            ("shortest_edge", "min_pixels"),
            ("longest_edge", "max_pixels"),
        ] {
            match kwargs.get(pixel_key) {
                None => {
                    if let Some(edge) = size.get(edge_key).filter(|edge| !edge.is_null()) {
                        kwargs.insert(pixel_key.to_owned(), edge.clone());
                    }
                }
                // HF reads a `null` pixel bound as no override.
                Some(Value::Null) => {}
                Some(pixels) => {
                    if !size.contains_key(edge_key) {
                        size.insert(edge_key.to_owned(), pixels.clone());
                        kwargs.insert("size".to_owned(), Value::Object(size.clone()));
                    }
                }
            }
        }
    }
    let mut flat = kwargs.iter().map(|(key, value)| (key.clone(), value.clone())).collect();
    complete(&mut flat);
    for scope in ["images_kwargs", "videos_kwargs"] {
        if let Some(Value::Object(scoped)) = flat.get_mut(scope) {
            complete(scoped);
        }
    }
    flat.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn pixel_bounds_are_honored_by_resizing_qwen_vl_lanes() {
        let config = |kind: Option<&str>, do_resize| PreProcessorConfig {
            image_processor_type: kind.map(str::to_owned),
            do_resize,
            ..Default::default()
        };
        let image_only = config(Some("Qwen2VLImageProcessorFast"), None);
        assert!(honors_pixel_bounds(
            "qwen_vl",
            Modality::Image,
            &config(None, None)
        ));
        assert!(honors_pixel_bounds(
            "qwen3_vl",
            Modality::Video,
            &config(None, Some(true))
        ));
        assert!(honors_pixel_bounds(
            "qwen3_vl",
            Modality::Image,
            &image_only
        ));
        assert!(honors_pixel_bounds("qwen_vl", Modality::Video, &image_only));
        assert!(!honors_pixel_bounds(
            "qwen3_vl",
            Modality::Video,
            &image_only
        ));
        assert!(!honors_pixel_bounds(
            "qwen3_vl",
            Modality::Image,
            &config(None, Some(false))
        ));
        assert!(!honors_pixel_bounds(
            "qwen3_omni",
            Modality::Image,
            &config(None, None)
        ));
    }

    /// Python's `test_complete_mm_processor_size_aliases` cases.
    #[test]
    fn qwen_vl_size_aliases_complete_like_python() {
        let cases = [
            (
                json!({"size": {"shortest_edge": 64}}),
                json!({"size": {"shortest_edge": 64}, "min_pixels": 64}),
            ),
            (
                json!({"max_pixels": 128}),
                json!({"max_pixels": 128, "size": {"longest_edge": 128}}),
            ),
            (
                json!({"size": {"shortest_edge": 1}, "min_pixels": 2}),
                json!({"size": {"shortest_edge": 1}, "min_pixels": 2}),
            ),
            (json!({"min_pixels": null}), json!({"min_pixels": null})),
            (
                json!({"min_pixels": 0}),
                json!({"min_pixels": 0, "size": {"shortest_edge": 0}}),
            ),
            (
                json!({"size": null, "min_pixels": 64}),
                json!({"size": {"shortest_edge": 64}, "min_pixels": 64}),
            ),
            (
                json!({"min_pixels": 8, "images_kwargs": {"size": {"longest_edge": 32}}}),
                json!({
                    "min_pixels": 8,
                    "size": {"shortest_edge": 8},
                    "images_kwargs": {"size": {"longest_edge": 32}, "max_pixels": 32},
                }),
            ),
        ];
        for (kwargs, expected) in cases {
            let kwargs = serde_json::from_value(kwargs).unwrap();
            let completed = complete_size_aliases(&kwargs);
            assert_eq!(serde_json::to_value(completed).unwrap(), expected);
        }
    }
}
