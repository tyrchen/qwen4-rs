//! Pure-Rust Google Gemini Nano Banana (`gemini-3-pro-image-preview` / `gemini-2.5-flash-image`)
//! client for generating consistent 16:9 children's animation keyframes from an
//! [`EpisodeStoryboard`].
//!
//! Scene 1 is generated first as the **Character & Style Anchor**; Scenes 2..N receive Scene 1
//! as an `inlineData` visual reference so recurring characters, colors, and art direction stay
//! consistent across the entire episode.

use std::{
    fmt,
    path::{Path, PathBuf},
    time::Duration,
};

use base64::Engine as _;
use url::Url;

use crate::{EpisodeStoryboard, KidsPipelineError, Result};

/// Default official Google Gemini API base URL.
pub const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Default Nano Banana 3 image generation model ID.
pub const DEFAULT_NANOBANANA_MODEL: &str = "gemini-3-pro-image-preview";

/// Configuration for calling Google Gemini Nano Banana image generation.
#[derive(Clone)]
pub struct NanoBananaConfig {
    /// Gemini API key (redacted in `Debug` output).
    pub api_key: String,
    /// Gemini API base URL (default `https://generativelanguage.googleapis.com`).
    pub base_url: String,
    /// Image generation model ID (default `gemini-3-pro-image-preview`).
    pub model: String,
    /// Output aspect ratio (default `"16:9"`).
    pub aspect_ratio: String,
    /// Global style bible prepended to every scene prompt.
    pub style_bible: String,
}

impl fmt::Debug for NanoBananaConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NanoBananaConfig")
            .field("api_key", &"[REDACTED]")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("aspect_ratio", &self.aspect_ratio)
            .finish()
    }
}

impl NanoBananaConfig {
    /// Creates a new [`NanoBananaConfig`] with official Nano Banana 3 defaults.
    ///
    /// # Errors
    /// Returns [`KidsPipelineError::Validation`] if `api_key` is empty.
    pub fn new(api_key: String) -> Result<Self> {
        if api_key.trim().is_empty() {
            return Err(KidsPipelineError::Validation(
                "GEMINI_API_KEY must be non-empty".to_owned(),
            ));
        }
        Ok(Self {
            api_key,
            base_url: DEFAULT_GEMINI_BASE_URL.to_owned(),
            model: DEFAULT_NANOBANANA_MODEL.to_owned(),
            aspect_ratio: "16:9".to_owned(),
            style_bible: "Vibrant 3D-stylized preschool animated TV show frame (Pixar / Cocomelon \
                          storybook quality), bright joyful lighting, expressive big eyes, soft \
                          rounded shapes, rich saturated colors, zero text, zero captions, zero \
                          watermarks."
                .to_owned(),
        })
    }
}

/// Builds the Gemini `generateContent` JSON request payload for one scene frame, optionally
/// attaching `reference_png` as a character & art-style consistency anchor.
#[must_use]
pub fn build_nanobanana_request(
    prompt: &str,
    style_bible: &str,
    aspect_ratio: &str,
    reference_png: Option<&[u8]>,
) -> serde_json::Value {
    let mut parts = Vec::new();
    if let Some(ref_bytes) = reference_png {
        let b64 = base64::engine::general_purpose::STANDARD.encode(ref_bytes);
        parts.push(serde_json::json!({
            "inlineData": {
                "mimeType": "image/png",
                "data": b64
            }
        }));
        parts.push(serde_json::json!({
            "text": format!(
                "Use the attached image strictly as the character design, costume, vehicle, and \
                 art-style reference so every recurring character looks 100% identical.\n\
                 Style: {style_bible}\n\
                 Scene to illustrate: {prompt}"
            )
        }));
    } else {
        parts.push(serde_json::json!({
            "text": format!("Style: {style_bible}\nScene to illustrate: {prompt}")
        }));
    }

    serde_json::json!({
        "contents": [{ "parts": parts }],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {
                "aspectRatio": aspect_ratio
            }
        }
    })
}

/// Extracts and decodes the first `inlineData.data` image payload from a Gemini response JSON.
///
/// # Errors
/// Returns [`KidsPipelineError::Api`] if no image part is present or base64 decoding fails.
pub fn extract_image_bytes(body: &serde_json::Value) -> Result<Vec<u8>> {
    let parts = body
        .pointer("/candidates/0/content/parts")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            KidsPipelineError::Api(format!(
                "Gemini response missing candidates[0].content.parts: {body}"
            ))
        })?;
    for part in parts {
        if let Some(b64) = part
            .pointer("/inlineData/data")
            .or_else(|| part.pointer("/inline_data/data"))
            .and_then(serde_json::Value::as_str)
        {
            return base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|e| KidsPipelineError::Api(format!("invalid base64 image: {e}")));
        }
    }
    Err(KidsPipelineError::Api(
        "Gemini response contained no inlineData image part".to_owned(),
    ))
}

/// Generates one frame image via Nano Banana 3 (`POST /v1beta/models/{model}:generateContent`).
///
/// # Errors
/// Returns [`KidsPipelineError::Validation`] or [`KidsPipelineError::Api`] on failure.
pub async fn generate_nanobanana_frame(
    http: &reqwest::Client,
    cfg: &NanoBananaConfig,
    prompt: &str,
    reference_png: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let parsed = Url::parse(&cfg.base_url)
        .map_err(|e| KidsPipelineError::Validation(format!("invalid Gemini base URL: {e}")))?;
    if parsed.scheme() != "https" && parsed.scheme() != "http" {
        return Err(KidsPipelineError::Validation(
            "Gemini base URL must use http or https".to_owned(),
        ));
    }

    let url = format!(
        "{}/v1beta/models/{}:generateContent",
        cfg.base_url.trim_end_matches('/'),
        cfg.model
    );
    let payload =
        build_nanobanana_request(prompt, &cfg.style_bible, &cfg.aspect_ratio, reference_png);
    let resp = http
        .post(&url)
        .header("x-goog-api-key", &cfg.api_key)
        .json(&payload)
        .send()
        .await
        .map_err(|e| KidsPipelineError::Api(format!("Nano Banana request failed: {e}")))?;
    let status = resp.status();
    let body: serde_json::Value = resp
        .json()
        .await
        .map_err(|e| KidsPipelineError::Api(format!("Nano Banana JSON parse failed: {e}")))?;
    if !status.is_success() {
        return Err(KidsPipelineError::Api(format!(
            "Nano Banana returned {status}: {body}"
        )));
    }
    extract_image_bytes(&body)
}

/// Generates consistent 16:9 keyframes for every scene in `storyboard` using Nano Banana 3,
/// anchoring Scenes 2..N to Scene 1's image for character & art-style consistency, and updates
/// each scene's `keyframe_path` in place.
///
/// # Errors
/// Returns [`KidsPipelineError`] on validation, API, or filesystem error.
pub async fn generate_storyboard_frames(
    storyboard: &mut EpisodeStoryboard,
    output_dir: &Path,
    cfg: &NanoBananaConfig,
) -> Result<Vec<PathBuf>> {
    storyboard.validate_all()?;
    tokio::fs::create_dir_all(output_dir).await?;

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()
        .map_err(|e| KidsPipelineError::Api(format!("HTTP client init failed: {e}")))?;

    let total_scenes = storyboard.scenes.len();
    let mut paths = Vec::with_capacity(total_scenes);
    let mut anchor_png: Option<Vec<u8>> = None;

    for (idx, scene) in storyboard.scenes.iter_mut().enumerate() {
        let out_path = output_dir.join(format!("{}.png", scene.scene_id));
        tracing::info!(
            scene = %scene.scene_id,
            index = idx + 1,
            total = total_scenes,
            model = %cfg.model,
            "generating storyboard keyframe via Nano Banana"
        );
        let bytes =
            generate_nanobanana_frame(&http, cfg, &scene.visual_prompt, anchor_png.as_deref())
                .await?;
        tokio::fs::write(&out_path, &bytes).await?;
        if idx == 0 {
            anchor_png = Some(bytes);
        }
        scene.keyframe_path = Some(out_path.clone());
        paths.push(out_path);
    }

    Ok(paths)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn request_and_response_helpers_work_and_redact_api_key() {
        let cfg = NanoBananaConfig::new("secret-key-123".to_owned()).unwrap();
        let dbg = format!("{cfg:?}");
        assert!(!dbg.contains("secret-key-123"));
        assert!(dbg.contains("[REDACTED]"));

        let req = build_nanobanana_request("happy yellow bus", "Pixar 3D", "16:9", Some(b"PNG"));
        let parts = req
            .pointer("/contents/0/parts")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(parts.len(), 2);
        assert!(parts[0].pointer("/inlineData/data").is_some());

        let fake_resp = serde_json::json!({
            "candidates": [{
                "content": {
                    "parts": [{
                        "inlineData": {
                            "mimeType": "image/png",
                            "data": base64::engine::general_purpose::STANDARD.encode(b"hello_png")
                        }
                    }]
                }
            }]
        });
        assert_eq!(extract_image_bytes(&fake_resp).unwrap(), b"hello_png");
    }
}
