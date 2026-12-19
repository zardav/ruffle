//! Content loader (`.swf`, `.zip` multi-asset bundles, `.ruffle` JSON manifests)
//! and persistent Flash `.sol` SharedObject storage in RetroArch's save directory.

use crate::options::{CoreOptions, FpsMode};
use crate::wasm_host::VmBootConfig;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Cursor, Read};
use std::path::{Component, Path, PathBuf};

const MAX_ZIP_ENTRIES: usize = 4096;
const MAX_ZIP_ENTRY_BYTES: u64 = 64 * 1024 * 1024;
const MAX_ZIP_TOTAL_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct RuffleManifest {
    swf: String,
    #[serde(default)]
    swf_url: String,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    parameters: BTreeMap<String, String>,
    #[serde(default)]
    assets: Vec<String>,
    #[serde(default)]
    fixed_fps: Option<f64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    start_epoch_ms: Option<i64>,
    #[serde(default)]
    timezone_offset_secs: Option<i32>,
}

pub struct LoadedContent {
    pub boot_config: VmBootConfig,
    pub save_file_path: Option<PathBuf>,
}

fn is_swf_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && matches!(&bytes[0..3], b"FWS" | b"CWS" | b"ZWS")
}

fn is_zip_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[0..4] == b"PK\x03\x04"
}

fn normalize_asset_path(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

/// Resolves a manifest-referenced relative path strictly within `base_dir`,
/// rejecting absolute paths, Windows drive prefixes, empty paths, and `..` traversal.
fn resolve_safe_relative_path(base_dir: &Path, raw: &str) -> Result<(String, PathBuf), String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("Manifest path cannot be empty".to_string());
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return Err(format!("Manifest path must be relative: `{trimmed}`"));
    }
    let normalized = trimmed.replace('\\', "/");
    let mut clean_parts: Vec<&str> = Vec::new();
    let mut joined = base_dir.to_path_buf();
    for comp in Path::new(&normalized).components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let s = seg
                    .to_str()
                    .ok_or_else(|| format!("Invalid UTF-8 in manifest path: `{trimmed}`"))?;
                if s.is_empty() || s.contains(':') {
                    return Err(format!("Unsafe manifest path segment `{s}` in `{trimmed}`"));
                }
                clean_parts.push(s);
                joined.push(seg);
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "Path traversal or absolute component rejected in manifest path: `{trimmed}`"
                ));
            }
        }
    }
    if clean_parts.is_empty() {
        return Err(format!("Manifest path resolves to empty path: `{trimmed}`"));
    }
    Ok((clean_parts.join("/"), joined))
}

fn compute_save_path(
    save_dir: Option<&Path>,
    content_path: Option<&Path>,
    swf_bytes: &[u8],
) -> Option<PathBuf> {
    let dir = save_dir?;
    let stem = content_path
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| {
            let digest = Sha256::digest(swf_bytes);
            let mut hex = String::with_capacity(16);
            for b in &digest[..8] {
                use std::fmt::Write;
                let _ = write!(&mut hex, "{b:02x}");
            }
            format!("swf_{hex}")
        });
    Some(dir.join(format!("{stem}.ruffle.sols.json")))
}

/// Loads persisted `.sol` files from RetroArch's save directory, if present.
pub fn load_persisted_sols(path: Option<&Path>) -> Vec<(String, Vec<u8>)> {
    let Some(path) = path else {
        return Vec::new();
    };
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    serde_json::from_slice(&bytes).unwrap_or_default()
}

/// Atomically persists `.sol` files to RetroArch's save directory.
pub fn save_persisted_sols(path: Option<&Path>, sols: &[(String, Vec<u8>)]) -> Result<(), String> {
    let Some(path) = path else {
        return Ok(());
    };
    if sols.is_empty() && !path.exists() {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create save directory {}: {e}", parent.display()))?;
    }
    let json = serde_json::to_vec(sols).map_err(|e| format!("SOL JSON encode error: {e}"))?;
    let tmp = path.with_extension("sols.tmp");
    std::fs::write(&tmp, &json)
        .map_err(|e| format!("Failed to write temp SOL file {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .map_err(|e| format!("Failed to commit SOL file {}: {e}", path.display()))?;
    Ok(())
}

fn load_from_zip(
    zip_bytes: &[u8],
    options: &CoreOptions,
    save_dir: Option<&Path>,
    content_path: Option<&Path>,
) -> Result<LoadedContent, String> {
    let cursor = Cursor::new(zip_bytes);
    let mut archive =
        zip::ZipArchive::new(cursor).map_err(|e| format!("Invalid ZIP archive: {e}"))?;

    if archive.len() > MAX_ZIP_ENTRIES {
        return Err(format!(
            "ZIP archive exceeds maximum allowed entry count ({} > {MAX_ZIP_ENTRIES})",
            archive.len()
        ));
    }

    let mut entries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut total_bytes: u64 = 0;
    for i in 0..archive.len() {
        let file = archive
            .by_index(i)
            .map_err(|e| format!("ZIP entry {i} error: {e}"))?;
        if file.is_dir() {
            continue;
        }
        let Ok(raw_name) = file.name() else {
            continue;
        };
        let norm = normalize_asset_path(&raw_name);
        if norm.is_empty() || norm.contains("..") {
            continue;
        }
        let remaining_total = MAX_ZIP_TOTAL_BYTES.saturating_sub(total_bytes);
        let max_for_entry = MAX_ZIP_ENTRY_BYTES.min(remaining_total);
        let mut buf = Vec::with_capacity(file.size().min(max_for_entry).min(1024 * 1024) as usize);
        file.take(max_for_entry.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| format!("Failed reading ZIP entry {norm}: {e}"))?;
        if (buf.len() as u64) > max_for_entry {
            return Err(format!(
                "ZIP entry `{norm}` exceeds safety decompression limit (entry max {MAX_ZIP_ENTRY_BYTES} B, total max {MAX_ZIP_TOTAL_BYTES} B)"
            ));
        }
        total_bytes = total_bytes.saturating_add(buf.len() as u64);
        entries.insert(norm, buf);
    }

    let manifest: Option<RuffleManifest> = entries
        .get("manifest.json")
        .or_else(|| entries.get("ruffle.json"))
        .and_then(|b| serde_json::from_slice(b).ok());

    let main_swf_key = if let Some(ref m) = manifest {
        let key = normalize_asset_path(&m.swf);
        if entries.contains_key(&key) {
            key
        } else {
            return Err(format!("Manifest main SWF `{key}` not found inside ZIP"));
        }
    } else if entries.contains_key("main.swf") {
        "main.swf".to_string()
    } else {
        // Pick shortest-path `.swf` (root-level before nested subdirectories)
        entries
            .keys()
            .filter(|k| k.to_ascii_lowercase().ends_with(".swf"))
            .min_by_key(|k| (k.matches('/').count(), k.len()))
            .cloned()
            .ok_or_else(|| "ZIP archive does not contain any .swf file".to_string())?
    };

    let swf_bytes = entries
        .get(&main_swf_key)
        .cloned()
        .ok_or_else(|| format!("Missing main SWF `{main_swf_key}`"))?;

    let mut virtual_assets = BTreeMap::new();
    let main_dir = Path::new(&main_swf_key)
        .parent()
        .and_then(|p| p.to_str())
        .unwrap_or("");
    for (k, v) in entries {
        if k == main_swf_key {
            continue;
        }
        // Register both full path and path relative to the main SWF's directory so
        // Flash relative `loadMovie`/`URLLoader` requests always resolve deterministically.
        if !main_dir.is_empty()
            && let Some(rel) = k.strip_prefix(&format!("{main_dir}/"))
            && !rel.is_empty()
        {
            virtual_assets.insert(rel.to_string(), v.clone());
        }
        virtual_assets.insert(k, v);
    }

    let save_file_path = compute_save_path(save_dir, content_path, &swf_bytes);
    let initial_sols = load_persisted_sols(save_file_path.as_deref());
    let (swf_url, base_url, parameters, fixed_fps, seed, start_epoch_ms, tz) = match manifest {
        Some(m) => (
            m.swf_url,
            m.base_url,
            m.parameters.into_iter().collect(),
            m.fixed_fps.unwrap_or_else(|| match options.fps_mode {
                FpsMode::SwfNative => 0.0,
                FpsMode::Fixed(fps) => f64::from(fps),
            }),
            m.seed.unwrap_or(options.seed),
            m.start_epoch_ms.unwrap_or(1_700_000_000_000),
            m.timezone_offset_secs.unwrap_or(0),
        ),
        None => (
            String::new(),
            None,
            Vec::new(),
            match options.fps_mode {
                FpsMode::SwfNative => 0.0,
                FpsMode::Fixed(fps) => f64::from(fps),
            },
            options.seed,
            1_700_000_000_000,
            0,
        ),
    };

    Ok(LoadedContent {
        boot_config: VmBootConfig {
            swf_bytes,
            swf_url,
            base_url,
            virtual_assets,
            parameters,
            initial_sols,
            seed,
            start_epoch_ms,
            fixed_fps,
            timezone_offset_secs: tz,
            max_timeout_checks: options.max_timeout_checks,
        },
        save_file_path,
    })
}

fn load_from_manifest(
    manifest_bytes: &[u8],
    manifest_path: Option<&Path>,
    options: &CoreOptions,
    save_dir: Option<&Path>,
) -> Result<LoadedContent, String> {
    let manifest: RuffleManifest = serde_json::from_slice(manifest_bytes)
        .map_err(|e| format!("Invalid .ruffle manifest JSON: {e}"))?;
    let base_dir = manifest_path
        .and_then(Path::parent)
        .ok_or_else(|| ".ruffle manifest requires a filesystem path to resolve assets".to_string())?;

    let (_swf_key, swf_path) = resolve_safe_relative_path(base_dir, &manifest.swf)?;
    let swf_bytes = std::fs::read(&swf_path)
        .map_err(|e| format!("Failed to read SWF {}: {e}", swf_path.display()))?;

    let mut virtual_assets = BTreeMap::new();
    for rel in &manifest.assets {
        let (norm, asset_path) = resolve_safe_relative_path(base_dir, rel)?;
        if let Ok(bytes) = std::fs::read(&asset_path) {
            virtual_assets.insert(norm, bytes);
        }
    }

    let save_file_path = compute_save_path(save_dir, manifest_path, &swf_bytes);
    let initial_sols = load_persisted_sols(save_file_path.as_deref());
    let fixed_fps = manifest.fixed_fps.unwrap_or_else(|| match options.fps_mode {
        FpsMode::SwfNative => 0.0,
        FpsMode::Fixed(fps) => f64::from(fps),
    });

    Ok(LoadedContent {
        boot_config: VmBootConfig {
            swf_bytes,
            swf_url: manifest.swf_url,
            base_url: manifest.base_url,
            virtual_assets,
            parameters: manifest.parameters.into_iter().collect(),
            initial_sols,
            seed: manifest.seed.unwrap_or(options.seed),
            start_epoch_ms: manifest.start_epoch_ms.unwrap_or(1_700_000_000_000),
            fixed_fps,
            timezone_offset_secs: manifest.timezone_offset_secs.unwrap_or(0),
            max_timeout_checks: options.max_timeout_checks,
        },
        save_file_path,
    })
}

/// Loads `.swf`, `.zip`, or `.ruffle` content from in-memory bytes and/or filesystem path.
pub fn load_content(
    data: Option<&[u8]>,
    path: Option<&Path>,
    options: &CoreOptions,
    save_dir: Option<&Path>,
) -> Result<LoadedContent, String> {
    let owned_bytes;
    let raw_bytes: &[u8] = if let Some(b) = data && !b.is_empty() {
        b
    } else if let Some(p) = path {
        owned_bytes = std::fs::read(p)
            .map_err(|e| format!("Failed to read content file {}: {e}", p.display()))?;
        &owned_bytes
    } else {
        return Err("No content data or path provided to retro_load_game".to_string());
    };

    let ext = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());

    if ext.as_deref() == Some("zip") || is_zip_magic(raw_bytes) {
        return load_from_zip(raw_bytes, options, save_dir, path);
    }

    if ext.as_deref() == Some("ruffle") || (!is_swf_magic(raw_bytes) && raw_bytes.first() == Some(&b'{')) {
        return load_from_manifest(raw_bytes, path, options, save_dir);
    }

    let swf_bytes = raw_bytes.to_vec();
    let save_file_path = compute_save_path(save_dir, path, &swf_bytes);
    let initial_sols = load_persisted_sols(save_file_path.as_deref());
    let fixed_fps = match options.fps_mode {
        FpsMode::SwfNative => 0.0,
        FpsMode::Fixed(fps) => f64::from(fps),
    };

    Ok(LoadedContent {
        boot_config: VmBootConfig {
            swf_bytes,
            swf_url: String::new(),
            base_url: None,
            virtual_assets: BTreeMap::new(),
            parameters: Vec::new(),
            initial_sols,
            seed: options.seed,
            start_epoch_ms: 1_700_000_000_000,
            fixed_fps,
            timezone_offset_secs: 0,
            max_timeout_checks: options.max_timeout_checks,
        },
        save_file_path,
    })
}
