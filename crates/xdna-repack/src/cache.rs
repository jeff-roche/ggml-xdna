//! Optional pre-repacked `.q4x` disk cache (`GGML_XDNA_CACHE_WEIGHTS=1`).
//!
//! Stores repacked `Q4Xdna2Tile` slabs under `~/.cache/ggml-xdna/weights/<fingerprint>.q4x`
//! with a versioned header (`magic`, `abi_version`, `gguf_fingerprint`).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use q4_xdna2_abi::{Q4Xdna2Tile, Q4_XDNA2_TILE_BYTES, Q4_XDNA2_TILE_VERSION};

pub const Q4X_MAGIC: [u8; 4] = *b"Q4X2";
pub const Q4X_ABI_VERSION: u32 = Q4_XDNA2_TILE_VERSION;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4xHeader {
    pub magic: [u8; 4],
    pub abi_version: u32,
    pub src_fmt: u32, // 0 = Q4_0, 1 = Q4_K
    pub _pad: u32,
    pub n: u64,
    pub k: u64,
    pub tile_count: u64,
    pub fingerprint: u64,
}

const HEADER_BYTES: usize = core::mem::size_of::<Q4xHeader>();

pub fn cache_enabled() -> bool {
    std::env::var("GGML_XDNA_CACHE_WEIGHTS")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

pub fn default_cache_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("GGML_XDNA_CACHE_DIR") {
        return Some(PathBuf::from(dir).join("weights"));
    }
    std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join(".cache/ggml-xdna/weights"))
}

/// Fast FNV-1a 64-bit sampled fingerprint over shape, format, and head/mid/tail bytes of `src`.
pub fn tensor_fingerprint(src_fmt: u32, n: usize, k: usize, src: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, &src_fmt.to_le_bytes());
    mix(&mut h, &(n as u64).to_le_bytes());
    mix(&mut h, &(k as u64).to_le_bytes());
    mix(&mut h, &(src.len() as u64).to_le_bytes());

    let sample = 4096.min(src.len());
    if sample > 0 {
        mix(&mut h, &src[..sample]);
        let mid = src.len() / 2;
        let mid_end = (mid + sample).min(src.len());
        mix(&mut h, &src[mid..mid_end]);
        mix(&mut h, &src[src.len() - sample..]);
    }
    h
}

pub fn cache_path(cache_dir: &Path, fingerprint: u64) -> PathBuf {
    cache_dir.join(format!("{fingerprint:016x}.q4x"))
}

/// Attempts to stream a cached `.q4x` tensor directly into `dst` (zero intermediate copy).
pub fn try_load_cached(
    cache_dir: &Path,
    src_fmt: u32,
    n: usize,
    k: usize,
    fingerprint: u64,
    dst: &mut [Q4Xdna2Tile],
) -> bool {
    let path = cache_path(cache_dir, fingerprint);
    let Ok(mut file) = File::open(&path) else {
        return false;
    };

    let mut hdr_buf = [0u8; HEADER_BYTES];
    if file.read_exact(&mut hdr_buf).is_err() {
        return false;
    }
    let hdr: Q4xHeader = unsafe { core::ptr::read_unaligned(hdr_buf.as_ptr() as *const Q4xHeader) };
    if hdr.magic != Q4X_MAGIC
        || hdr.abi_version != Q4X_ABI_VERSION
        || hdr.src_fmt != src_fmt
        || hdr.n != n as u64
        || hdr.k != k as u64
        || hdr.fingerprint != fingerprint
        || hdr.tile_count as usize > dst.len()
    {
        return false;
    }

    let n_bytes = (hdr.tile_count as usize) * Q4_XDNA2_TILE_BYTES;
    let dst_bytes = unsafe {
        core::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n_bytes)
    };
    file.read_exact(dst_bytes).is_ok()
}

/// Persists repacked `Q4Xdna2Tile` slabs into `<cache_dir>/<fingerprint>.q4x` atomically.
pub fn save_cached(
    cache_dir: &Path,
    src_fmt: u32,
    n: usize,
    k: usize,
    fingerprint: u64,
    tiles: &[Q4Xdna2Tile],
) -> std::io::Result<()> {
    fs::create_dir_all(cache_dir)?;
    let final_path = cache_path(cache_dir, fingerprint);
    let tmp_path = cache_dir.join(format!("{fingerprint:016x}.q4x.tmp"));

    let hdr = Q4xHeader {
        magic: Q4X_MAGIC,
        abi_version: Q4X_ABI_VERSION,
        src_fmt,
        _pad: 0,
        n: n as u64,
        k: k as u64,
        tile_count: tiles.len() as u64,
        fingerprint,
    };
    let hdr_bytes = unsafe {
        core::slice::from_raw_parts(&hdr as *const Q4xHeader as *const u8, HEADER_BYTES)
    };
    let tile_bytes = unsafe {
        core::slice::from_raw_parts(
            tiles.as_ptr() as *const u8,
            tiles.len() * Q4_XDNA2_TILE_BYTES,
        )
    };

    let mut file = File::create(&tmp_path)?;
    file.write_all(hdr_bytes)?;
    file.write_all(tile_bytes)?;
    file.flush()?;
    fs::rename(tmp_path, final_path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repack_q4_k_to_xdna2;
    use q4_xdna2_abi::tile_count;

    #[test]
    fn test_q4x_cache_roundtrip() {
        let dir = std::env::temp_dir().join("ggml_xdna_test_q4x_cache");
        let _ = fs::remove_dir_all(&dir);

        let (n, k) = (128, 256);
        let src = vec![0x3Cu8; n * 144];
        let fp = tensor_fingerprint(1, n, k, &src);
        let mut tiles = vec![Q4Xdna2Tile::zeroed(); tile_count(n, k)];
        repack_q4_k_to_xdna2(&src, &mut tiles, n, k).unwrap();

        assert!(!try_load_cached(&dir, 1, n, k, fp, &mut tiles));
        save_cached(&dir, 1, n, k, fp, &tiles).unwrap();

        let mut loaded = vec![Q4Xdna2Tile::zeroed(); tile_count(n, k)];
        assert!(try_load_cached(&dir, 1, n, k, fp, &mut loaded));
        assert_eq!(tiles, loaded);

        let _ = fs::remove_dir_all(&dir);
    }
}
