//! Kernel catalog lookup shared by the backend and `xdna-ctl`.
use std::ffi::OsStr;
use std::path::{Path, PathBuf};

pub const Q4V3_DUAL4X4_CATALOG: &str = "q4v3-dual4x4-v4-m512";
pub const Q4_DUAL4X4_CATALOG: &str = "q4-dual4x4-v4-m512";
pub const BFP16_DUAL4X4_CATALOG: &str = "bfp16-dual4x4-v4-m512";
pub const MXFP4_DUAL4X4_CATALOG: &str = "mxfp4-dual4x4-v4-m512";
pub const Q4V3_RELEASE_CATALOG: &str = "q4v3-4x8-v4-m512";
pub const Q4_RELEASE_CATALOG: &str = "q4-4x8-v4-m512";
pub const BFP16_RELEASE_CATALOG: &str = "bfp16-4x8-v4-m512";
pub const MXFP4_RELEASE_CATALOG: &str = "mxfp4-4x8-v4-m512";
pub const RELEASE_CATALOG: &str = "xdna2-m256-4x8-bfp16";
pub const LEGACY_RELEASE_CATALOG: &str = "wp08-m256-runtime";

pub fn candidates(selection: &OsStr) -> Vec<PathBuf> {
    let executable = std::env::current_exe().ok();
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from);
    search(
        selection,
        executable.as_deref(),
        home.as_deref(),
        data.as_deref(),
        Path::new("/"),
    )
}

fn search(
    selection: &OsStr,
    executable: Option<&Path>,
    home: Option<&Path>,
    data: Option<&Path>,
    system: &Path,
) -> Vec<PathBuf> {
    if selection.is_empty() {
        return Vec::new();
    }
    if selection != "auto" {
        return vec![PathBuf::from(selection)];
    }

    let data = data
        .filter(|path| path.is_absolute())
        .map(Path::to_path_buf)
        .or_else(|| home.map(|path| path.join(".local/share")));
    let roots = [
        executable
            .and_then(Path::parent)
            .map(|dir| dir.join("../share")),
        data,
        Some(system.join("usr/local/share")),
        Some(system.join("usr/share")),
    ];
    let mut candidates = Vec::new();
    for base in roots.into_iter().flatten() {
        let root = base.join("ggml-xdna/kernels");
        candidates.extend([
            root.join(RELEASE_CATALOG),
            root.join(LEGACY_RELEASE_CATALOG),
            root,
        ]);
    }
    if let Some(home) = home {
        let cache = home.join(".cache/ggml-xdna/kernels");
        candidates.extend([
            cache.clone(),
            cache.join(RELEASE_CATALOG),
            cache.join(LEGACY_RELEASE_CATALOG),
            cache.join("wp05d-runtime-bfp16"),
        ]);
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_precedence_and_fallback() {
        let home = Path::new("/home/user");
        let paths = search(
            "auto".as_ref(),
            Some(Path::new("/opt/release/bin/llama-cli")),
            Some(home),
            Some(Path::new("/xdg/data")),
            Path::new("/system"),
        );
        let matching = [
            "/opt/release/bin/../share/ggml-xdna/kernels/xdna2-m256-4x8-bfp16",
            "/opt/release/bin/../share/ggml-xdna/kernels/wp08-m256-runtime",
            "/xdg/data/ggml-xdna/kernels/xdna2-m256-4x8-bfp16",
            "/system/usr/local/share/ggml-xdna/kernels/xdna2-m256-4x8-bfp16",
            "/system/usr/share/ggml-xdna/kernels/xdna2-m256-4x8-bfp16",
            "/home/user/.cache/ggml-xdna/kernels",
            "/home/user/.cache/ggml-xdna/kernels/xdna2-m256-4x8-bfp16",
            "/home/user/.cache/ggml-xdna/kernels/wp08-m256-runtime",
            "/home/user/.cache/ggml-xdna/kernels/wp05d-runtime-bfp16",
        ];
        for remaining in 0..matching.len() {
            assert_eq!(
                paths
                    .iter()
                    .find(|path| matching[remaining..].iter().any(|p| *path == Path::new(p))),
                Some(&PathBuf::from(matching[remaining])),
            );
        }
        let no_xdg = search(
            "auto".as_ref(),
            None,
            Some(home),
            Some(Path::new("relative")),
            Path::new("/"),
        );
        assert_eq!(
            no_xdg[0],
            home.join(".local/share/ggml-xdna/kernels")
                .join(RELEASE_CATALOG)
        );
    }

    #[test]
    fn explicit_selection_and_disable_take_precedence() {
        assert_eq!(
            candidates("/custom".as_ref()),
            vec![PathBuf::from("/custom")]
        );
        assert!(candidates("".as_ref()).is_empty());
    }
}
