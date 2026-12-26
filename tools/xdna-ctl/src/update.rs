use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File, Permissions};
use std::io::{self, Read};
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use tempfile::{tempdir, tempdir_in};

const RELEASES: &str = "https://api.github.com/repos/jeff-roche/ggml-xdna/releases?per_page=30";
const DOWNLOADS: &str = "https://github.com/jeff-roche/ggml-xdna/releases/download";
const CLI: &str = "bin/xdna-ctl";
const RECEIPT_REL: &str = "share/ggml-xdna/installed-files.sha256";
const UNINSTALL_REL: &str = "share/ggml-xdna/uninstall.sh";
const LOCK_REL: &str = "share/ggml-xdna/.install-lock";

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug)]
struct Release<'a> {
    tag: &'a str,
    version: [u64; 3],
    archive: String,
}

fn version(tag: &str) -> Option<[u64; 3]> {
    let mut parts = tag.strip_prefix('v')?.split('.');
    let mut numbers = [0; 3];
    for number in &mut numbers {
        let part = parts.next()?;
        if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        *number = part.parse().ok()?;
    }
    parts.next().is_none().then_some(numbers)
}

fn latest_release(releases: &Value) -> Option<Release<'_>> {
    releases
        .as_array()?
        .iter()
        .filter_map(|entry| {
            if entry["draft"].as_bool()? || entry["prerelease"].as_bool()? {
                return None;
            }
            let tag = entry["tag_name"].as_str()?;
            let version = version(tag)?;
            let archive = format!("ggml-xdna-{tag}-linux-x86_64.tar.gz");
            let assets = entry["assets"].as_array()?;
            let has_asset = |name| {
                assets
                    .iter()
                    .any(|asset| asset["name"].as_str() == Some(name))
            };
            (has_asset(&archive) && has_asset("SHA256SUMS")).then_some(Release {
                tag,
                version,
                archive,
            })
        })
        .max_by_key(|release| release.version)
}

fn download(url: &str, path: &Path) -> Result<()> {
    let mut command = Command::new("curl");
    command
        .args([
            "-q",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "10",
            "--max-time",
            "180",
            "--output",
        ])
        .arg(path)
        .arg("--")
        .arg(url);
    if !command.status()?.success() {
        return Err(format!("Download failed: {url}").into());
    }
    Ok(())
}

fn checksum_entry<'a>(sums: &'a str, name: &str) -> Result<(usize, &'a str)> {
    let mut entries = sums.lines().enumerate().filter_map(|(index, line)| {
        let (hash, file) = line.split_once(' ')?;
        (file.strip_prefix([' ', '*'])? == name).then_some((index, hash))
    });
    let (index, hash) = entries
        .next()
        .ok_or_else(|| format!("Missing SHA-256 checksum for {name}"))?;
    if entries.next().is_some() || hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(format!("Invalid SHA-256 checksum entry for {name}").into());
    }
    Ok((index, hash))
}

fn is_safe_relative_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') {
        return false;
    }
    let p = Path::new(path);
    !p.components().any(|c| {
        matches!(
            c,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    })
}

fn parse_manifest(sums: &str) -> Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for line in sums.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let (hash, rest) = line
            .split_once(' ')
            .ok_or_else(|| format!("Invalid manifest line: {line}"))?;
        let file = rest
            .strip_prefix([' ', '*'])
            .ok_or_else(|| format!("Invalid manifest line: {line}"))?;
        if hash.len() != 64
            || !hash.bytes().all(|b| b.is_ascii_hexdigit())
            || !is_safe_relative_path(file)
        {
            return Err(format!("Invalid manifest entry: {line}").into());
        }
        if map
            .insert(file.to_owned(), hash.to_ascii_lowercase())
            .is_some()
        {
            return Err(format!("Duplicate manifest entry for {file}").into());
        }
    }
    Ok(map)
}

fn sha256(file: &Path) -> Result<String> {
    let output = Command::new("sha256sum")
        .stdin(File::open(file)?)
        .arg("-")
        .output()?;
    if !output.status.success() {
        return Err(format!("Cannot checksum {}", file.display()).into());
    }
    let text = std::str::from_utf8(&output.stdout)?;
    let (_, hash) = checksum_entry(text, "-")?;
    Ok(hash.to_ascii_lowercase())
}

fn verify_manifest_entry(root: &Path, rel: &str, expected_hash: &str) -> Result<()> {
    let full = root.join(rel);
    let actual = sha256(&full).map_err(|err| format!("Cannot verify {}: {err}", full.display()))?;
    if !actual.eq_ignore_ascii_case(expected_hash) {
        return Err(format!("Checksum mismatch for {}", full.display()).into());
    }
    Ok(())
}

fn exists_or_symlink(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok()
}

fn copy_entry(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if exists_or_symlink(dst) {
        fs::remove_file(dst)?;
    }
    let meta = fs::symlink_metadata(src)?;
    if meta.file_type().is_symlink() {
        let target = fs::read_link(src)?;
        symlink(&target, dst)?;
    } else {
        fs::copy(src, dst)?;
        let perms = meta.permissions();
        fs::set_permissions(dst, perms)?;
    }
    Ok(())
}

fn sync_file_if_regular(path: &Path) -> Result<()> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_file() {
            File::open(path)?.sync_all()?;
        }
    }
    Ok(())
}

fn verify_elf_binary(path: &Path) -> Result<()> {
    let mut magic = [0u8; 4];
    File::open(path)?.read_exact(&mut magic)?;
    if &magic != b"\x7fELF" {
        return Err(format!("{} is not a valid ELF binary", path.display()).into());
    }
    Ok(())
}

fn verify_extracted_bundle(bundle_dir: &Path) -> Result<(String, BTreeMap<String, String>)> {
    let sums_path = bundle_dir.join("SHA256SUMS");
    let sums_text = fs::read_to_string(&sums_path)
        .map_err(|err| format!("Missing release manifest {}: {err}", sums_path.display()))?;
    let manifest = parse_manifest(&sums_text)?;
    if !manifest.contains_key(CLI) {
        return Err(format!("Release archive manifest is missing {CLI}").into());
    }
    for (rel, expected) in &manifest {
        verify_manifest_entry(bundle_dir, rel, expected)?;
    }
    let kernels_dir = bundle_dir.join("share/ggml-xdna/kernels");
    if kernels_dir.is_dir() {
        for entry in fs::read_dir(&kernels_dir)? {
            let entry = entry?;
            let catalog_sums = entry.path().join("SHA256SUMS");
            if catalog_sums.is_file() {
                let text = fs::read_to_string(&catalog_sums)?;
                let catalog_map = parse_manifest(&text)?;
                for (rel, expected) in &catalog_map {
                    verify_manifest_entry(&entry.path(), rel, expected)?;
                }
            }
        }
    }
    verify_elf_binary(&bundle_dir.join(CLI))?;
    if !bundle_dir
        .join(UNINSTALL_REL.strip_prefix("share/ggml-xdna/").unwrap())
        .is_file()
    {
        return Err("Release archive is missing uninstall.sh".into());
    }
    Ok((sums_text, manifest))
}

fn remove_empty_dirs_under_share(prefix: &Path, obsolete_paths: &[String]) {
    let mut dirs = BTreeSet::new();
    for rel in obsolete_paths {
        if !rel.starts_with("share/ggml-xdna/") {
            continue;
        }
        let mut dir = Path::new(rel).parent();
        while let Some(d) = dir {
            if d == Path::new("share/ggml-xdna") || d.as_os_str().is_empty() {
                break;
            }
            dirs.insert(d.to_path_buf());
            dir = d.parent();
        }
    }
    let mut sorted: Vec<_> = dirs.into_iter().collect();
    sorted.sort_by_key(|d| std::cmp::Reverse(d.as_os_str().len()));
    for dir in sorted {
        let _ = fs::remove_dir(prefix.join(dir));
    }
}

fn restore_from_backup(prefix: &Path, backup_root: &Path, touched: &[PathBuf]) {
    for rel in touched {
        let dst = prefix.join(rel);
        let bak = backup_root.join(rel);
        if exists_or_symlink(&bak) {
            let _ = copy_entry(&bak, &dst);
        } else {
            let _ = fs::remove_file(&dst);
        }
    }
}

struct InstallLock(PathBuf);

impl Drop for InstallLock {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir(&self.0) {
            eprintln!("xdna-ctl: Could not remove {}: {err}", self.0.display());
        }
    }
}

fn lock_install(exe: &Path) -> Result<(InstallLock, PathBuf, PathBuf)> {
    if exe.file_name() != Some("xdna-ctl".as_ref()) {
        return Err("Run update from the installed xdna-ctl executable".into());
    }
    let bin = exe
        .parent()
        .filter(|bin| bin.file_name() == Some("bin".as_ref()))
        .ok_or("Run update from the installed release, not from a source build")?;
    let prefix = bin
        .parent()
        .ok_or("Cannot determine installation prefix")?
        .to_path_buf();
    let receipt = prefix.join(RECEIPT_REL);
    if !receipt.is_file() {
        return Err(
            "No installation receipt found. Install the release with install.sh first.".into(),
        );
    }
    let lock = prefix.join(LOCK_REL);
    fs::create_dir(&lock).map_err(|err| match err.kind() {
        io::ErrorKind::AlreadyExists => {
            "Another install, uninstall, or update holds the installation lock".to_owned()
        }
        io::ErrorKind::PermissionDenied => exe.to_str().map_or_else(
            || "Write access to the installation is required; run the full executable path with sudo".into(),
            |path| format!("Write access to the installation is required; run {}", super::sudo_command(path, "update")),
        ),
        _ => format!("Cannot lock the installation: {err}"),
    })?;
    Ok((InstallLock(lock), prefix, receipt))
}

fn upgrade_prefix_from_archive(prefix: &Path, archive: &Path, top_dir: &str) -> Result<()> {
    let receipt_path = prefix.join(RECEIPT_REL);
    let share_dir = receipt_path
        .parent()
        .ok_or("Invalid installation receipt path")?;
    let old_text = fs::read_to_string(&receipt_path)?;
    let old_manifest = parse_manifest(&old_text)?;

    // 1. Verify every existing receipt-managed file is unmodified before touching anything.
    for (rel, expected) in &old_manifest {
        if exists_or_symlink(&prefix.join(rel)) {
            verify_manifest_entry(prefix, rel, expected).map_err(|err| {
                format!("Installed file was modified ({err}); aborting upgrade without changes.")
            })?;
        }
    }

    // 2. Extract and verify the complete incoming release bundle.
    let extract_dir = tempdir()?;
    let status = Command::new("tar")
        .args(["-xzf"])
        .arg(archive)
        .args(["-C"])
        .arg(extract_dir.path())
        .status()?;
    if !status.success() {
        return Err(format!("Cannot extract {}", archive.display()).into());
    }
    let bundle_dir = extract_dir.path().join(top_dir);
    if !bundle_dir.is_dir() {
        return Err(format!("Archive is missing expected directory {top_dir}").into());
    }
    let (new_sums_text, new_manifest) = verify_extracted_bundle(&bundle_dir)?;

    // 3. Refuse to clobber unmanaged pre-existing files.
    for rel in new_manifest.keys() {
        if !old_manifest.contains_key(rel) && exists_or_symlink(&prefix.join(rel)) {
            return Err(format!(
                "Refusing to overwrite unmanaged file {}",
                prefix.join(rel).display()
            )
            .into());
        }
    }

    // 4. Back up every replaced/obsolete managed file plus receipt & uninstall.sh.
    let backup = tempdir_in(share_dir)?;
    let backup_root = backup.path();
    let mut managed_to_backup: Vec<PathBuf> = old_manifest.keys().map(PathBuf::from).collect();
    managed_to_backup.push(PathBuf::from(UNINSTALL_REL));
    managed_to_backup.push(PathBuf::from(RECEIPT_REL));
    for rel in &managed_to_backup {
        let existing = prefix.join(rel);
        if exists_or_symlink(&existing) {
            copy_entry(&existing, &backup_root.join(rel))?;
        }
    }

    // 5. Stage all incoming files under share/ggml-xdna so renames stay on the same filesystem.
    let stage = tempdir_in(share_dir)?;
    let stage_root = stage.path();
    for rel in new_manifest.keys() {
        let src = bundle_dir.join(rel);
        let dst = stage_root.join(rel);
        copy_entry(&src, &dst)?;
        sync_file_if_regular(&dst)?;
    }
    let staged_uninstall = stage_root.join(UNINSTALL_REL);
    copy_entry(&bundle_dir.join("uninstall.sh"), &staged_uninstall)?;
    fs::set_permissions(&staged_uninstall, Permissions::from_mode(0o755))?;
    sync_file_if_regular(&staged_uninstall)?;

    let staged_receipt = stage_root.join(RECEIPT_REL);
    if let Some(parent) = staged_receipt.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&staged_receipt, &new_sums_text)?;
    fs::set_permissions(&staged_receipt, Permissions::from_mode(0o644))?;
    sync_file_if_regular(&staged_receipt)?;

    // 6. Atomically move staged files into place; roll back cleanly on any failure.
    let mut touched: Vec<PathBuf> = Vec::new();
    let apply: Result<()> = (|| {
        for rel in new_manifest.keys() {
            let rel_path = PathBuf::from(rel);
            let dst = prefix.join(&rel_path);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            touched.push(rel_path.clone());
            fs::rename(stage_root.join(&rel_path), &dst)?;
        }
        let uninstall_rel = PathBuf::from(UNINSTALL_REL);
        touched.push(uninstall_rel.clone());
        fs::rename(&staged_uninstall, prefix.join(&uninstall_rel))?;

        let receipt_rel = PathBuf::from(RECEIPT_REL);
        touched.push(receipt_rel.clone());
        fs::rename(&staged_receipt, &receipt_path)?;
        Ok(())
    })();

    if let Err(err) = apply {
        restore_from_backup(prefix, backup_root, &touched);
        return Err(format!("Bundle upgrade failed and was rolled back: {err}").into());
    }

    // 7. Remove obsolete managed files and empty parent directories bottom-up.
    let obsolete: Vec<String> = old_manifest
        .keys()
        .filter(|rel| !new_manifest.contains_key(*rel))
        .cloned()
        .collect();
    for rel in &obsolete {
        let _ = fs::remove_file(prefix.join(rel));
    }
    remove_empty_dirs_under_share(prefix, &obsolete);
    Ok(())
}

fn replace_bundle(exe: &Path, prefix: &Path, archive: &Path, release: &Release<'_>) -> Result<()> {
    let running = fs::metadata("/proc/self/exe")?;
    let installed = fs::metadata(exe)?;
    if (running.dev(), running.ino()) != (installed.dev(), installed.ino()) {
        return Err("The installation changed; run the updated xdna-ctl again".into());
    }
    let top_dir = release.archive.trim_end_matches(".tar.gz");
    upgrade_prefix_from_archive(prefix, archive, top_dir)
}

pub(crate) fn run(current: &str, check_only: bool) -> Result<()> {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Err("Self-update is only available for the Linux x86-64 release".into());
    }
    let current_version = version(current)
        .ok_or("Self-update requires an installed stable release; this is a development build")?;
    let work = tempdir()?;
    let response = work.path().join("releases.json");
    download(RELEASES, &response)?;
    let releases: Value = serde_json::from_reader(File::open(response)?)?;
    let release = latest_release(&releases).ok_or("No stable Linux x86-64 binary release found")?;
    if release.version <= current_version {
        println!("xdna-ctl {current} is up to date.");
        return Ok(());
    }
    if check_only {
        println!(
            "xdna-ctl {} is available (installed: {current}).",
            release.tag
        );
        return Ok(());
    }

    let exe = env::current_exe()?;
    let (_lock, prefix, _receipt) = lock_install(&exe)?;
    let archive = work.path().join(&release.archive);
    let sums = work.path().join("SHA256SUMS");
    download(&format!("{DOWNLOADS}/{}/SHA256SUMS", release.tag), &sums)?;
    let sums = fs::read_to_string(sums)?;
    let (_, expected) = checksum_entry(&sums, &release.archive)?;
    download(
        &format!("{DOWNLOADS}/{}/{}", release.tag, release.archive),
        &archive,
    )?;
    if !sha256(&archive)?.eq_ignore_ascii_case(expected) {
        return Err("Release archive SHA-256 checksum mismatch".into());
    }
    replace_bundle(&exe, &prefix, &archive, &release)?;
    println!(
        "Updated ggml-xdna bundle from {current} to {}. Run '{} doctor' to verify.",
        release.tag,
        exe.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write_manifest(dir: &Path, rel_paths: &[&str]) -> String {
        let mut out = String::new();
        for rel in rel_paths {
            let hash = sha256(&dir.join(rel)).unwrap();
            out.push_str(&format!("{hash}  {rel}\n"));
        }
        out
    }

    fn build_synthetic_archive(
        work: &Path,
        top_dir: &str,
        files: &[(&str, &[u8], u32)],
        symlinks: &[(&str, &str)],
        catalog: (&str, &[u8]),
    ) -> PathBuf {
        let stage = work.join(top_dir);
        fs::create_dir_all(&stage).unwrap();
        let mut manifest_entries: Vec<String> = Vec::new();
        for (rel, content, mode) in files {
            let full = stage.join(rel);
            fs::create_dir_all(full.parent().unwrap()).unwrap();
            fs::write(&full, content).unwrap();
            fs::set_permissions(&full, Permissions::from_mode(*mode)).unwrap();
            manifest_entries.push((*rel).to_owned());
        }
        for (rel, target) in symlinks {
            let full = stage.join(rel);
            fs::create_dir_all(full.parent().unwrap()).unwrap();
            symlink(target, &full).unwrap();
            manifest_entries.push((*rel).to_owned());
        }
        let cat_dir = stage.join("share/ggml-xdna/kernels").join(catalog.0);
        fs::create_dir_all(&cat_dir).unwrap();
        fs::write(cat_dir.join("catalog.json"), catalog.1).unwrap();
        let cat_hash = sha256(&cat_dir.join("catalog.json")).unwrap();
        fs::write(
            cat_dir.join("SHA256SUMS"),
            format!("{cat_hash}  catalog.json\n"),
        )
        .unwrap();
        manifest_entries.push(format!(
            "share/ggml-xdna/kernels/{}/catalog.json",
            catalog.0
        ));
        manifest_entries.push(format!("share/ggml-xdna/kernels/{}/SHA256SUMS", catalog.0));

        let uninstall = stage.join("uninstall.sh");
        fs::write(&uninstall, b"#!/usr/bin/env bash\necho new-uninstall\n").unwrap();
        fs::set_permissions(&uninstall, Permissions::from_mode(0o755)).unwrap();

        let refs: Vec<&str> = manifest_entries.iter().map(String::as_str).collect();
        let sums = write_manifest(&stage, &refs);
        fs::write(stage.join("SHA256SUMS"), sums).unwrap();

        let archive = work.join(format!("{top_dir}.tar.gz"));
        let status = Command::new("tar")
            .args(["-C"])
            .arg(work)
            .args(["-czf"])
            .arg(&archive)
            .arg(top_dir)
            .status()
            .unwrap();
        assert!(status.success());
        archive
    }

    #[test]
    fn selects_the_highest_complete_stable_binary_release() {
        let release = |tag: &str, prerelease: bool, sums: bool| {
            let mut assets = vec![json!({"name": format!("ggml-xdna-{tag}-linux-x86_64.tar.gz")})];
            if sums {
                assets.push(json!({"name": "SHA256SUMS"}));
            }
            json!({"tag_name": tag, "prerelease": prerelease, "draft": false, "assets": assets})
        };
        let releases = json!([
            release("kernels-xdna2-m256-4x8-bfp16", false, true),
            release("v0.9.0", false, false),
            release("v0.9.1", true, true),
            release("v0.7.9", false, true),
            release("v0.7.10", false, true)
        ]);
        assert_eq!(latest_release(&releases).unwrap().tag, "v0.7.10");
    }

    #[test]
    fn requires_one_valid_checksum_for_the_expected_filename() {
        let hash = "a".repeat(64);
        let correct = format!("{hash}  expected.tar.gz\n");
        assert_eq!(
            checksum_entry(&correct, "expected.tar.gz").unwrap(),
            (0, hash.as_str())
        );
        assert!(checksum_entry(&correct, "other.tar.gz").is_err());
        assert!(checksum_entry(&correct.repeat(2), "expected.tar.gz").is_err());
        assert!(checksum_entry("oops  expected.tar.gz\n", "expected.tar.gz").is_err());
    }

    #[test]
    fn upgrades_full_bundle_removes_obsolete_catalog_and_preserves_symlinks() {
        let temp = tempdir().unwrap();
        let prefix = temp.path().join("prefix");
        let work = temp.path().join("work");
        fs::create_dir_all(&prefix).unwrap();
        fs::create_dir_all(&work).unwrap();

        // Populate a v0.8.0-style installed prefix.
        let old_files = [
            ("bin/xdna-ctl", b"\x7fELFold-ctl" as &[u8], 0o755u32),
            ("lib/libggml-xdna.so", b"\x7fELFold-lib", 0o755),
            (
                "share/ggml-xdna/kernels/wp08-m256-runtime/catalog.json",
                b"{\"v\":8}",
                0o644,
            ),
        ];
        let mut old_rels = vec![
            "bin/xdna-ctl",
            "lib/libggml-xdna.so",
            "bin/libggml-xdna.so",
            "share/ggml-xdna/kernels/wp08-m256-runtime/catalog.json",
        ];
        for (rel, content, mode) in old_files {
            let full = prefix.join(rel);
            fs::create_dir_all(full.parent().unwrap()).unwrap();
            fs::write(&full, content).unwrap();
            fs::set_permissions(&full, Permissions::from_mode(mode)).unwrap();
        }
        symlink("../lib/libggml-xdna.so", prefix.join("bin/libggml-xdna.so")).unwrap();
        let old_sums = write_manifest(&prefix, &old_rels);
        old_rels.clear();
        fs::write(prefix.join(RECEIPT_REL), old_sums).unwrap();
        fs::write(
            prefix.join(UNINSTALL_REL),
            b"#!/usr/bin/env bash\necho old\n",
        )
        .unwrap();

        // Build a synthetic v0.9.x bundle archive.
        let top_dir = "ggml-xdna-v0.9.1-linux-x86_64";
        let archive = build_synthetic_archive(
            &work,
            top_dir,
            &[
                ("bin/xdna-ctl", b"\x7fELFnew-ctl", 0o755),
                ("lib/libggml-xdna.so", b"\x7fELFnew-lib", 0o755),
            ],
            &[("bin/libggml-xdna.so", "../lib/libggml-xdna.so")],
            ("q4v3-dual4x4-v4-m512", b"{\"v\":9}"),
        );

        upgrade_prefix_from_archive(&prefix, &archive, top_dir).unwrap();

        assert_eq!(
            fs::read(prefix.join("bin/xdna-ctl")).unwrap(),
            b"\x7fELFnew-ctl"
        );
        assert_eq!(
            fs::read(prefix.join("lib/libggml-xdna.so")).unwrap(),
            b"\x7fELFnew-lib"
        );
        assert_eq!(
            fs::read_link(prefix.join("bin/libggml-xdna.so")).unwrap(),
            PathBuf::from("../lib/libggml-xdna.so")
        );
        assert!(prefix
            .join("share/ggml-xdna/kernels/q4v3-dual4x4-v4-m512/catalog.json")
            .is_file());
        assert!(!prefix
            .join("share/ggml-xdna/kernels/wp08-m256-runtime")
            .exists());
        assert!(fs::read_to_string(prefix.join(UNINSTALL_REL))
            .unwrap()
            .contains("new-uninstall"));

        // Verify the migrated receipt validates cleanly.
        let migrated =
            parse_manifest(&fs::read_to_string(prefix.join(RECEIPT_REL)).unwrap()).unwrap();
        for (rel, expected) in &migrated {
            verify_manifest_entry(&prefix, rel, expected).unwrap();
        }
    }

    #[test]
    fn aborts_without_changes_on_modified_file_or_unmanaged_collision() {
        let temp = tempdir().unwrap();
        let prefix = temp.path().join("prefix");
        let work = temp.path().join("work");
        fs::create_dir_all(prefix.join("bin")).unwrap();
        fs::create_dir_all(prefix.join("lib")).unwrap();
        fs::create_dir_all(prefix.join("share/ggml-xdna")).unwrap();
        fs::create_dir_all(&work).unwrap();

        fs::write(prefix.join("bin/xdna-ctl"), b"\x7fELFold-ctl").unwrap();
        fs::write(prefix.join("lib/libggml-xdna.so"), b"\x7fELFold-lib").unwrap();
        let sums = write_manifest(&prefix, &["bin/xdna-ctl", "lib/libggml-xdna.so"]);
        fs::write(prefix.join(RECEIPT_REL), &sums).unwrap();
        fs::write(prefix.join(UNINSTALL_REL), b"old-uninstall").unwrap();

        let top_dir = "ggml-xdna-v0.9.1-linux-x86_64";
        let archive = build_synthetic_archive(
            &work,
            top_dir,
            &[
                ("bin/xdna-ctl", b"\x7fELFnew-ctl", 0o755),
                ("lib/libggml-xdna.so", b"\x7fELFnew-lib", 0o755),
                ("bin/extra-tool", b"\x7fELFextra", 0o755),
            ],
            &[],
            ("q4v3-dual4x4-v4-m512", b"{\"v\":9}"),
        );

        // Case 1: unmanaged colliding file.
        fs::write(prefix.join("bin/extra-tool"), b"user-file").unwrap();
        let err = upgrade_prefix_from_archive(&prefix, &archive, top_dir)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unmanaged"));
        assert_eq!(
            fs::read(prefix.join("bin/xdna-ctl")).unwrap(),
            b"\x7fELFold-ctl"
        );
        assert_eq!(
            fs::read(prefix.join("bin/extra-tool")).unwrap(),
            b"user-file"
        );
        fs::remove_file(prefix.join("bin/extra-tool")).unwrap();

        // Case 2: locally modified managed file.
        fs::write(prefix.join("lib/libggml-xdna.so"), b"\x7fELFtampered").unwrap();
        let err = upgrade_prefix_from_archive(&prefix, &archive, top_dir)
            .unwrap_err()
            .to_string();
        assert!(err.contains("modified"));
        assert_eq!(
            fs::read(prefix.join("bin/xdna-ctl")).unwrap(),
            b"\x7fELFold-ctl"
        );
        assert_eq!(
            fs::read(prefix.join("lib/libggml-xdna.so")).unwrap(),
            b"\x7fELFtampered"
        );
        assert_eq!(fs::read_to_string(prefix.join(RECEIPT_REL)).unwrap(), sums);
    }
}
