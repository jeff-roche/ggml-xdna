use serde_json::Value;
use std::env;
use std::fs::{self, File, Permissions};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::{tempdir, tempdir_in, NamedTempFile};

const RELEASES: &str = "https://api.github.com/repos/jeff-roche/ggml-xdna/releases?per_page=30";
const DOWNLOADS: &str = "https://github.com/jeff-roche/ggml-xdna/releases/download";
const CLI: &str = "bin/xdna-ctl";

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
    Ok(hash.into())
}

struct InstallLock(PathBuf);

impl Drop for InstallLock {
    fn drop(&mut self) {
        if let Err(err) = fs::remove_dir(&self.0) {
            eprintln!("xdna-ctl: Could not remove {}: {err}", self.0.display());
        }
    }
}

fn lock_install(exe: &Path) -> Result<(InstallLock, PathBuf)> {
    if exe.file_name() != Some("xdna-ctl".as_ref()) {
        return Err("Run update from the installed xdna-ctl executable".into());
    }
    let bin = exe
        .parent()
        .filter(|bin| bin.file_name() == Some("bin".as_ref()))
        .ok_or("Run update from the installed release, not from a source build")?;
    let receipt = bin.join("../share/ggml-xdna/installed-files.sha256");
    if !receipt.is_file() {
        return Err(
            "No installation receipt found. Install the release with install.sh first.".into(),
        );
    }
    let lock = bin.join("../share/ggml-xdna/.install-lock");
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
    Ok((InstallLock(lock), receipt))
}

fn extract_cli(archive: &Path, release: &Release<'_>, staged: &mut NamedTempFile) -> Result<()> {
    let top = release.archive.trim_end_matches(".tar.gz");
    let member = format!("{top}/{CLI}");
    let status = Command::new("tar")
        .args([
            "--extract",
            "--to-stdout",
            "--gzip",
            "--occurrence=1",
            "--file",
        ])
        .arg(archive)
        .arg("--")
        .arg(&member)
        .stdout(staged.as_file().try_clone()?)
        .status()?;
    if !status.success() {
        return Err(format!("Cannot extract {member}").into());
    }
    let mut magic = [0; 4];
    File::open(staged.path())?.read_exact(&mut magic)?;
    if &magic != b"\x7fELF" {
        return Err("The downloaded executable is not an ELF binary".into());
    }
    staged
        .as_file()
        .set_permissions(Permissions::from_mode(0o755))?;
    staged.as_file().sync_all()?;
    Ok(())
}

fn replace_cli(exe: &Path, receipt: &Path, archive: &Path, release: &Release<'_>) -> Result<()> {
    let running = fs::metadata("/proc/self/exe")?;
    let installed = fs::metadata(exe)?;
    if (running.dev(), running.ino()) != (installed.dev(), installed.ino()) {
        return Err("The installation changed; run the updated xdna-ctl again".into());
    }
    let original = fs::read_to_string(receipt)?;
    let (index, original_hash) = checksum_entry(&original, CLI)?;
    if !sha256(exe)?.eq_ignore_ascii_case(original_hash) {
        return Err("The installed executable differs from the installation receipt".into());
    }

    let bin = exe.parent().ok_or("No executable directory")?;
    let mut staged = NamedTempFile::new_in(bin)?;
    extract_cli(archive, release, &mut staged)?;
    let new_hash = sha256(staged.path())?;
    let mut updated_receipt =
        NamedTempFile::new_in(receipt.parent().ok_or("No receipt directory")?)?;
    for (line_index, line) in original.lines().enumerate() {
        if line_index == index {
            writeln!(updated_receipt, "{new_hash}  {CLI}")?;
        } else {
            writeln!(updated_receipt, "{line}")?;
        }
    }
    updated_receipt
        .as_file()
        .set_permissions(fs::metadata(receipt)?.permissions())?;
    updated_receipt.as_file().sync_all()?;

    // Keep the original inode until both atomic renames have succeeded.
    let backup = tempdir_in(bin)?;
    let old = backup.path().join("xdna-ctl");
    fs::hard_link(exe, &old)?;
    staged.persist(exe)?;
    if let Err(err) = updated_receipt.persist(receipt) {
        if let Err(rollback) = fs::rename(&old, exe) {
            let backup = backup.keep();
            return Err(format!(
                "Could not update the receipt ({err}) or restore the executable ({rollback}); backup is in {}",
                backup.display()
            )
            .into());
        }
        return Err(err.into());
    }
    Ok(())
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
    let (_lock, receipt) = lock_install(&exe)?;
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
    replace_cli(&exe, &receipt, &archive, &release)?;
    println!("Updated xdna-ctl from {current} to {}.", release.tag);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
}
