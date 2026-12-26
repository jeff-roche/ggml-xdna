mod bench;
mod models;
mod update;

use std::ffi::{CStr, OsStr, OsString};
use std::fs;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use xdna_driver::{
    catalog, sys::amdxdna_drm_query_clock, PowerMode, XdnaDevice, XdnaError, DEFAULT_DEVICE_PATH,
};

const USAGE: &str = "\
Usage: xdna-ctl <command>

  status                                       Show NPU status
  doctor                                       Check the installation
  set-power-mode <default|performance|turbo>   Change the NPU power mode
  model --help                                 List, inspect, benchmark, or launch local GGUF models
  bench <model> [options]                      Benchmark a model (alias for 'model bench')
  completions bash                             Print the Bash completion script
  update [--check]                             Update xdna-ctl or check for a newer release
  --version                                    Show this executable's release version";
const Q4V3_DUAL4X4_V4_M512: &str =
    include_str!("../../../assets/kernels/q4v3-dual4x4-v4-m512/SHA256SUMS");
const Q4_DUAL4X4_V4_M512: &str =
    include_str!("../../../assets/kernels/q4-dual4x4-v4-m512/SHA256SUMS");
const BFP16_DUAL4X4_V4_M512: &str =
    include_str!("../../../assets/kernels/bfp16-dual4x4-v4-m512/SHA256SUMS");
const MXFP4_DUAL4X4_V4_M512: &str =
    include_str!("../../../assets/kernels/mxfp4-dual4x4-v4-m512/SHA256SUMS");
const Q4V3_V4_M512: &str = include_str!("../../../assets/kernels/q4v3-4x8-v4-m512/SHA256SUMS");
const Q4_V4_M512: &str = include_str!("../../../assets/kernels/q4-4x8-v4-m512/SHA256SUMS");
const BFP16_V4_M512: &str = include_str!("../../../assets/kernels/bfp16-4x8-v4-m512/SHA256SUMS");
const LEGACY_BANKED: &str = include_str!("../../../assets/kernels/wp08-m256-runtime/SHA256SUMS");
const LEGACY_BFP16: &str = include_str!("../../../assets/kernels/bfp16-4x8/SHA256SUMS");
const BASH_COMPLETIONS: &str = include_str!("../completions/xdna-ctl.bash");
const RELEASE_VERSION: &str = match option_env!("GGML_XDNA_RELEASE_VERSION") {
    Some(version) => version,
    None => "dev",
};

#[derive(Debug, PartialEq, Eq)]
enum Action<'a> {
    Status,
    Doctor,
    SetPowerMode(PowerMode),
    Model(models::Action<'a>),
    Bench(bench::CommandAction<'a>),
    BashCompletions,
    Update { check_only: bool },
    Version,
    Help,
}

fn parse(args: &[OsString]) -> Result<Action<'_>, &'static str> {
    match args {
        [arg] if arg == "status" => Ok(Action::Status),
        [arg] if arg == "doctor" => Ok(Action::Doctor),
        [arg] if arg == "--version" || arg == "-V" => Ok(Action::Version),
        [arg] if arg == "update" => Ok(Action::Update { check_only: false }),
        [arg, flag] if arg == "update" && flag == "--check" => {
            Ok(Action::Update { check_only: true })
        }
        [arg] if arg == "-h" || arg == "--help" => Ok(Action::Help),
        [arg, mode] if arg == "set-power-mode" => match mode.to_str() {
            Some("default") => Ok(Action::SetPowerMode(PowerMode::Default)),
            Some("performance") => Ok(Action::SetPowerMode(PowerMode::Performance)),
            Some("turbo") => Ok(Action::SetPowerMode(PowerMode::Turbo)),
            _ => Err("Unknown power mode."),
        },
        [arg, rest @ ..] if arg == "model" => models::parse(rest).map(Action::Model),
        [arg, rest @ ..] if arg == "bench" => bench::parse(rest).map(Action::Bench),
        [arg, shell] if arg == "completions" && shell == "bash" => Ok(Action::BashCompletions),
        _ => Err("Invalid arguments."),
    }
}

fn power_label(mode: u8) -> String {
    let name = match mode {
        0 => "DEFAULT",
        1 => "LOW",
        2 => "MEDIUM",
        3 => "PERFORMANCE",
        4 => "TURBO",
        _ => "UNKNOWN",
    };
    format!("{name} ({mode})")
}

fn clock_label(clock: amdxdna_drm_query_clock) -> String {
    let name = clock
        .name
        .split(|byte| *byte == 0)
        .next()
        .unwrap_or_default();
    format!("{} MHz ({})", clock.freq_mhz, String::from_utf8_lossy(name))
}

fn doctor_line(ok: bool, check: &str, detail: &str) -> String {
    format!("[{}] {check}: {detail}", if ok { "OK" } else { "FAIL" })
}

fn resolve_from_candidates(selection: &OsStr, candidates: &[PathBuf]) -> Option<PathBuf> {
    let mut search = Vec::new();
    if selection == "auto" {
        for path in candidates {
            let root = if path.ends_with("kernels") {
                Some(path.as_path())
            } else {
                path.parent()
            };
            let Some(root) = root else { continue };
            for name in [
                catalog::Q4V3_DUAL4X4_CATALOG,
                catalog::Q4V3_RELEASE_CATALOG,
                catalog::Q4_DUAL4X4_CATALOG,
                catalog::Q4_RELEASE_CATALOG,
            ] {
                let candidate = root.join(name);
                if !search.contains(&candidate) {
                    search.push(candidate);
                }
            }
        }
    }
    for path in candidates {
        if !search.contains(path) {
            search.push(path.clone());
        }
    }
    search.into_iter().find(|path| {
        let Ok(bytes) = fs::read(path.join("catalog.json")) else {
            return false;
        };
        let Ok(meta) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return false;
        };
        let runtime = &meta["runtime_gemm"];
        let weight_mode = runtime.get("weight_mode").and_then(|v| v.as_str());
        if selection == "auto"
            && (meta["compute_mode"] != "bfp16" || !matches!(weight_mode, None | Some("q4v3")))
        {
            return false;
        }
        !runtime.is_object()
            || ["pdi", "insts"].iter().all(|key| {
                runtime[key]
                    .as_str()
                    .is_some_and(|name| path.join(name).is_file())
            })
    })
}

fn resolve(selection: &OsStr) -> Option<PathBuf> {
    resolve_from_candidates(selection, &catalog::candidates(selection))
}

fn check_catalog(path: &Path, checks: &str) -> Result<(), Box<dyn std::error::Error>> {
    let manifest = path.join("SHA256SUMS");
    let sums =
        fs::read_to_string(&manifest).map_err(|err| format!("{}: {err}", manifest.display()))?;
    if sums != checks {
        return Err(format!("{} does not match the release manifest", manifest.display()).into());
    }
    let mut child = Command::new("sha256sum")
        .args(["--check", "--status", "-"])
        .current_dir(path)
        .stdin(Stdio::piped())
        .spawn()?;
    child
        .stdin
        .take()
        .expect("piped sha256sum input")
        .write_all(checks.as_bytes())?;
    if !child.wait()?.success() {
        return Err(format!("{}: release catalog checksum mismatch", path.display()).into());
    }
    Ok(())
}

const PROMOTED_CATALOG_SPECS: [(&str, &str, &str); 7] = [
    (
        "q4v3-dual4x4-v4-m512 (Q4_K Dual-4x4)",
        catalog::Q4V3_DUAL4X4_CATALOG,
        Q4V3_DUAL4X4_V4_M512,
    ),
    (
        "q4-dual4x4-v4-m512 (Q4_0 Dual-4x4)",
        catalog::Q4_DUAL4X4_CATALOG,
        Q4_DUAL4X4_V4_M512,
    ),
    (
        "bfp16-dual4x4-v4-m512 (Q8_0 Dual-4x4)",
        catalog::BFP16_DUAL4X4_CATALOG,
        BFP16_DUAL4X4_V4_M512,
    ),
    (
        "mxfp4-dual4x4-v4-m512 (MXFP4 Dual-4x4)",
        catalog::MXFP4_DUAL4X4_CATALOG,
        MXFP4_DUAL4X4_V4_M512,
    ),
    (
        "q4v3-4x8-v4-m512 (Q4_K)",
        catalog::Q4V3_RELEASE_CATALOG,
        Q4V3_V4_M512,
    ),
    (
        "q4-4x8-v4-m512 (Q4_0)",
        catalog::Q4_RELEASE_CATALOG,
        Q4_V4_M512,
    ),
    (
        "bfp16-4x8-v4-m512 (Q8_0)",
        catalog::BFP16_RELEASE_CATALOG,
        BFP16_V4_M512,
    ),
];

fn promoted_catalogs(candidates: &[PathBuf]) -> Option<[PathBuf; 7]> {
    candidates
        .iter()
        .filter(|path| path.ends_with("kernels"))
        .find_map(|root| {
            let paths = PROMOTED_CATALOG_SPECS.map(|(_, name, _)| root.join(name));
            paths.iter().any(|p| p.is_dir()).then_some(paths)
        })
}

fn catalog_checks(candidates: &[PathBuf]) -> [(bool, String); 7] {
    let found = promoted_catalogs(candidates);
    std::array::from_fn(|i| {
        let (label, _, sums) = PROMOTED_CATALOG_SPECS[i];
        let path = found.as_ref().map(|paths| paths[i].clone());
        let result: Result<String, Box<dyn std::error::Error>> = path
            .ok_or_else(|| "no promoted catalogs found in the kernel search roots".into())
            .and_then(|path| {
                if !path.is_dir() {
                    return Err(format!("catalog not found at {}", path.display()).into());
                }
                check_catalog(&path, sums)?;
                Ok(format!("{} (SHA-256 verified)", path.display()))
            });
        match result {
            Ok(detail) => (true, doctor_line(true, label, &detail)),
            Err(err) => (false, doctor_line(false, label, &err.to_string())),
        }
    })
}

fn print_catalog_checks(selection: &OsStr) -> bool {
    let override_ok = if selection.is_empty() {
        println!("Kernel catalog override: native dispatch disabled");
        true
    } else if selection != "auto" {
        let result = resolve(selection)
            .ok_or_else(|| {
                format!(
                    "{}: catalog or runtime files missing",
                    selection.to_string_lossy()
                )
            })
            .and_then(|path| {
                let sums = match path.file_name().and_then(OsStr::to_str) {
                    Some(catalog::Q4V3_DUAL4X4_CATALOG) => Q4V3_DUAL4X4_V4_M512,
                    Some(catalog::Q4_DUAL4X4_CATALOG) => Q4_DUAL4X4_V4_M512,
                    Some(catalog::BFP16_DUAL4X4_CATALOG) => BFP16_DUAL4X4_V4_M512,
                    Some(catalog::MXFP4_DUAL4X4_CATALOG) => MXFP4_DUAL4X4_V4_M512,
                    Some(catalog::Q4V3_RELEASE_CATALOG) => Q4V3_V4_M512,
                    Some(catalog::Q4_RELEASE_CATALOG) => Q4_V4_M512,
                    Some(catalog::BFP16_RELEASE_CATALOG) => BFP16_V4_M512,
                    Some(catalog::RELEASE_CATALOG | catalog::LEGACY_RELEASE_CATALOG) => {
                        LEGACY_BANKED
                    }
                    Some("bfp16-4x8") => LEGACY_BFP16,
                    _ => return Ok(format!("{} (custom catalog)", path.display())),
                };
                check_catalog(&path, sums).map_err(|err| err.to_string())?;
                Ok(format!("{} (SHA-256 verified)", path.display()))
            });
        match result {
            Ok(detail) => {
                println!("{}", doctor_line(true, "Kernel catalog override", &detail));
                true
            }
            Err(detail) => {
                println!("{}", doctor_line(false, "Kernel catalog override", &detail));
                false
            }
        }
    } else {
        true
    };
    let checks = catalog_checks(&catalog::candidates(OsStr::new("auto")));
    for (_, message) in &checks {
        println!("{message}");
    }
    let ready = checks.iter().all(|(ok, _)| *ok);
    println!(
        "Auto-PDI readiness: {}",
        if ready {
            "ready for Q4_K, Q4_0, Q8_0, and MXFP4"
        } else {
            "one or more promoted catalogs unavailable or unverified"
        }
    );
    if selection == "auto" {
        ready
    } else {
        override_ok
    }
}

fn radv_device() -> Result<String, Box<dyn std::error::Error>> {
    use ash::{vk, Entry};
    // The loader library must remain live until the instance is destroyed.
    unsafe {
        let entry = Entry::load()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let result = instance.enumerate_physical_devices().map(|devices| {
            devices.into_iter().find_map(|device| {
                let mut driver = vk::PhysicalDeviceDriverProperties::default();
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                instance.get_physical_device_properties2(device, &mut props);
                let name = CStr::from_ptr(props.properties.device_name.as_ptr());
                (driver.driver_id == vk::DriverId::MESA_RADV)
                    .then(|| name.to_string_lossy().into_owned())
            })
        });
        instance.destroy_instance(None);
        result?.ok_or_else(|| "no Mesa RADV device found".into())
    }
}

fn status() -> Result<(), Box<dyn std::error::Error>> {
    let device = XdnaDevice::open_read_only(DEFAULT_DEVICE_PATH)?;
    println!("Device: {DEFAULT_DEVICE_PATH}");
    println!("Power mode: {}", power_label(device.power_mode()?));
    let clocks = device.query_clocks()?;
    println!("MP-NPU clock: {}", clock_label(clocks.mp_npu_clock));
    println!("H-Clock: {}", clock_label(clocks.h_clock));
    let selection = std::env::var_os("GGML_XDNA_KERNEL_DIR").unwrap_or_else(|| "auto".into());
    if selection == "auto" {
        println!(
            "Kernel catalog: {}",
            resolve(&selection).map_or_else(|| "not found".into(), |p| p.display().to_string())
        );
    }
    print_catalog_checks(&selection);
    Ok(())
}

fn doctor() -> bool {
    let mut passed = true;
    let mut check = |label: &str, result: Result<String, Box<dyn std::error::Error>>| {
        let (ok, detail) = match result {
            Ok(detail) => (true, detail),
            Err(err) => (false, err.to_string()),
        };
        println!("{}", doctor_line(ok, label, &detail));
        passed &= ok;
    };
    check(
        "NPU device",
        (|| {
            // Inference opens the node for read/write. The only ioctl here is GET.
            let device = XdnaDevice::open_default()?;
            let power = device.power_mode()?;
            let meta = fs::metadata(DEFAULT_DEVICE_PATH)?;
            Ok(format!(
                "{DEFAULT_DEVICE_PATH}, mode {:04o}, gid {}, power {}",
                meta.mode() & 0o777,
                meta.gid(),
                power_label(power)
            ))
        })(),
    );
    check(
        "Driver",
        (|| {
            let link = fs::read_link("/sys/class/accel/accel0/device/driver")?;
            if link.file_name() != Some(OsStr::new("amdxdna")) {
                return Err("accel0 is not bound to amdxdna".into());
            }
            Ok("amdxdna".into())
        })(),
    );
    check("Vulkan", radv_device());
    let selection = std::env::var_os("GGML_XDNA_KERNEL_DIR").unwrap_or_else(|| "auto".into());
    passed &= print_catalog_checks(&selection);
    let platform = fs::read_to_string("/sys/firmware/acpi/platform_profile").unwrap_or_default();
    let tuned = Command::new("tuned-adm")
        .arg("active")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_owned());
    println!(
        "Host profile: {}; {}",
        if platform.trim().is_empty() {
            "ACPI profile unavailable"
        } else {
            platform.trim()
        },
        tuned.as_deref().unwrap_or("tuned profile unavailable")
    );
    passed
}

fn sudo_command(exe: &str, args: &str) -> String {
    let exe = exe.replace('\'', "'\\''");
    format!("sudo -- '{exe}' {args}")
}

fn power_mode_sudo_command(exe: &str, mode: PowerMode) -> String {
    let mode = match mode {
        PowerMode::Default => "default",
        PowerMode::Performance => "performance",
        PowerMode::Turbo => "turbo",
    };
    sudo_command(exe, &format!("set-power-mode {mode}"))
}

fn set_power_mode(mode: PowerMode) -> Result<(), XdnaError> {
    let result = XdnaDevice::open_default().and_then(|device| device.set_power_mode(mode));
    if let Err(XdnaError::Open { source, .. } | XdnaError::Ioctl { source, .. }) = &result {
        if source.kind() == std::io::ErrorKind::PermissionDenied {
            eprintln!("Changing the NPU power mode requires root. Use the full executable path with sudo:");
            if let Ok(exe) = std::env::current_exe() {
                if let Some(exe) = exe.to_str() {
                    eprintln!("  {}", power_mode_sudo_command(exe, mode));
                }
            }
        }
    }
    result?;
    println!("NPU power mode set to {}", power_label(mode as u8));
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let result = match parse(&args) {
        Ok(Action::Status) => status(),
        Ok(Action::Doctor) => {
            return if doctor() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Ok(Action::SetPowerMode(mode)) => set_power_mode(mode).map_err(Into::into),
        Ok(Action::Model(action)) => models::execute(action).map_err(Into::into),
        Ok(Action::Bench(action)) => bench::execute(action).map_err(Into::into),
        Ok(Action::Update { check_only }) => update::run(RELEASE_VERSION, check_only),
        Ok(Action::Version) => {
            println!("xdna-ctl {RELEASE_VERSION}");
            return ExitCode::SUCCESS;
        }
        Ok(Action::BashCompletions) => std::io::stdout()
            .lock()
            .write_all(BASH_COMPLETIONS.as_bytes())
            .map_err(Into::into),
        Ok(Action::Help) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(err) => {
            eprintln!("{err}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if let Err(err) = result {
        eprintln!("xdna-ctl: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_actions_without_calling_hardware() {
        assert_eq!(parse(&["status".into()]), Ok(Action::Status));
        assert_eq!(parse(&["doctor".into()]), Ok(Action::Doctor));
        assert_eq!(
            parse(&["set-power-mode".into(), "turbo".into()]),
            Ok(Action::SetPowerMode(PowerMode::Turbo))
        );
        assert!(parse(&["set-power-mode".into(), "low".into()]).is_err());
        assert!(parse(&["doctor".into(), "extra".into()]).is_err());
        assert_eq!(
            parse(&["completions".into(), "bash".into()]),
            Ok(Action::BashCompletions)
        );
        assert!(parse(&["completions".into(), "zsh".into()]).is_err());
        assert_eq!(
            parse(&["update".into(), "--check".into()]),
            Ok(Action::Update { check_only: true })
        );
        assert_eq!(
            parse(&["bench".into(), "--help".into()]),
            Ok(Action::Bench(bench::CommandAction::Help))
        );
        assert_eq!(
            parse(&["bench".into(), "model.gguf".into(), "--compare".into()]),
            Ok(Action::Bench(bench::CommandAction::Run(bench::Options {
                model: OsStr::new("model.gguf"),
                compare: true,
                energy: false,
                trace: false,
                format: bench::OutputFormat::Auto,
                extra_args: vec![],
            })))
        );
    }

    #[test]
    fn format_status_and_doctor() {
        let mut clock = amdxdna_drm_query_clock {
            freq_mhz: 900,
            ..Default::default()
        };
        clock.name[..3].copy_from_slice(b"NPU");
        assert_eq!(clock_label(clock), "900 MHz (NPU)");
        assert_eq!(power_label(4), "TURBO (4)");
        assert_eq!(
            doctor_line(true, "Driver", "amdxdna"),
            "[OK] Driver: amdxdna"
        );
        assert_eq!(
            doctor_line(false, "Vulkan", "no device"),
            "[FAIL] Vulkan: no device"
        );
    }

    #[test]
    fn reports_all_promoted_catalogs_and_names_missing_catalogs() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("prefix/kernels");
        let other = temp.path().join("fallback/kernels");
        let q4v3_dual = root.join(catalog::Q4V3_DUAL4X4_CATALOG);
        let q4_dual = root.join(catalog::Q4_DUAL4X4_CATALOG);
        let q8_dual = root.join(catalog::BFP16_DUAL4X4_CATALOG);
        let mxfp4_dual = root.join(catalog::MXFP4_DUAL4X4_CATALOG);
        let q4v3 = root.join(catalog::Q4V3_RELEASE_CATALOG);
        let q4 = root.join(catalog::Q4_RELEASE_CATALOG);
        let q8 = root.join(catalog::BFP16_RELEASE_CATALOG);
        fs::create_dir_all(&q4v3_dual).unwrap();
        fs::create_dir_all(other.join(catalog::BFP16_RELEASE_CATALOG)).unwrap();
        let candidates = vec![root.join(catalog::RELEASE_CATALOG), root, other];
        assert_eq!(
            promoted_catalogs(&candidates),
            Some([
                q4v3_dual,
                q4_dual.clone(),
                q8_dual.clone(),
                mxfp4_dual.clone(),
                q4v3.clone(),
                q4.clone(),
                q8.clone(),
            ])
        );
        let checks = catalog_checks(&candidates);
        assert!(checks[0].1.contains("q4v3-dual4x4-v4-m512 (Q4_K Dual-4x4)"));
        assert!(
            !checks[3].0
                && checks[3]
                    .1
                    .contains("mxfp4-dual4x4-v4-m512 (MXFP4 Dual-4x4): catalog not found")
        );
        assert!(
            !checks[5].0
                && checks[5]
                    .1
                    .contains("q4-4x8-v4-m512 (Q4_0): catalog not found")
        );
        assert!(
            !checks[6].0
                && checks[6]
                    .1
                    .contains("bfp16-4x8-v4-m512 (Q8_0): catalog not found")
        );

        for dir in [&q4_dual, &q8_dual, &mxfp4_dual, &q4v3, &q4, &q8] {
            fs::create_dir(dir).unwrap();
        }
        let checks = catalog_checks(&candidates);
        assert!(checks[3].1.contains("mxfp4-dual4x4-v4-m512/SHA256SUMS"));
        assert!(checks[5].1.contains("q4-4x8-v4-m512/SHA256SUMS"));
        assert!(checks[6].1.contains("bfp16-4x8-v4-m512/SHA256SUMS"));
    }

    #[test]
    fn auto_resolve_prefers_promoted_v4_m512_catalog() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("share/ggml-xdna/kernels");
        let q4v3 = root.join(catalog::Q4V3_RELEASE_CATALOG);
        let q4v3_dual = root.join(catalog::Q4V3_DUAL4X4_CATALOG);
        for dir in [&q4v3, &q4v3_dual] {
            fs::create_dir_all(dir).unwrap();
            fs::write(
                dir.join("catalog.json"),
                r#"{"compute_mode":"bfp16","runtime_gemm":{"weight_mode":"q4v3","pdi":"a.pdi","insts":"a.bin"}}"#,
            )
            .unwrap();
            fs::write(dir.join("a.pdi"), b"pdi").unwrap();
            fs::write(dir.join("a.bin"), b"insts").unwrap();
        }
        let candidates = vec![root.join(catalog::RELEASE_CATALOG), root];
        assert_eq!(
            resolve_from_candidates(OsStr::new("auto"), &candidates),
            Some(q4v3_dual)
        );
    }

    #[test]
    fn checks_manifest_against_release_and_verifies_payload() {
        const SUMS: &str =
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  payload\n";
        let directory = tempfile::tempdir().unwrap();
        fs::write(directory.path().join("SHA256SUMS"), SUMS).unwrap();
        let payload = directory.path().join("payload");
        fs::write(&payload, b"abc").unwrap();
        assert!(check_catalog(directory.path(), SUMS).is_ok());
        fs::write(&payload, b"changed").unwrap();
        assert!(check_catalog(directory.path(), SUMS)
            .unwrap_err()
            .to_string()
            .contains("checksum mismatch"));
        fs::write(directory.path().join("SHA256SUMS"), "").unwrap();
        assert!(check_catalog(directory.path(), SUMS)
            .unwrap_err()
            .to_string()
            .contains("release manifest"));
    }

    #[test]
    fn power_mode_hint_quotes_the_installed_executable() {
        assert_eq!(
            power_mode_sudo_command("/home/user/.local/bin/xdna-ctl", PowerMode::Turbo),
            "sudo -- '/home/user/.local/bin/xdna-ctl' set-power-mode turbo"
        );
        assert_eq!(
            power_mode_sudo_command("/opt/user's tools/xdna-ctl", PowerMode::Default),
            "sudo -- '/opt/user'\\''s tools/xdna-ctl' set-power-mode default"
        );
    }
}
