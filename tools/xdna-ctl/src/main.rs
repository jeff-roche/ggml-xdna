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
  model --help                                 List, inspect, or launch local GGUF models
  completions bash                             Print the Bash completion script
  update [--check]                             Update xdna-ctl or check for a newer release
  --version                                    Show this executable's release version";
const BANKED: &str = include_str!("../../../assets/kernels/xdna2-m256-4x8-bfp16/SHA256SUMS");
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

fn resolve() -> Option<PathBuf> {
    let selection = std::env::var_os("GGML_XDNA_KERNEL_DIR").unwrap_or_else(|| "auto".into());
    catalog::candidates(&selection).into_iter().find(|path| {
        let Ok(bytes) = fs::read(path.join("catalog.json")) else {
            return false;
        };
        let Ok(meta) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return false;
        };
        let runtime = &meta["runtime_gemm"];
        if selection == "auto" && meta["compute_mode"] != "bfp16" {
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

fn check_catalog(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let checks = if [catalog::RELEASE_CATALOG, catalog::LEGACY_RELEASE_CATALOG]
        .into_iter()
        .any(|name| path.file_name() == Some(OsStr::new(name)))
    {
        BANKED
    } else {
        // The developer cache can have a newer parametric manifest for the same artifact.
        BANKED.split_once('\n').expect("banked artifact hashes").1
    };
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
        return Err("Release catalog checksum mismatch".into());
    }
    Ok(())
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
    println!(
        "Kernel catalog: {}",
        resolve().map_or_else(|| "not found".into(), |p| p.display().to_string())
    );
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
    check(
        "Kernel catalog",
        (|| {
            let path = resolve().ok_or("no kernel catalog found")?;
            check_catalog(&path)?;
            Ok(format!("{} (SHA-256 verified)", path.display()))
        })(),
    );
    check("Vulkan", radv_device());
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
