//! Package power and Joules/token telemetry harness reading
//! `/sys/class/powercap/intel-rapl` and `amdgpu` hwmon sensors.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn find_rapl_energy_path() -> Option<PathBuf> {
    let p = PathBuf::from("/sys/class/powercap/intel-rapl:0/energy_uj");
    if p.exists() && fs::read_to_string(&p).is_ok() {
        return Some(p);
    }
    None
}

fn find_amdgpu_power_path() -> Option<PathBuf> {
    for card in 0..4 {
        let hwmon_dir = PathBuf::from(format!("/sys/class/drm/card{card}/device/hwmon"));
        if let Ok(entries) = fs::read_dir(hwmon_dir) {
            for entry in entries.flatten() {
                for name in ["power1_average", "power1_input"] {
                    let cand = entry.path().join(name);
                    if cand.exists() && fs::read_to_string(&cand).is_ok() {
                        return Some(cand);
                    }
                }
            }
        }
    }
    None
}

fn read_u64(path: &PathBuf) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// Runs `llama-bench` on `model_path` while sampling package/iGPU power and
/// prints average Watts and Joules/token.
pub fn run_telemetry_sweep(llama_bench: &str, plugin_so: &str, model_path: &str) -> Result<(), String> {
    let rapl_path = find_rapl_energy_path();
    let gpu_path = find_amdgpu_power_path();
    println!(
        "[Telemetry] Sensors: RAPL={:?}, amdgpu_hwmon={:?}",
        rapl_path, gpu_path
    );

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let gpu_bg = gpu_path.clone();

    let sampler = thread::spawn(move || {
        let mut watts = Vec::new();
        while !stop_bg.load(Ordering::Relaxed) {
            if let Some(ref p) = gpu_bg {
                if let Some(uw) = read_u64(p) {
                    watts.push(uw as f64 / 1_000_000.0);
                }
            }
            thread::sleep(Duration::from_millis(50));
        }
        watts
    });

    let e0 = rapl_path.as_ref().and_then(read_u64);
    let t0 = Instant::now();

    let output = Command::new(llama_bench)
        .env("GGML_BACKEND_PATH", plugin_so)
        .args(["-m", model_path, "-p", "512,2048", "-n", "128", "-r", "1"])
        .output()
        .map_err(|e| format!("failed to run llama-bench: {e}"))?;

    let elapsed_s = t0.elapsed().as_secs_f64();
    let e1 = rapl_path.as_ref().and_then(read_u64);
    stop.store(true, Ordering::Relaxed);
    let gpu_samples = sampler.join().unwrap_or_default();

    println!("{}", String::from_utf8_lossy(&output.stdout));
    if !output.status.success() {
        return Err(format!(
            "llama-bench failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }

    let total_tokens = (512 + 2048 + 128) as f64;
    if let (Some(u0), Some(u1)) = (e0, e1) {
        let joules = (u1.saturating_sub(u0)) as f64 / 1_000_000.0;
        println!(
            "[Telemetry] RAPL Package: {:.2} W avg, {:.2} J total ({:.4} J/token over {:.1}s)",
            joules / elapsed_s,
            joules,
            joules / total_tokens,
            elapsed_s
        );
    }
    if !gpu_samples.is_empty() {
        let avg_w = gpu_samples.iter().sum::<f64>() / (gpu_samples.len() as f64);
        let joules = avg_w * elapsed_s;
        println!(
            "[Telemetry] amdgpu hwmon: {:.2} W avg ({} samples), {:.2} J est ({:.4} J/token)",
            avg_w,
            gpu_samples.len(),
            joules,
            joules / total_tokens
        );
    }

    Ok(())
}
