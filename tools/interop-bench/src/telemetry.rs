//! Power and energy per llama-bench workload.

use std::fs;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

const RAPL: &str = "/sys/class/powercap/intel-rapl:0";
const SAMPLE_INTERVAL: Duration = Duration::from_millis(50);

fn find_amdgpu_power_path() -> Option<PathBuf> {
    for card in fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let hwmon_dir = card.path().join("device/hwmon");
        let Ok(entries) = fs::read_dir(hwmon_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            if !fs::read_to_string(entry.path().join("name"))
                .is_ok_and(|name| name.trim() == "amdgpu")
            {
                continue;
            }
            for name in ["power1_average", "power1_input"] {
                let path = entry.path().join(name);
                if read_u64(&path).is_some() {
                    return Some(path);
                }
            }
        }
    }
    None
}

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

struct Measurement {
    start: Instant,
    end: Instant,
    tokens: u64,
    name: String,
    package_uj: Option<u64>,
}

fn read_measurements(
    stderr: impl BufRead,
    package: &Path,
    energy_range: Option<u64>,
) -> io::Result<Vec<Measurement>> {
    let mut measurements = Vec::new();
    let mut start = None;
    for line in stderr.lines() {
        let line = line?;
        let now = Instant::now();
        // Progress is emitted inside the timed run; the JSONL row follows synchronization.
        if line.starts_with("llama-bench: benchmark ")
            && (line.contains(": prompt run 1/1") || line.contains(": generation run 1/1"))
        {
            start = Some((now, read_u64(package)));
        } else if line.starts_with('{') {
            let row: serde_json::Value = serde_json::from_str(&line)?;
            let Some((begin, energy_start)) = start.take() else {
                return Err(io::Error::other("missing llama-bench progress marker"));
            };
            let prompt = row["n_prompt"].as_u64().unwrap_or_default();
            let decode = row["n_gen"].as_u64().unwrap_or_default();
            let name = if prompt > 0 {
                format!("pp{prompt}")
            } else {
                format!("tg{decode}")
            };
            let package_uj = energy_start
                .zip(read_u64(package))
                .and_then(|(before, after)| {
                    after
                        .checked_sub(before)
                        .or_else(|| energy_range?.checked_sub(before)?.checked_add(after))
                });
            measurements.push(Measurement {
                start: begin,
                end: now,
                tokens: prompt + decode,
                name,
                package_uj,
            });
        } else {
            eprintln!("{line}");
        }
    }
    Ok(measurements)
}

pub fn run_telemetry_sweep(
    llama_bench: &str,
    plugin_so: &str,
    model_path: &str,
    large_model: bool,
) -> Result<(), String> {
    let package = Path::new(RAPL).join("energy_uj");
    let energy_range = read_u64(&Path::new(RAPL).join("max_energy_range_uj"));
    let gpu_path = find_amdgpu_power_path();
    let gpu_label = gpu_path
        .as_ref()
        .and_then(|path| fs::read_to_string(path.with_file_name("power1_label")).ok());
    eprintln!(
        "[Telemetry] Package RAPL: {}; amdgpu hwmon: {} ({})",
        if read_u64(&package).is_some() {
            "available"
        } else {
            "unavailable"
        },
        gpu_path
            .as_deref()
            .and_then(Path::to_str)
            .unwrap_or("unavailable"),
        gpu_label.as_deref().map(str::trim).unwrap_or("no label"),
    );
    let (prompts, default_microbatch, workloads) = if large_model {
        ("512,2048", "128", 3)
    } else {
        ("512,2048,8192", "512", 4)
    };
    let microbatch = match std::env::var("GGML_XDNA_BENCH_UBATCH") {
        Ok(value) if value.parse::<u32>().is_ok_and(|size| (1..=512).contains(&size)) => value,
        Ok(_) => return Err("GGML_XDNA_BENCH_UBATCH must be between 1 and 512".into()),
        Err(std::env::VarError::NotPresent) => default_microbatch.into(),
        Err(err) => return Err(format!("GGML_XDNA_BENCH_UBATCH: {err}")),
    };
    let mut command = Command::new(llama_bench);
    command
        .env("GGML_BACKEND_PATH", plugin_so)
        .args([
            "-m",
            model_path,
            "-dev",
            "Vulkan0",
            "-ngl",
            "999",
            "-lm",
            "mmap",
            "-p",
            prompts,
            "-n",
            "128",
            "-b",
            "512",
            "-ub",
            &microbatch,
            "-r",
            "1",
            "--no-warmup",
            "--progress",
            "-o",
            "jsonl",
            "-oe",
            "jsonl",
        ]);
    if large_model {
        command.arg("-v");
    }
    let mut child = command
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to run llama-bench: {e}"))?;
    let (stop, stopped) = mpsc::channel::<()>();
    let sampler = thread::spawn(move || {
        let mut samples = Vec::new();
        if let Some(path) = gpu_path {
            loop {
                if let Some(uw) = read_u64(&path) {
                    samples.push((Instant::now(), uw as f64 / 1_000_000.0));
                }
                if !matches!(
                    stopped.recv_timeout(SAMPLE_INTERVAL),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
        }
        samples
    });
    let measurements = read_measurements(
        BufReader::new(child.stderr.take().unwrap()),
        &package,
        energy_range,
    );
    if measurements.is_err() {
        let _ = child.kill();
    }
    let status = child.wait();
    let _ = stop.send(());
    let samples = sampler.join().map_err(|_| "power sampler failed")?;
    let measurements = measurements.map_err(|e| format!("reading benchmark results: {e}"))?;
    let status = status.map_err(|e| format!("waiting for llama-bench: {e}"))?;
    if !status.success() || measurements.len() != workloads {
        return Err(format!(
            "llama-bench: {status}; {} workloads reported",
            measurements.len()
        ));
    }
    for measurement in measurements {
        let elapsed = (measurement.end - measurement.start).as_secs_f64();
        let tokens = measurement.tokens as f64;
        if let Some(uj) = measurement.package_uj {
            let joules = uj as f64 / 1_000_000.0;
            eprintln!(
                "[Telemetry] {} package RAPL: {:.2} W, {:.2} J, {:.4} J/token",
                measurement.name,
                joules / elapsed,
                joules,
                joules / tokens,
            );
        }
        let (watts, count) = samples
            .iter()
            .filter(|(when, _)| (measurement.start..=measurement.end).contains(when))
            .fold((0.0, 0), |(sum, count), (_, watts)| {
                (sum + watts, count + 1)
            });
        if count > 0 {
            let watts = watts / f64::from(count);
            let joules = watts * elapsed;
            eprintln!(
                "[Telemetry] {} amdgpu hwmon estimate: {:.2} W, {:.2} J, {:.4} J/token ({} samples)",
                measurement.name, watts, joules, joules / tokens, count,
            );
        }
    }
    Ok(())
}
