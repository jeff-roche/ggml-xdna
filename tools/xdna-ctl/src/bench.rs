use crate::models;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, BufRead, BufReader};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

pub(crate) const USAGE: &str = "\
Usage: xdna-ctl model bench <model|-hf repo[:q]> [options] [-- llama-bench args]
       xdna-ctl bench <model|-hf repo[:q]> [options] [-- llama-bench args]

Run the bundled llama-bench with XDNA-ready defaults (-dev VulkanN -ngl 99
-b 512 -ub 512 -p 512,2048 -n 128) or compare stock Vulkan vs. XDNA hybrid.

Options:
  --compare          Run same-build stock Vulkan vs. XDNA hybrid and print deltas
  --energy           Sample AMDGPU hwmon PPT power and report J/token
  --trace            Report kernel catalog, NPU dispatches/warnings, PRIME, and PSS
  --markdown, --md   Format summary as a GitHub-flavored Markdown table
  --json             Format summary as machine-readable JSON
  -h, --help         Show this help message

Any extra arguments after <model> or '--' are passed through to llama-bench
(for example: -- -r 1 --no-warmup -p 512,2048 -n 128).";

const SAMPLE_INTERVAL: Duration = Duration::from_millis(50);
const DEFAULT_MAX_BO_GB: u64 = 18;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const KIB_PER_GIB: f64 = 1024.0 * 1024.0;

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CommandAction<'a> {
    Help,
    Run(Options<'a>),
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputFormat {
    #[default]
    Auto,
    Markdown,
    Json,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Options<'a> {
    pub model: models::ModelSource<'a>,
    pub compare: bool,
    pub energy: bool,
    pub trace: bool,
    pub format: OutputFormat,
    pub extra_args: Vec<&'a OsStr>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    Default,
    Stock,
    Hybrid,
}

impl BenchMode {
    fn label(self) -> &'static str {
        match self {
            Self::Default | Self::Hybrid => "hybrid",
            Self::Stock => "stock",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct EnergySensor {
    path: PathBuf,
    label: String,
}

#[derive(Debug, Clone, PartialEq)]
struct EnergyMetrics {
    avg_watts: f64,
    joules: f64,
    j_per_token: f64,
    samples: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct WorkloadResult {
    n_prompt: u64,
    n_gen: u64,
    n_depth: u64,
    n_batch: u64,
    n_ubatch: u64,
    repetitions: u64,
    avg_ns: u64,
    avg_ts: f64,
    stddev_ts: f64,
    energy: Option<EnergyMetrics>,
    npu_dispatches: u64,
}

impl WorkloadResult {
    fn base_label(&self) -> String {
        let core = match (self.n_prompt, self.n_gen) {
            (p, g) if p > 0 && g > 0 => format!("pg{p},{g}"),
            (p, _) if p > 0 => format!("pp{p}"),
            (_, g) => format!("tg{g}"),
        };
        if self.n_depth > 0 {
            format!("{core} @ d{}", self.n_depth)
        } else {
            core
        }
    }

    fn key(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.n_prompt,
            self.n_gen,
            self.n_depth,
            self.n_batch,
            self.n_ubatch,
        )
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct RunDiagnostics {
    catalog: Option<String>,
    total_npu_dispatches: u64,
    warning_count: u64,
    fallback_count: u64,
    error_count: u64,
    warnings: Vec<String>,
    peak_prime_mapped_bytes: Option<u64>,
    prime_cap_bytes: Option<u64>,
    peak_pss_kib: Option<u64>,
}

impl RunDiagnostics {
    fn peak_prime_with_reserves(&self, budget_bytes: u64) -> Option<u64> {
        let mapped = self.peak_prime_mapped_bytes?;
        let reserves = self
            .prime_cap_bytes
            .filter(|&cap| cap > 0 && cap <= budget_bytes)
            .map_or(0, |cap| budget_bytes - cap);
        Some(mapped.saturating_add(reserves))
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
struct RunReport {
    model_type: Option<String>,
    gpu_info: Option<String>,
    build_commit: Option<String>,
    workloads: Vec<WorkloadResult>,
    diagnostics: RunDiagnostics,
}

#[derive(Debug, Clone, PartialEq)]
struct ComparisonRow {
    label: String,
    stock_ts: Option<f64>,
    hybrid_ts: Option<f64>,
    throughput_delta_pct: Option<f64>,
    stock_j_per_token: Option<f64>,
    hybrid_j_per_token: Option<f64>,
    energy_delta_pct: Option<f64>,
    hybrid_npu_dispatches: Option<u64>,
}

pub(crate) fn parse(args: &[OsString]) -> Result<CommandAction<'_>, &'static str> {
    if args.is_empty() {
        return Ok(CommandAction::Help);
    }

    let mut model: Option<models::ModelSource<'_>> = None;
    let mut compare = false;
    let mut energy = false;
    let mut trace = false;
    let mut format = OutputFormat::Auto;
    let mut extra_args = Vec::new();

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == "--" {
            extra_args.extend(iter.map(OsString::as_os_str));
            break;
        }
        if arg == "-h" || arg == "--help" {
            return Ok(CommandAction::Help);
        }
        if arg == "--compare" {
            compare = true;
        } else if arg == "--energy" {
            energy = true;
        } else if arg == "--trace" {
            trace = true;
        } else if arg == "--json" {
            if format == OutputFormat::Markdown {
                return Err("Cannot combine --json and --markdown.");
            }
            format = OutputFormat::Json;
        } else if arg == "--markdown" || arg == "--md" {
            if format == OutputFormat::Json {
                return Err("Cannot combine --json and --markdown.");
            }
            format = OutputFormat::Markdown;
        } else if model.is_none() {
            if let Some(inline_spec) = models::parse_hf_flag(arg.as_os_str()) {
                let spec = match inline_spec {
                    Some(spec) => spec,
                    None => iter
                        .next()
                        .map(OsString::as_os_str)
                        .filter(|s| !s.is_empty())
                        .ok_or("Missing repository spec after -hf.")?,
                };
                model = Some(models::ModelSource::HuggingFace(spec));
            } else if arg.as_encoded_bytes().starts_with(b"-") {
                return Err(
                    "Unknown bench option. Pass llama-bench flags after '--' or see 'xdna-ctl bench --help'.",
                );
            } else {
                model = Some(models::ModelSource::Local(arg.as_os_str()));
            }
        } else {
            extra_args.push(arg.as_os_str());
        }
    }

    let Some(model) = model else {
        return Err("Missing model. See 'xdna-ctl bench --help'.");
    };

    Ok(CommandAction::Run(Options {
        model,
        compare,
        energy,
        trace,
        format,
        extra_args,
    }))
}

fn has_flag(args: &[&OsStr], short: &str, long: &str) -> bool {
    args.iter().any(|arg| {
        let Some(s) = arg.to_str() else {
            return false;
        };
        s == short
            || s == long
            || s.strip_prefix(short)
                .is_some_and(|rest| rest.starts_with('='))
            || s.strip_prefix(long)
                .is_some_and(|rest| rest.starts_with('='))
    })
}

fn build_llama_bench_args(
    target: &models::ResolvedModelTarget,
    vulkan_device: &str,
    extra_args: &[&OsStr],
    structured: bool,
) -> Vec<OsString> {
    let mut args = Vec::new();
    if !has_flag(extra_args, "-dev", "--device") {
        args.push(OsString::from("-dev"));
        args.push(OsString::from(vulkan_device));
    }
    if !has_flag(extra_args, "-ngl", "--n-gpu-layers") {
        args.push(OsString::from("-ngl"));
        args.push(OsString::from("99"));
    }
    if !has_flag(extra_args, "-b", "--batch-size") {
        args.push(OsString::from("-b"));
        args.push(OsString::from("512"));
    }
    if !has_flag(extra_args, "-ub", "--ubatch-size") {
        args.push(OsString::from("-ub"));
        args.push(OsString::from("512"));
    }
    if !has_flag(extra_args, "-p", "--n-prompt") {
        args.push(OsString::from("-p"));
        args.push(OsString::from("512,2048"));
    }
    if !has_flag(extra_args, "-n", "--n-gen") {
        args.push(OsString::from("-n"));
        args.push(OsString::from("128"));
    }
    target.push_args(&mut args);
    args.extend(extra_args.iter().map(|arg| (*arg).to_os_string()));
    if structured {
        // Place structured output flags last so llama-bench always emits JSONL + progress.
        args.push(OsString::from("--progress"));
        args.push(OsString::from("-o"));
        args.push(OsString::from("jsonl"));
        args.push(OsString::from("-oe"));
        args.push(OsString::from("jsonl"));
    }
    args
}

fn apply_mode_env(command: &mut Command, mode: BenchMode, trace: bool) {
    match mode {
        BenchMode::Default => {
            if env::var_os("GGML_XDNA_KERNEL_DIR").is_none()
                && env::var_os("GGML_XDNA_DISABLE_SHARED").is_none()
            {
                command.env("GGML_XDNA_KERNEL_DIR", "auto");
            }
        }
        BenchMode::Stock => {
            command.env("GGML_XDNA_DISABLE_SHARED", "1");
            command.env("GGML_XDNA_REPACK", "0");
            command.env("GGML_XDNA_KERNEL_DIR", "");
        }
        BenchMode::Hybrid => {
            command.env_remove("GGML_XDNA_DISABLE_SHARED");
            command.env("GGML_XDNA_REPACK", "1");
            let keep_custom = env::var_os("GGML_XDNA_KERNEL_DIR").is_some_and(|v| !v.is_empty());
            if !keep_custom {
                command.env("GGML_XDNA_KERNEL_DIR", "auto");
            }
        }
    }
    if trace {
        command.env("GGML_XDNA_TRACE", "1");
    }
}

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn find_amdgpu_power_sensor() -> Option<EnergySensor> {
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
                    let label = fs::read_to_string(entry.path().join("power1_label"))
                        .ok()
                        .map(|s| s.trim().to_owned())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "PPT".to_owned());
                    return Some(EnergySensor { path, label });
                }
            }
        }
    }
    None
}

fn parse_pss_kib(contents: &str) -> Option<u64> {
    contents.lines().find_map(|line| {
        let rest = line.strip_prefix("Pss:")?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

fn read_process_pss_kib(pid: u32) -> Option<u64> {
    let contents = fs::read_to_string(format!("/proc/{pid}/smaps_rollup")).ok()?;
    parse_pss_kib(&contents)
}

fn parse_dispatch_count(line: &str) -> Option<u64> {
    let before = line.split(" dispatches").next()?;
    if before.len() == line.len() {
        return None;
    }
    before.split_whitespace().last()?.parse().ok()
}

fn parse_prime_window(line: &str) -> Option<(u64, u64)> {
    let rest = line.split("PRIME window: ").nth(1)?;
    let (used_str, tail) = rest.split_once(" of ")?;
    let cap_str = tail.split_whitespace().next()?;
    Some((used_str.trim().parse().ok()?, cap_str.trim().parse().ok()?))
}

fn max_bo_budget_bytes() -> u64 {
    let gb = env::var("GGML_XDNA_MAX_BO_GB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&gb| gb > 0)
        .unwrap_or(DEFAULT_MAX_BO_GB);
    gb.saturating_mul(1024 * 1024 * 1024)
}

struct PendingWindow {
    start: Instant,
    start_watts: Option<f64>,
}

struct ParsedRow {
    workload: WorkloadResult,
    window: Option<(Instant, Instant, Option<f64>, Option<f64>)>,
}

fn parse_stderr_stream<R: BufRead>(
    reader: R,
    power_path: Option<&Path>,
    mut on_progress: impl FnMut(&str),
) -> io::Result<(RunReport, Vec<ParsedRow>, Vec<String>)> {
    let mut report = RunReport::default();
    let mut rows = Vec::new();
    let mut tail_lines: Vec<String> = Vec::new();

    let mut current_window: Option<PendingWindow> = None;
    let mut in_measured_run = false;
    let mut current_dispatches: u64 = 0;

    for line in reader.lines() {
        let line = line?;
        let now = Instant::now();

        if let Some(catalog) = line.strip_prefix("[ggml-xdna] kernel catalog: ") {
            report.diagnostics.catalog = Some(catalog.trim().to_owned());
            continue;
        }
        if let Some((used, cap)) = parse_prime_window(&line) {
            report.diagnostics.peak_prime_mapped_bytes = Some(
                report
                    .diagnostics
                    .peak_prime_mapped_bytes
                    .map_or(used, |prev| prev.max(used)),
            );
            report.diagnostics.prime_cap_bytes = Some(cap);
            continue;
        }
        if line.starts_with("[ggml-xdna] NPU prefill ")
            || line.starts_with("[ggml-xdna] native MemTile SwiGLU ")
        {
            let count = parse_dispatch_count(&line).unwrap_or(1);
            report.diagnostics.total_npu_dispatches = report
                .diagnostics
                .total_npu_dispatches
                .saturating_add(count);
            if in_measured_run {
                current_dispatches = current_dispatches.saturating_add(count);
            }
            continue;
        }
        if line.starts_with("[ggml-xdna] WARN:") {
            report.diagnostics.warning_count += 1;
            if line.contains("using Vulkan") {
                report.diagnostics.fallback_count += 1;
            }
            if report.diagnostics.warnings.len() < 16 {
                report.diagnostics.warnings.push(line.clone());
            }
            continue;
        }
        if line.starts_with("[ggml-xdna] ERROR:") {
            report.diagnostics.error_count += 1;
            if report.diagnostics.warnings.len() < 16 {
                report.diagnostics.warnings.push(line.clone());
            }
            continue;
        }

        if line.starts_with("llama-bench: benchmark ") {
            if line.ends_with(": starting") {
                current_window = None;
                in_measured_run = false;
                current_dispatches = 0;
                on_progress(&line);
            } else if (line.contains(": prompt run 1/") || line.contains(": generation run 1/"))
                && current_window.is_none()
            {
                let start_watts = power_path
                    .and_then(read_u64)
                    .map(|uw| uw as f64 / 1_000_000.0);
                current_window = Some(PendingWindow {
                    start: now,
                    start_watts,
                });
                in_measured_run = true;
            }
            continue;
        }

        if line.starts_with('{') {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&line) {
                if value.get("avg_ts").is_some() && value.get("n_prompt").is_some() {
                    if report.model_type.is_none() {
                        report.model_type = value["model_type"].as_str().map(str::to_owned);
                    }
                    if report.gpu_info.is_none() {
                        report.gpu_info = value["gpu_info"].as_str().map(str::to_owned);
                    }
                    if report.build_commit.is_none() {
                        report.build_commit = value["build_commit"].as_str().map(str::to_owned);
                    }
                    let repetitions = value["samples_ns"]
                        .as_array()
                        .map(|arr| arr.len().max(1) as u64)
                        .unwrap_or(1);
                    let end_watts = power_path
                        .and_then(read_u64)
                        .map(|uw| uw as f64 / 1_000_000.0);
                    let window = current_window
                        .take()
                        .map(|w| (w.start, now, w.start_watts, end_watts));
                    in_measured_run = false;
                    let workload = WorkloadResult {
                        n_prompt: value["n_prompt"].as_u64().unwrap_or(0),
                        n_gen: value["n_gen"].as_u64().unwrap_or(0),
                        n_depth: value["n_depth"].as_u64().unwrap_or(0),
                        n_batch: value["n_batch"].as_u64().unwrap_or(0),
                        n_ubatch: value["n_ubatch"].as_u64().unwrap_or(0),
                        repetitions,
                        avg_ns: value["avg_ns"].as_u64().unwrap_or(0),
                        avg_ts: value["avg_ts"].as_f64().unwrap_or(0.0),
                        stddev_ts: value["stddev_ts"].as_f64().unwrap_or(0.0),
                        energy: None,
                        npu_dispatches: current_dispatches,
                    };
                    current_dispatches = 0;
                    rows.push(ParsedRow { workload, window });
                    continue;
                }
            }
        }

        if !line.trim().is_empty() {
            if tail_lines.len() >= 32 {
                tail_lines.remove(0);
            }
            tail_lines.push(line);
        }
    }

    Ok((report, rows, tail_lines))
}

fn compute_energy(
    samples: &[(Instant, f64)],
    window: (Instant, Instant, Option<f64>, Option<f64>),
    total_tokens: u64,
) -> Option<EnergyMetrics> {
    if total_tokens == 0 {
        return None;
    }
    let (start, end, start_watts, end_watts) = window;
    let elapsed_s = end.saturating_duration_since(start).as_secs_f64();
    if elapsed_s <= 0.0 {
        return None;
    }

    let (mut sum, mut count) = samples
        .iter()
        .filter(|(when, _)| *when >= start && *when <= end)
        .fold((0.0_f64, 0_usize), |(acc, n), (_, watts)| {
            (acc + watts, n + 1)
        });

    // If a short workload finished between 50 ms ticks, use the start/end readings.
    if count == 0 {
        for watts in [start_watts, end_watts].into_iter().flatten() {
            sum += watts;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let avg_watts = sum / count as f64;
    let joules = avg_watts * elapsed_s;
    let j_per_token = joules / total_tokens as f64;
    Some(EnergyMetrics {
        avg_watts,
        joules,
        j_per_token,
        samples: count,
    })
}

fn run_structured_arm(
    executable: &Path,
    target: &models::ResolvedModelTarget,
    vulkan_device: &str,
    extra_args: &[&OsStr],
    mode: BenchMode,
    sensor: Option<&EnergySensor>,
    trace: bool,
) -> io::Result<RunReport> {
    let sample_pss = trace;
    let bench_args = build_llama_bench_args(target, vulkan_device, extra_args, true);
    let mut command = Command::new(executable);
    command.args(&bench_args);
    apply_mode_env(&mut command, mode, trace);

    let mut child = command
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            io::Error::new(
                err.kind(),
                format!(
                    "Cannot start {}: {err}. Install the ggml-xdna bundle or put the patched llama-bench on PATH.",
                    executable.display()
                ),
            )
        })?;

    let child_pid = child.id();
    let sampler_power_path = sensor.map(|s| s.path.clone());
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let sampler = thread::spawn(move || {
        let mut power_samples = Vec::new();
        let mut peak_pss_kib: Option<u64> = None;
        if sampler_power_path.is_some() || sample_pss {
            loop {
                if let Some(path) = sampler_power_path.as_deref() {
                    if let Some(uw) = read_u64(path) {
                        power_samples.push((Instant::now(), uw as f64 / 1_000_000.0));
                    }
                }
                if sample_pss {
                    if let Some(pss) = read_process_pss_kib(child_pid) {
                        peak_pss_kib = Some(peak_pss_kib.map_or(pss, |prev| prev.max(pss)));
                    }
                }
                if !matches!(
                    stop_rx.recv_timeout(SAMPLE_INTERVAL),
                    Err(mpsc::RecvTimeoutError::Timeout)
                ) {
                    break;
                }
            }
        }
        (power_samples, peak_pss_kib)
    });

    let stderr = child.stderr.take().expect("piped llama-bench stderr");
    let parsed = parse_stderr_stream(
        BufReader::new(stderr),
        sensor.map(|s| s.path.as_path()),
        |progress| {
            eprintln!("[xdna-ctl] {}: {progress}", mode.label());
        },
    );

    if parsed.is_err() {
        let _ = child.kill();
    }
    let status = child.wait()?;
    let _ = stop_tx.send(());
    let (power_samples, peak_pss_kib) = sampler
        .join()
        .map_err(|_| io::Error::other("telemetry sampler thread panicked"))?;
    let (mut report, rows, tail_lines) = parsed?;

    if !status.success() {
        let detail = if tail_lines.is_empty() {
            String::new()
        } else {
            format!("\n{}", tail_lines.join("\n"))
        };
        return Err(io::Error::other(format!(
            "llama-bench ({}) exited with {status}{detail}",
            mode.label()
        )));
    }
    if rows.is_empty() {
        let detail = if tail_lines.is_empty() {
            String::new()
        } else {
            format!("\n{}", tail_lines.join("\n"))
        };
        return Err(io::Error::other(format!(
            "llama-bench ({}) reported no benchmark workloads{detail}",
            mode.label()
        )));
    }

    report.diagnostics.peak_pss_kib = peak_pss_kib;
    for mut row in rows {
        if sensor.is_some() {
            if let Some(window) = row.window {
                let total_tokens = (row.workload.n_prompt + row.workload.n_gen)
                    .saturating_mul(row.workload.repetitions);
                row.workload.energy = compute_energy(&power_samples, window, total_tokens);
            }
        }
        report.workloads.push(row.workload);
    }

    Ok(report)
}

fn percent_delta(stock: f64, hybrid: f64) -> Option<f64> {
    if stock.is_finite() && hybrid.is_finite() && stock > 0.0 {
        Some(100.0 * (hybrid / stock - 1.0))
    } else {
        None
    }
}

fn workload_labels(workloads: &[WorkloadResult]) -> Vec<String> {
    let mut distinct_batches = workloads
        .iter()
        .map(|w| (w.n_batch, w.n_ubatch))
        .collect::<Vec<_>>();
    distinct_batches.sort_unstable();
    distinct_batches.dedup();
    let multi_batch = distinct_batches.len() > 1;

    workloads
        .iter()
        .map(|w| {
            let base = w.base_label();
            if multi_batch {
                format!("{base} (b={}, ub={})", w.n_batch, w.n_ubatch)
            } else {
                base
            }
        })
        .collect()
}

fn build_comparison_rows(stock: &RunReport, hybrid: &RunReport) -> Vec<ComparisonRow> {
    let labels = workload_labels(&hybrid.workloads);
    let mut stock_used = vec![false; stock.workloads.len()];
    let mut rows = Vec::with_capacity(hybrid.workloads.len());

    for (idx, h) in hybrid.workloads.iter().enumerate() {
        let matched = stock
            .workloads
            .iter()
            .enumerate()
            .find(|(i, s)| !stock_used[*i] && s.key() == h.key())
            .map(|(i, s)| {
                stock_used[i] = true;
                s
            });

        let stock_ts = matched.map(|s| s.avg_ts);
        let hybrid_ts = Some(h.avg_ts);
        let throughput_delta_pct = stock_ts.and_then(|s| percent_delta(s, h.avg_ts));

        let stock_j = matched.and_then(|s| s.energy.as_ref().map(|e| e.j_per_token));
        let hybrid_j = h.energy.as_ref().map(|e| e.j_per_token);
        let energy_delta_pct = stock_j
            .zip(hybrid_j)
            .and_then(|(s, hj)| percent_delta(s, hj));

        rows.push(ComparisonRow {
            label: labels[idx].clone(),
            stock_ts,
            hybrid_ts,
            throughput_delta_pct,
            stock_j_per_token: stock_j,
            hybrid_j_per_token: hybrid_j,
            energy_delta_pct,
            hybrid_npu_dispatches: Some(h.npu_dispatches),
        });
    }

    let stock_labels = workload_labels(&stock.workloads);
    for (i, s) in stock.workloads.iter().enumerate() {
        if !stock_used[i] {
            rows.push(ComparisonRow {
                label: stock_labels[i].clone(),
                stock_ts: Some(s.avg_ts),
                hybrid_ts: None,
                throughput_delta_pct: None,
                stock_j_per_token: s.energy.as_ref().map(|e| e.j_per_token),
                hybrid_j_per_token: None,
                energy_delta_pct: None,
                hybrid_npu_dispatches: None,
            });
        }
    }

    rows
}

fn fmt_opt_f64(value: Option<f64>, precision: usize) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:.precision$}"),
        _ => "N/A".to_owned(),
    }
}

fn fmt_delta(value: Option<f64>) -> String {
    match value {
        Some(v) if v.is_finite() => format!("{v:+.2}%"),
        _ => "N/A".to_owned(),
    }
}

fn fmt_gib_from_bytes(bytes: u64) -> String {
    format!("{:.3} GiB", bytes as f64 / GIB)
}

fn fmt_gib_from_kib(kib: u64) -> String {
    format!("{:.3} GiB", kib as f64 / KIB_PER_GIB)
}

struct FormatConfig<'a> {
    show_energy: bool,
    show_trace: bool,
    markdown: bool,
    sensor: Option<&'a EnergySensor>,
    budget_bytes: u64,
}

fn format_single_table(model_path: &Path, report: &RunReport, cfg: &FormatConfig<'_>) -> String {
    let mut out = String::new();
    let model_name = model_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| model_path.display().to_string());

    if !cfg.markdown {
        out.push_str(&format!("Model: {model_name}"));
        if let Some(model_type) = &report.model_type {
            out.push_str(&format!(" ({model_type})"));
        }
        out.push('\n');
        if let Some(gpu) = &report.gpu_info {
            out.push_str(&format!("Device: {gpu}\n"));
        }
        if cfg.show_energy && cfg.sensor.is_none() {
            out.push_str("Energy sensor: AMDGPU hwmon unavailable\n");
        }
        out.push('\n');
    }

    let power_label = cfg.sensor.map_or("PPT", |s| s.label.as_str());
    let mut headers = vec!["Workload".to_owned(), "Throughput (tok/s)".to_owned()];
    let mut aligns = vec!["---", "---:"];
    if cfg.show_energy {
        headers.push(format!("Avg {power_label} (W)"));
        headers.push("Energy (J)".to_owned());
        headers.push(format!("{power_label} J/tok"));
        aligns.extend(["---:", "---:", "---:"]);
    }
    if cfg.show_trace {
        headers.push("NPU dispatches".to_owned());
        aligns.push("---:");
    }

    out.push_str(&format!("| {} |\n", headers.join(" | ")));
    out.push_str(&format!("| {} |\n", aligns.join(" | ")));

    let labels = workload_labels(&report.workloads);
    for (workload, label) in report.workloads.iter().zip(labels.iter()) {
        let display_label = if cfg.markdown {
            format!("`{label}`")
        } else {
            label.clone()
        };
        let ts = if workload.repetitions > 1 && workload.stddev_ts > 0.0 {
            format!("{:.2} ± {:.2}", workload.avg_ts, workload.stddev_ts)
        } else {
            format!("{:.2}", workload.avg_ts)
        };
        let mut cols = vec![display_label, ts];
        if cfg.show_energy {
            cols.push(fmt_opt_f64(
                workload.energy.as_ref().map(|e| e.avg_watts),
                2,
            ));
            cols.push(fmt_opt_f64(workload.energy.as_ref().map(|e| e.joules), 2));
            cols.push(fmt_opt_f64(
                workload.energy.as_ref().map(|e| e.j_per_token),
                4,
            ));
        }
        if cfg.show_trace {
            cols.push(workload.npu_dispatches.to_string());
        }
        out.push_str(&format!("| {} |\n", cols.join(" | ")));
    }

    if cfg.show_trace || report.diagnostics.warning_count > 0 || report.diagnostics.error_count > 0
    {
        out.push('\n');
        append_single_diagnostics(
            &mut out,
            &report.diagnostics,
            cfg.markdown,
            cfg.budget_bytes,
        );
    }

    out
}

fn append_single_diagnostics(
    out: &mut String,
    diag: &RunDiagnostics,
    markdown: bool,
    budget_bytes: u64,
) {
    let prefix = if markdown { "- " } else { "  " };
    if !markdown {
        out.push_str("Diagnostics:\n");
    }
    out.push_str(&format!(
        "{prefix}Catalog: {}\n",
        diag.catalog.as_deref().unwrap_or("none")
    ));
    out.push_str(&format!(
        "{prefix}NPU dispatches: {} (warnings: {}, fallbacks: {}, errors: {})\n",
        diag.total_npu_dispatches, diag.warning_count, diag.fallback_count, diag.error_count
    ));
    if let Some(mapped) = diag.peak_prime_mapped_bytes {
        let with_reserves = diag
            .peak_prime_with_reserves(budget_bytes)
            .unwrap_or(mapped);
        out.push_str(&format!(
            "{prefix}Peak PRIME: {} mapped ({} incl. reserves / {} budget)\n",
            fmt_gib_from_bytes(mapped),
            fmt_gib_from_bytes(with_reserves),
            fmt_gib_from_bytes(budget_bytes)
        ));
    } else {
        out.push_str(&format!("{prefix}Peak PRIME: unavailable\n"));
    }
    if let Some(pss_kib) = diag.peak_pss_kib {
        out.push_str(&format!(
            "{prefix}Peak PSS: {}\n",
            fmt_gib_from_kib(pss_kib)
        ));
    }
    for warning in &diag.warnings {
        out.push_str(&format!("{prefix}Warning: {warning}\n"));
    }
}

fn format_compare_table(
    model_path: &Path,
    stock: &RunReport,
    hybrid: &RunReport,
    rows: &[ComparisonRow],
    cfg: &FormatConfig<'_>,
) -> String {
    let mut out = String::new();
    let model_name = model_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| model_path.display().to_string());

    let any_energy = rows
        .iter()
        .any(|r| r.stock_j_per_token.is_some() || r.hybrid_j_per_token.is_some());
    let include_energy = cfg.show_energy || any_energy;

    if !cfg.markdown {
        out.push_str(&format!("Model: {model_name}"));
        if let Some(model_type) = hybrid.model_type.as_deref().or(stock.model_type.as_deref()) {
            out.push_str(&format!(" ({model_type})"));
        }
        out.push('\n');
        if let Some(gpu) = hybrid.gpu_info.as_deref().or(stock.gpu_info.as_deref()) {
            out.push_str(&format!("Device: {gpu}\n"));
        }
        if cfg.show_energy && cfg.sensor.is_none() {
            out.push_str("Energy sensor: AMDGPU hwmon unavailable\n");
        }
        out.push('\n');
    }

    let power_label = cfg.sensor.map_or("PPT", |s| s.label.as_str());
    let mut headers = vec![
        "Workload".to_owned(),
        "Stock tok/s".to_owned(),
        "Hybrid tok/s".to_owned(),
        "Throughput Δ".to_owned(),
    ];
    let mut aligns = vec!["---", "---:", "---:", "---:"];
    if include_energy {
        headers.push(format!("Stock {power_label} J/tok"));
        headers.push(format!("Hybrid {power_label} J/tok"));
        headers.push("Energy Δ".to_owned());
        aligns.extend(["---:", "---:", "---:"]);
    }
    if cfg.show_trace {
        headers.push("Hybrid NPU dispatches".to_owned());
        aligns.push("---:");
    }

    out.push_str(&format!("| {} |\n", headers.join(" | ")));
    out.push_str(&format!("| {} |\n", aligns.join(" | ")));

    for row in rows {
        let display_label = if cfg.markdown {
            format!("`{}`", row.label)
        } else {
            row.label.clone()
        };
        let mut cols = vec![
            display_label,
            fmt_opt_f64(row.stock_ts, 2),
            fmt_opt_f64(row.hybrid_ts, 2),
            fmt_delta(row.throughput_delta_pct),
        ];
        if include_energy {
            cols.push(fmt_opt_f64(row.stock_j_per_token, 4));
            cols.push(fmt_opt_f64(row.hybrid_j_per_token, 4));
            cols.push(fmt_delta(row.energy_delta_pct));
        }
        if cfg.show_trace {
            cols.push(
                row.hybrid_npu_dispatches
                    .map_or_else(|| "N/A".to_owned(), |n| n.to_string()),
            );
        }
        out.push_str(&format!("| {} |\n", cols.join(" | ")));
    }

    let any_warnings = stock.diagnostics.warning_count > 0
        || stock.diagnostics.error_count > 0
        || hybrid.diagnostics.warning_count > 0
        || hybrid.diagnostics.error_count > 0;
    if cfg.show_trace || any_warnings {
        out.push('\n');
        let prefix = if cfg.markdown { "- " } else { "  " };
        if !cfg.markdown {
            out.push_str("Diagnostics:\n");
        }
        out.push_str(&format!(
            "{prefix}Hybrid catalog: {}\n",
            hybrid.diagnostics.catalog.as_deref().unwrap_or("none")
        ));
        out.push_str(&format!(
            "{prefix}Hybrid NPU dispatches: {} (warnings: {}, fallbacks: {}, errors: {})\n",
            hybrid.diagnostics.total_npu_dispatches,
            hybrid.diagnostics.warning_count,
            hybrid.diagnostics.fallback_count,
            hybrid.diagnostics.error_count
        ));
        if stock.diagnostics.total_npu_dispatches > 0
            || stock.diagnostics.warning_count > 0
            || stock.diagnostics.error_count > 0
        {
            out.push_str(&format!(
                "{prefix}Stock NPU dispatches: {} (warnings: {}, errors: {})\n",
                stock.diagnostics.total_npu_dispatches,
                stock.diagnostics.warning_count,
                stock.diagnostics.error_count
            ));
        }
        if let Some(mapped) = hybrid.diagnostics.peak_prime_mapped_bytes {
            let with_reserves = hybrid
                .diagnostics
                .peak_prime_with_reserves(cfg.budget_bytes)
                .unwrap_or(mapped);
            out.push_str(&format!(
                "{prefix}Hybrid peak PRIME: {} mapped ({} incl. reserves / {} budget)\n",
                fmt_gib_from_bytes(mapped),
                fmt_gib_from_bytes(with_reserves),
                fmt_gib_from_bytes(cfg.budget_bytes)
            ));
        } else if cfg.show_trace {
            out.push_str(&format!("{prefix}Hybrid peak PRIME: unavailable\n"));
        }
        if stock.diagnostics.peak_pss_kib.is_some() || hybrid.diagnostics.peak_pss_kib.is_some() {
            let stock_pss = stock
                .diagnostics
                .peak_pss_kib
                .map_or_else(|| "N/A".to_owned(), fmt_gib_from_kib);
            let hybrid_pss = hybrid
                .diagnostics
                .peak_pss_kib
                .map_or_else(|| "N/A".to_owned(), fmt_gib_from_kib);
            out.push_str(&format!(
                "{prefix}Peak PSS: stock {stock_pss}, hybrid {hybrid_pss}\n"
            ));
        }
        for warning in &hybrid.diagnostics.warnings {
            out.push_str(&format!("{prefix}Hybrid warning: {warning}\n"));
        }
        for warning in &stock.diagnostics.warnings {
            out.push_str(&format!("{prefix}Stock warning: {warning}\n"));
        }
    }

    out
}

fn workloads_to_json(workloads: &[WorkloadResult]) -> Vec<serde_json::Value> {
    let labels = workload_labels(workloads);
    workloads
        .iter()
        .zip(labels)
        .map(|(w, name)| {
            serde_json::json!({
                "name": name,
                "n_prompt": w.n_prompt,
                "n_gen": w.n_gen,
                "n_depth": w.n_depth,
                "n_batch": w.n_batch,
                "n_ubatch": w.n_ubatch,
                "repetitions": w.repetitions,
                "avg_ns": w.avg_ns,
                "avg_ts": w.avg_ts,
                "stddev_ts": w.stddev_ts,
                "energy": w.energy.as_ref().map(|e| serde_json::json!({
                    "avg_watts": e.avg_watts,
                    "joules": e.joules,
                    "j_per_token": e.j_per_token,
                    "samples": e.samples,
                })),
                "npu_dispatches": w.npu_dispatches,
            })
        })
        .collect()
}

fn diagnostics_to_json(diag: &RunDiagnostics, budget_bytes: u64) -> serde_json::Value {
    serde_json::json!({
        "catalog": diag.catalog,
        "npu_dispatches": diag.total_npu_dispatches,
        "warnings": diag.warning_count,
        "fallbacks": diag.fallback_count,
        "errors": diag.error_count,
        "warning_messages": diag.warnings,
        "peak_prime_mapped_bytes": diag.peak_prime_mapped_bytes,
        "prime_cap_bytes": diag.prime_cap_bytes,
        "peak_prime_with_reserves_bytes": diag.peak_prime_with_reserves(budget_bytes),
        "prime_budget_bytes": budget_bytes,
        "peak_pss_kib": diag.peak_pss_kib,
    })
}

fn sensor_to_json(sensor: Option<&EnergySensor>) -> serde_json::Value {
    match sensor {
        Some(s) => serde_json::json!({
            "available": true,
            "path": s.path.display().to_string(),
            "label": s.label,
        }),
        None => serde_json::json!({
            "available": false,
            "path": serde_json::Value::Null,
            "label": serde_json::Value::Null,
        }),
    }
}

fn format_single_json(
    model_path: &Path,
    model_bytes: u64,
    report: &RunReport,
    sensor: Option<&EnergySensor>,
    budget_bytes: u64,
) -> String {
    let payload = serde_json::json!({
        "mode": "hybrid",
        "model_path": model_path.display().to_string(),
        "model_type": report.model_type,
        "model_size_bytes": model_bytes,
        "gpu_info": report.gpu_info,
        "build_commit": report.build_commit,
        "energy_sensor": sensor_to_json(sensor),
        "workloads": workloads_to_json(&report.workloads),
        "diagnostics": diagnostics_to_json(&report.diagnostics, budget_bytes),
    });
    serde_json::to_string_pretty(&payload).expect("serialize benchmark json")
}

fn format_compare_json(
    model_path: &Path,
    model_bytes: u64,
    stock: &RunReport,
    hybrid: &RunReport,
    rows: &[ComparisonRow],
    sensor: Option<&EnergySensor>,
    budget_bytes: u64,
) -> String {
    let comparison: Vec<serde_json::Value> = rows
        .iter()
        .map(|row| {
            serde_json::json!({
                "name": row.label,
                "stock_avg_ts": row.stock_ts,
                "hybrid_avg_ts": row.hybrid_ts,
                "throughput_delta_pct": row.throughput_delta_pct,
                "stock_j_per_token": row.stock_j_per_token,
                "hybrid_j_per_token": row.hybrid_j_per_token,
                "energy_delta_pct": row.energy_delta_pct,
                "hybrid_npu_dispatches": row.hybrid_npu_dispatches,
            })
        })
        .collect();
    let payload = serde_json::json!({
        "mode": "compare",
        "model_path": model_path.display().to_string(),
        "model_type": hybrid.model_type.as_deref().or(stock.model_type.as_deref()),
        "model_size_bytes": model_bytes,
        "gpu_info": hybrid.gpu_info.as_deref().or(stock.gpu_info.as_deref()),
        "build_commit": hybrid.build_commit.as_deref().or(stock.build_commit.as_deref()),
        "energy_sensor": sensor_to_json(sensor),
        "comparison": comparison,
        "stock": {
            "workloads": workloads_to_json(&stock.workloads),
            "diagnostics": diagnostics_to_json(&stock.diagnostics, budget_bytes),
        },
        "hybrid": {
            "workloads": workloads_to_json(&hybrid.workloads),
            "diagnostics": diagnostics_to_json(&hybrid.diagnostics, budget_bytes),
        },
    });
    serde_json::to_string_pretty(&payload).expect("serialize compare benchmark json")
}

pub(crate) fn execute(action: CommandAction<'_>) -> io::Result<()> {
    let opts = match action {
        CommandAction::Help => {
            println!("{USAGE}");
            return Ok(());
        }
        CommandAction::Run(opts) => opts,
    };

    let (target, model_bytes) = models::resolve_source(opts.model)?;
    let model_path = target.as_display_path();
    let executable = models::resolve_tool("llama-bench");
    let vulkan_device = crate::detected_vulkan_device();

    // Plain default mode: exec llama-bench directly with XDNA-ready defaults.
    if !opts.compare && !opts.energy && !opts.trace && opts.format == OutputFormat::Auto {
        let bench_args = build_llama_bench_args(&target, &vulkan_device, &opts.extra_args, false);
        let mut command = Command::new(&executable);
        command.args(&bench_args);
        apply_mode_env(&mut command, BenchMode::Default, false);
        let err = command.exec();
        return Err(io::Error::new(
            err.kind(),
            format!(
                "Cannot start {}: {err}. Install the ggml-xdna bundle or put the patched llama-bench on PATH.",
                executable.display()
            ),
        ));
    }

    let collect_energy = opts.energy || opts.compare;
    let sensor = if collect_energy {
        find_amdgpu_power_sensor()
    } else {
        None
    };
    let budget_bytes = max_bo_budget_bytes();
    let cfg = FormatConfig {
        show_energy: opts.energy,
        show_trace: opts.trace,
        markdown: opts.format == OutputFormat::Markdown,
        sensor: sensor.as_ref(),
        budget_bytes,
    };

    if opts.compare {
        eprintln!(
            "[xdna-ctl] Running stock Vulkan benchmark on {}...",
            model_path.display()
        );
        let stock = run_structured_arm(
            &executable,
            &target,
            &vulkan_device,
            &opts.extra_args,
            BenchMode::Stock,
            sensor.as_ref(),
            opts.trace,
        )?;

        eprintln!(
            "[xdna-ctl] Running XDNA hybrid benchmark on {}...",
            model_path.display()
        );
        let hybrid = run_structured_arm(
            &executable,
            &target,
            &vulkan_device,
            &opts.extra_args,
            BenchMode::Hybrid,
            sensor.as_ref(),
            opts.trace,
        )?;

        let rows = build_comparison_rows(&stock, &hybrid);
        match opts.format {
            OutputFormat::Json => {
                println!(
                    "{}",
                    format_compare_json(
                        model_path,
                        model_bytes,
                        &stock,
                        &hybrid,
                        &rows,
                        sensor.as_ref(),
                        budget_bytes,
                    )
                );
            }
            OutputFormat::Auto | OutputFormat::Markdown => {
                print!(
                    "{}",
                    format_compare_table(model_path, &stock, &hybrid, &rows, &cfg)
                );
            }
        }
    } else {
        eprintln!(
            "[xdna-ctl] Running XDNA hybrid benchmark on {}...",
            model_path.display()
        );
        let report = run_structured_arm(
            &executable,
            &target,
            &vulkan_device,
            &opts.extra_args,
            BenchMode::Default,
            sensor.as_ref(),
            opts.trace,
        )?;
        match opts.format {
            OutputFormat::Json => {
                println!(
                    "{}",
                    format_single_json(
                        model_path,
                        model_bytes,
                        &report,
                        sensor.as_ref(),
                        budget_bytes,
                    )
                );
            }
            OutputFormat::Auto | OutputFormat::Markdown => {
                print!("{}", format_single_table(model_path, &report, &cfg));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn os_vec(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_bench_flags_and_passthrough_args() {
        assert_eq!(parse(&[]), Ok(CommandAction::Help));
        assert_eq!(parse(&os_vec(&["--help"])), Ok(CommandAction::Help));
        assert_eq!(parse(&os_vec(&["-h"])), Ok(CommandAction::Help));

        let args = os_vec(&[
            "--compare",
            "--energy",
            "--trace",
            "Qwen3-14B.gguf",
            "--",
            "-p",
            "512,2048",
            "-r",
            "1",
            "--no-warmup",
            "--help",
        ]);
        assert_eq!(
            parse(&args),
            Ok(CommandAction::Run(Options {
                model: models::ModelSource::Local(OsStr::new("Qwen3-14B.gguf")),
                compare: true,
                energy: true,
                trace: true,
                format: OutputFormat::Auto,
                extra_args: vec![
                    OsStr::new("-p"),
                    OsStr::new("512,2048"),
                    OsStr::new("-r"),
                    OsStr::new("1"),
                    OsStr::new("--no-warmup"),
                    OsStr::new("--help"),
                ],
            }))
        );

        let hf_args = os_vec(&[
            "--compare",
            "-hf",
            "bartowski/Qwen3-14B-GGUF:Q8_0",
            "--json",
        ]);
        assert_eq!(
            parse(&hf_args),
            Ok(CommandAction::Run(Options {
                model: models::ModelSource::HuggingFace(OsStr::new(
                    "bartowski/Qwen3-14B-GGUF:Q8_0"
                )),
                compare: true,
                energy: false,
                trace: false,
                format: OutputFormat::Json,
                extra_args: vec![],
            }))
        );
        assert!(parse(&os_vec(&["-hf"])).is_err());

        let inline_extra = os_vec(&[
            "model.gguf",
            "--json",
            "-p",
            "1024",
            "-n",
            "64",
            "--no-warmup",
        ]);
        assert_eq!(
            parse(&inline_extra),
            Ok(CommandAction::Run(Options {
                model: models::ModelSource::Local(OsStr::new("model.gguf")),
                compare: false,
                energy: false,
                trace: false,
                format: OutputFormat::Json,
                extra_args: vec![
                    OsStr::new("-p"),
                    OsStr::new("1024"),
                    OsStr::new("-n"),
                    OsStr::new("64"),
                    OsStr::new("--no-warmup"),
                ],
            }))
        );

        assert!(parse(&os_vec(&["--compare"])).is_err());
        assert!(parse(&os_vec(&["--unknown", "model.gguf"])).is_err());
        assert!(parse(&os_vec(&["model.gguf", "--json", "--markdown"])).is_err());
    }

    #[test]
    fn builds_default_llama_bench_args_without_duplicating_overrides() {
        let model = models::ResolvedModelTarget::Local(PathBuf::from("/models/test.gguf"));
        let defaults = build_llama_bench_args(&model, "Vulkan0", &[], false);
        assert_eq!(
            defaults,
            os_vec(&[
                "-dev",
                "Vulkan0",
                "-ngl",
                "99",
                "-b",
                "512",
                "-ub",
                "512",
                "-p",
                "512,2048",
                "-n",
                "128",
                "-m",
                "/models/test.gguf",
            ])
        );

        let multi_gpu = build_llama_bench_args(&model, "Vulkan1", &[], false);
        assert_eq!(&multi_gpu[..2], &os_vec(&["-dev", "Vulkan1"])[..]);

        let hf_target = models::ResolvedModelTarget::HuggingFace(OsString::from(
            "bartowski/Qwen3-14B-GGUF:Q8_0",
        ));
        let hf_built = build_llama_bench_args(&hf_target, "Vulkan1", &[], false);
        assert!(hf_built
            .windows(2)
            .any(|w| w == os_vec(&["-hf", "bartowski/Qwen3-14B-GGUF:Q8_0"]).as_slice()));
        assert!(!hf_built.contains(&OsString::from("-m")));

        let overrides = [
            OsStr::new("-p"),
            OsStr::new("1024"),
            OsStr::new("--ubatch-size=256"),
            OsStr::new("--n-gen"),
            OsStr::new("64"),
            OsStr::new("-r"),
            OsStr::new("1"),
        ];
        let built = build_llama_bench_args(&model, "Vulkan0", &overrides, true);
        assert_eq!(
            built,
            os_vec(&[
                "-dev",
                "Vulkan0",
                "-ngl",
                "99",
                "-b",
                "512",
                "-m",
                "/models/test.gguf",
                "-p",
                "1024",
                "--ubatch-size=256",
                "--n-gen",
                "64",
                "-r",
                "1",
                "--progress",
                "-o",
                "jsonl",
                "-oe",
                "jsonl",
            ])
        );
    }

    #[test]
    fn parses_stderr_traces_diagnostics_and_jsonl_workloads() {
        let sample = "\
ggml_vulkan: Found 1 Vulkan devices:
llama-bench: benchmark 1/2: starting
[ggml-xdna] kernel catalog: /usr/local/share/ggml-xdna/kernels/wp08-m256-runtime
llama-bench: benchmark 1/2: warmup prompt run
[ggml-xdna] NPU prefill M=512 K=1536 N=6144; 2 dispatches; weights=Q4_XDNA2
llama-bench: benchmark 1/2: prompt run 1/1
[ggml-xdna] PRIME window: 1353973760 of 19226681344 bytes mapped
[ggml-xdna] NPU prefill M=512 K=1536 N=6144; 19 dispatches; weights=Q4_XDNA2
[ggml-xdna] native MemTile SwiGLU M=512 D=1536 H=6144; 1 dispatches
[ggml-xdna] WARN: watchdog NaN detected; using Vulkan
{\"build_commit\":\"abc123\",\"gpu_info\":\"AMD Radeon 860M\",\"model_type\":\"gemma4 E2B\",\"n_batch\":512,\"n_ubatch\":512,\"n_prompt\":512,\"n_gen\":0,\"n_depth\":0,\"avg_ns\":1000000000,\"avg_ts\":512.0,\"stddev_ts\":0.0,\"samples_ns\":[1000000000]}
llama-bench: benchmark 2/2: starting
llama-bench: benchmark 2/2: generation run 1/1
{\"build_commit\":\"abc123\",\"gpu_info\":\"AMD Radeon 860M\",\"model_type\":\"gemma4 E2B\",\"n_batch\":512,\"n_ubatch\":512,\"n_prompt\":0,\"n_gen\":128,\"n_depth\":0,\"avg_ns\":5000000000,\"avg_ts\":25.6,\"stddev_ts\":0.0,\"samples_ns\":[5000000000]}
";
        let (report, rows, _) = parse_stderr_stream(Cursor::new(sample), None, |_| {}).unwrap();
        assert_eq!(
            report.diagnostics.catalog.as_deref(),
            Some("/usr/local/share/ggml-xdna/kernels/wp08-m256-runtime")
        );
        assert_eq!(report.diagnostics.total_npu_dispatches, 22);
        assert_eq!(report.diagnostics.warning_count, 1);
        assert_eq!(report.diagnostics.fallback_count, 1);
        assert_eq!(report.diagnostics.error_count, 0);
        assert_eq!(
            report.diagnostics.peak_prime_mapped_bytes,
            Some(1_353_973_760)
        );
        assert_eq!(report.diagnostics.prime_cap_bytes, Some(19_226_681_344));
        let budget = 18 * 1024 * 1024 * 1024;
        assert_eq!(
            report.diagnostics.peak_prime_with_reserves(budget),
            Some(1_353_973_760 + (budget - 19_226_681_344))
        );
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].workload.base_label(), "pp512");
        assert_eq!(rows[0].workload.npu_dispatches, 20);
        assert_eq!(rows[1].workload.base_label(), "tg128");
        assert_eq!(rows[1].workload.npu_dispatches, 0);
    }

    #[test]
    fn parses_pss_from_smaps_rollup() {
        let rollup = "\
55b4374cf000-7ffcea6bf000 ---p 00000000 00:00 0 [rollup]
Rss:                2412 kB
Pss:             3504840 kB
Pss_Dirty:           112 kB
";
        assert_eq!(parse_pss_kib(rollup), Some(3_504_840));
        assert_eq!(parse_pss_kib("Rss: 123 kB\n"), None);
    }

    #[test]
    fn formats_compare_summary_table_and_json_with_deltas() {
        let stock = RunReport {
            model_type: Some("Qwen3 14B Q4_K - Medium".into()),
            gpu_info: Some("AMD Radeon 860M".into()),
            build_commit: Some("deadbeef".into()),
            workloads: vec![
                WorkloadResult {
                    n_prompt: 512,
                    n_gen: 0,
                    n_depth: 0,
                    n_batch: 512,
                    n_ubatch: 512,
                    repetitions: 1,
                    avg_ns: 2_000_000_000,
                    avg_ts: 256.0,
                    stddev_ts: 0.0,
                    energy: Some(EnergyMetrics {
                        avg_watts: 25.0,
                        joules: 50.0,
                        j_per_token: 0.1000,
                        samples: 40,
                    }),
                    npu_dispatches: 0,
                },
                WorkloadResult {
                    n_prompt: 2048,
                    n_gen: 0,
                    n_depth: 0,
                    n_batch: 512,
                    n_ubatch: 512,
                    repetitions: 1,
                    avg_ns: 8_000_000_000,
                    avg_ts: 256.0,
                    stddev_ts: 0.0,
                    energy: Some(EnergyMetrics {
                        avg_watts: 30.0,
                        joules: 240.0,
                        j_per_token: 0.1200,
                        samples: 160,
                    }),
                    npu_dispatches: 0,
                },
                WorkloadResult {
                    n_prompt: 0,
                    n_gen: 128,
                    n_depth: 0,
                    n_batch: 512,
                    n_ubatch: 512,
                    repetitions: 1,
                    avg_ns: 10_000_000_000,
                    avg_ts: 12.8,
                    stddev_ts: 0.0,
                    energy: Some(EnergyMetrics {
                        avg_watts: 25.0,
                        joules: 250.0,
                        j_per_token: 2.0000,
                        samples: 200,
                    }),
                    npu_dispatches: 0,
                },
            ],
            diagnostics: RunDiagnostics {
                peak_pss_kib: Some(9 * 1024 * 1024),
                ..Default::default()
            },
        };

        let hybrid = RunReport {
            model_type: Some("Qwen3 14B Q4_K - Medium".into()),
            gpu_info: Some("AMD Radeon 860M".into()),
            build_commit: Some("deadbeef".into()),
            workloads: vec![
                WorkloadResult {
                    n_prompt: 512,
                    n_gen: 0,
                    n_depth: 0,
                    n_batch: 512,
                    n_ubatch: 512,
                    repetitions: 1,
                    avg_ns: 1_800_000_000,
                    avg_ts: 281.6,
                    stddev_ts: 0.0,
                    energy: Some(EnergyMetrics {
                        avg_watts: 20.0,
                        joules: 36.0,
                        j_per_token: 0.0800,
                        samples: 36,
                    }),
                    npu_dispatches: 40,
                },
                WorkloadResult {
                    n_prompt: 2048,
                    n_gen: 0,
                    n_depth: 0,
                    n_batch: 512,
                    n_ubatch: 512,
                    repetitions: 1,
                    avg_ns: 6_400_000_000,
                    avg_ts: 320.0,
                    stddev_ts: 0.0,
                    energy: Some(EnergyMetrics {
                        avg_watts: 22.5,
                        joules: 144.0,
                        j_per_token: 0.0900,
                        samples: 128,
                    }),
                    npu_dispatches: 160,
                },
                WorkloadResult {
                    n_prompt: 0,
                    n_gen: 128,
                    n_depth: 0,
                    n_batch: 512,
                    n_ubatch: 512,
                    repetitions: 1,
                    avg_ns: 10_666_666_667,
                    avg_ts: 12.0,
                    stddev_ts: 0.0,
                    energy: Some(EnergyMetrics {
                        avg_watts: 25.0,
                        joules: 266.6,
                        j_per_token: 2.1000,
                        samples: 210,
                    }),
                    npu_dispatches: 0,
                },
            ],
            diagnostics: RunDiagnostics {
                catalog: Some("/usr/local/share/ggml-xdna/kernels/wp08-m256-runtime".into()),
                total_npu_dispatches: 200,
                peak_prime_mapped_bytes: Some(6 * 1024 * 1024 * 1024),
                prime_cap_bytes: Some(18 * 1024 * 1024 * 1024 - 100 * 1024 * 1024),
                peak_pss_kib: Some(10 * 1024 * 1024),
                ..Default::default()
            },
        };

        let sensor = EnergySensor {
            path: PathBuf::from("/sys/class/drm/card1/device/hwmon/hwmon7/power1_average"),
            label: "PPT".into(),
        };
        let rows = build_comparison_rows(&stock, &hybrid);
        assert_eq!(rows.len(), 3);
        assert!((rows[0].throughput_delta_pct.unwrap() - 10.0).abs() < 1e-6);
        assert!((rows[0].energy_delta_pct.unwrap() - (-20.0)).abs() < 1e-6);
        assert!((rows[1].throughput_delta_pct.unwrap() - 25.0).abs() < 1e-6);
        assert!((rows[1].energy_delta_pct.unwrap() - (-25.0)).abs() < 1e-6);
        assert!((rows[2].throughput_delta_pct.unwrap() - (-6.25)).abs() < 1e-6);
        assert!((rows[2].energy_delta_pct.unwrap() - 5.0).abs() < 1e-6);

        let budget = 18 * 1024 * 1024 * 1024;
        let cfg = FormatConfig {
            show_energy: true,
            show_trace: true,
            markdown: true,
            sensor: Some(&sensor),
            budget_bytes: budget,
        };
        let table = format_compare_table(
            Path::new("/models/Qwen3-14B-Q4_K_M.gguf"),
            &stock,
            &hybrid,
            &rows,
            &cfg,
        );
        assert!(table.contains("| Workload | Stock tok/s | Hybrid tok/s | Throughput Δ | Stock PPT J/tok | Hybrid PPT J/tok | Energy Δ | Hybrid NPU dispatches |"));
        assert!(table
            .contains("| `pp512` | 256.00 | 281.60 | +10.00% | 0.1000 | 0.0800 | -20.00% | 40 |"));
        assert!(table.contains(
            "| `pp2048` | 256.00 | 320.00 | +25.00% | 0.1200 | 0.0900 | -25.00% | 160 |"
        ));
        assert!(
            table.contains("| `tg128` | 12.80 | 12.00 | -6.25% | 2.0000 | 2.1000 | +5.00% | 0 |")
        );
        assert!(
            table.contains("Hybrid catalog: /usr/local/share/ggml-xdna/kernels/wp08-m256-runtime")
        );
        assert!(table.contains("Peak PSS: stock 9.000 GiB, hybrid 10.000 GiB"));

        let json_str = format_compare_json(
            Path::new("/models/Qwen3-14B-Q4_K_M.gguf"),
            9_000_000_000,
            &stock,
            &hybrid,
            &rows,
            Some(&sensor),
            budget,
        );
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["mode"], "compare");
        assert_eq!(parsed["comparison"][0]["name"], "pp512");
        assert_eq!(parsed["comparison"][1]["name"], "pp2048");
        assert_eq!(parsed["comparison"][2]["name"], "tg128");
        assert_eq!(parsed["hybrid"]["diagnostics"]["npu_dispatches"], 200);
        assert_eq!(parsed["energy_sensor"]["available"], true);
    }

    #[test]
    fn formats_single_summary_and_computes_energy_windows() {
        let base = Instant::now();
        let start = base;
        let end = base + Duration::from_secs(2);
        let samples = vec![
            (base + Duration::from_millis(500), 20.0),
            (base + Duration::from_millis(1500), 30.0),
        ];
        let metrics = compute_energy(&samples, (start, end, None, None), 500).unwrap();
        assert!((metrics.avg_watts - 25.0).abs() < 1e-6);
        assert!((metrics.joules - 50.0).abs() < 1e-6);
        assert!((metrics.j_per_token - 0.1).abs() < 1e-6);
        assert_eq!(metrics.samples, 2);

        // Short workload fallback when no periodic ticks fall inside the window.
        let fallback = compute_energy(&[], (start, end, Some(18.0), Some(22.0)), 400).unwrap();
        assert!((fallback.avg_watts - 20.0).abs() < 1e-6);
        assert!((fallback.j_per_token - 0.1).abs() < 1e-6);

        let report = RunReport {
            model_type: Some("gemma4 E2B".into()),
            gpu_info: Some("AMD Radeon 860M".into()),
            build_commit: Some("5c9f28d".into()),
            workloads: vec![
                WorkloadResult {
                    n_prompt: 512,
                    n_gen: 128,
                    n_depth: 1024,
                    n_batch: 512,
                    n_ubatch: 256,
                    repetitions: 3,
                    avg_ns: 1_000_000_000,
                    avg_ts: 640.0,
                    stddev_ts: 5.5,
                    energy: None,
                    npu_dispatches: 12,
                },
                WorkloadResult {
                    n_prompt: 512,
                    n_gen: 0,
                    n_depth: 0,
                    n_batch: 512,
                    n_ubatch: 512,
                    repetitions: 1,
                    avg_ns: 500_000_000,
                    avg_ts: 1024.0,
                    stddev_ts: 0.0,
                    energy: None,
                    npu_dispatches: 12,
                },
            ],
            diagnostics: RunDiagnostics::default(),
        };
        let cfg = FormatConfig {
            show_energy: true,
            show_trace: false,
            markdown: false,
            sensor: None,
            budget_bytes: 18 * 1024 * 1024 * 1024,
        };
        let table = format_single_table(Path::new("/models/gemma.gguf"), &report, &cfg);
        assert!(table.contains("Energy sensor: AMDGPU hwmon unavailable"));
        assert!(table
            .contains("| pg512,128 @ d1024 (b=512, ub=256) | 640.00 ± 5.50 | N/A | N/A | N/A |"));
        assert!(table.contains("| pp512 (b=512, ub=512) | 1024.00 | N/A | N/A | N/A |"));

        let json_str = format_single_json(
            Path::new("/models/gemma.gguf"),
            3_000_000_000,
            &report,
            None,
            18 * 1024 * 1024 * 1024,
        );
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(parsed["mode"], "hybrid");
        assert_eq!(parsed["energy_sensor"]["available"], false);
        assert_eq!(
            parsed["workloads"][0]["name"],
            "pg512,128 @ d1024 (b=512, ub=256)"
        );
    }
}
