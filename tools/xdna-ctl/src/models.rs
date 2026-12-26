use crate::bench;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Write};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const USAGE: &str = "\
Usage: xdna-ctl model <command>

  list [--print0]                       List GGUF files and their sizes (or NUL-separated paths)
  show <model>                          Show a GGUF's path and size
  run <model|-hf repo[:q]> [args]       Run a model with the bundled llama-cli
  serve <model|-hf repo[:q]> [args]     Serve a model on localhost with llama-server (--jinja enabled)
  bench <model|-hf repo[:q]> [options]  Benchmark a model (or --compare stock vs. hybrid)

Top-level shortcuts 'xdna-ctl run', 'xdna-ctl serve', and 'xdna-ctl bench' are also available.
Set GGML_XDNA_MODELS_DIR to choose the inventory (default: ~/.cache/ggml-xdna/models).
A local model is a path from the inventory list, an absolute path, or a path starting with ./ or ../.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ModelSource<'a> {
    Local(&'a OsStr),
    HuggingFace(&'a OsStr),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResolvedModelTarget {
    Local(PathBuf),
    HuggingFace(OsString),
}

impl ResolvedModelTarget {
    pub(crate) fn as_display_path(&self) -> &Path {
        match self {
            Self::Local(path) => path.as_path(),
            Self::HuggingFace(spec) => Path::new(spec),
        }
    }

    pub(crate) fn push_args(&self, args: &mut Vec<OsString>) {
        match self {
            Self::Local(path) => {
                args.push(OsString::from("-m"));
                args.push(path.as_os_str().to_os_string());
            }
            Self::HuggingFace(spec) => {
                args.push(OsString::from("-hf"));
                args.push(spec.clone());
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Action<'a> {
    Help,
    List { print0: bool },
    Show(&'a OsStr),
    Run(ModelSource<'a>, &'a [OsString]),
    Serve(ModelSource<'a>, &'a [OsString]),
    Bench(bench::CommandAction<'a>),
}

pub(crate) fn parse_hf_flag(arg: &OsStr) -> Option<Option<&OsStr>> {
    let bytes = arg.as_encoded_bytes();
    if bytes == b"-hf" || bytes == b"-hfr" || bytes == b"--hf-repo" {
        return Some(None);
    }
    for prefix in [
        b"-hf=".as_slice(),
        b"-hfr=".as_slice(),
        b"--hf-repo=".as_slice(),
    ] {
        if let Some(rest) = bytes.strip_prefix(prefix) {
            if !rest.is_empty() {
                // Safety: rest comes from a valid suffix starting right after ASCII '='.
                let spec = unsafe { OsStr::from_encoded_bytes_unchecked(rest) };
                return Some(Some(spec));
            }
        }
    }
    None
}

fn parse_launch_target(
    args: &[OsString],
) -> Result<Option<(ModelSource<'_>, &[OsString])>, &'static str> {
    match args {
        [] => Err("Missing model. Pass a local .gguf path or '-hf <repo>[:quant]'."),
        [flag] if flag == "--help" || flag == "-h" => Ok(None),
        [flag, spec, rest @ ..] if parse_hf_flag(flag) == Some(None) => {
            if spec.is_empty() {
                return Err("Missing repository spec after -hf.");
            }
            Ok(Some((ModelSource::HuggingFace(spec.as_os_str()), rest)))
        }
        [flag, rest @ ..] => {
            if let Some(Some(spec)) = parse_hf_flag(flag) {
                return Ok(Some((ModelSource::HuggingFace(spec), rest)));
            }
            if flag == "-hf" || flag == "-hfr" || flag == "--hf-repo" {
                return Err("Missing repository spec after -hf.");
            }
            Ok(Some((ModelSource::Local(flag.as_os_str()), rest)))
        }
    }
}

pub(crate) fn parse_run(args: &[OsString]) -> Result<Action<'_>, &'static str> {
    Ok(match parse_launch_target(args)? {
        None => Action::Help,
        Some((source, rest)) => Action::Run(source, rest),
    })
}

pub(crate) fn parse_serve(args: &[OsString]) -> Result<Action<'_>, &'static str> {
    Ok(match parse_launch_target(args)? {
        None => Action::Help,
        Some((source, rest)) => Action::Serve(source, rest),
    })
}

pub(crate) fn parse(args: &[OsString]) -> Result<Action<'_>, &'static str> {
    match args {
        [] => Ok(Action::Help),
        [flag] if flag == "--help" || flag == "-h" => Ok(Action::Help),
        [command] if command == "list" => Ok(Action::List { print0: false }),
        [command, flag] if command == "list" && flag == "--print0" => {
            Ok(Action::List { print0: true })
        }
        [command, model] if command == "show" => Ok(Action::Show(model)),
        [command, rest @ ..] if command == "run" => parse_run(rest),
        [command, rest @ ..] if command == "serve" => parse_serve(rest),
        [command, args @ ..] if command == "bench" => bench::parse(args).map(Action::Bench),
        _ => Err("Invalid model command. See 'xdna-ctl model --help'."),
    }
}

fn inventory_dir() -> io::Result<PathBuf> {
    if let Some(path) = env::var_os("GGML_XDNA_MODELS_DIR").filter(|path| !path.is_empty()) {
        return Ok(path.into());
    }
    let home = env::var_os("HOME")
        .filter(|path| !path.is_empty())
        .ok_or_else(|| io::Error::other("Set GGML_XDNA_MODELS_DIR when HOME is unavailable"))?;
    Ok(PathBuf::from(home).join(".cache/ggml-xdna/models"))
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("gguf"))
}

fn model_path(model: &OsStr) -> io::Result<PathBuf> {
    let path = Path::new(model);
    if path.is_absolute() || path.starts_with(".") || path.starts_with("..") {
        return Ok(path.into());
    }
    Ok(inventory_dir()?.join(path))
}

pub(crate) fn model_file(model: &OsStr) -> io::Result<(PathBuf, u64)> {
    let path = model_path(model)?;
    let meta = fs::metadata(&path).map_err(|err| {
        io::Error::new(err.kind(), format!("Cannot open {}: {err}", path.display()))
    })?;
    if !meta.is_file() || !is_gguf(&path) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Not a GGUF file: {}", path.display()),
        ));
    }
    Ok((path, meta.len()))
}

pub(crate) fn resolve_source(source: ModelSource<'_>) -> io::Result<(ResolvedModelTarget, u64)> {
    match source {
        ModelSource::Local(model) => {
            let (path, bytes) = model_file(model)?;
            Ok((ResolvedModelTarget::Local(path), bytes))
        }
        ModelSource::HuggingFace(spec) => {
            Ok((ResolvedModelTarget::HuggingFace(spec.to_os_string()), 0))
        }
    }
}

fn collect_models(dir: &Path, files: &mut Vec<(PathBuf, u64)>) -> io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            if !entry.file_name().as_encoded_bytes().starts_with(b".") {
                collect_models(&path, files)?;
            }
        } else if is_gguf(&path) {
            match fs::metadata(&path) {
                Ok(meta) if meta.is_file() => files.push((path, meta.len())),
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
    }
    Ok(())
}

fn list(print0: bool) -> io::Result<()> {
    let root = inventory_dir()?;
    let mut files = Vec::new();
    if root.try_exists()? {
        collect_models(&root, &mut files).map_err(|err| {
            io::Error::new(err.kind(), format!("Cannot list {}: {err}", root.display()))
        })?;
    }
    let mut output = io::stdout().lock();
    if !print0 {
        if files.is_empty() {
            return writeln!(output, "No GGUF files found in {}", root.display());
        }
        writeln!(output, "Models in {}:", root.display())?;
    }

    files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for (path, bytes) in files {
        let relative = path.strip_prefix(&root).unwrap_or(&path);
        if print0 {
            output.write_all(relative.as_os_str().as_encoded_bytes())?;
            output.write_all(b"\0")?;
        } else {
            writeln!(output, "{}\t{bytes} bytes", relative.display())?;
        }
    }
    Ok(())
}

pub(crate) fn resolve_tool(tool: &str) -> PathBuf {
    env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(|dir| dir.join(tool)))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from(tool))
}

fn has_arg(args: &[OsString], flags: &[&str]) -> bool {
    args.iter().any(|arg| {
        arg.to_str().is_some_and(|s| {
            flags.iter().any(|flag| {
                s == *flag
                    || s.strip_prefix(flag)
                        .is_some_and(|rest| rest.starts_with('='))
            })
        })
    })
}

fn build_launch_args(
    tool: &str,
    target: &ResolvedModelTarget,
    vulkan_device: &str,
    args: &[OsString],
) -> Vec<OsString> {
    let args = match args {
        [separator, rest @ ..] if separator == "--" => rest,
        _ => args,
    };
    let mut out = Vec::new();
    if !has_arg(args, &["-dev", "--device"]) {
        out.push(OsString::from("-dev"));
        out.push(OsString::from(vulkan_device));
    }
    if !has_arg(args, &["-ngl", "--n-gpu-layers"]) {
        out.push(OsString::from("-ngl"));
        out.push(OsString::from("99"));
    }
    if !has_arg(args, &["-b", "--batch-size"]) {
        out.push(OsString::from("-b"));
        out.push(OsString::from("512"));
    }
    if !has_arg(args, &["-ub", "--ubatch-size"]) {
        out.push(OsString::from("-ub"));
        out.push(OsString::from("512"));
    }
    if !has_arg(args, &["--ctx-checkpoints"]) {
        out.push(OsString::from("--ctx-checkpoints"));
        out.push(OsString::from("0"));
    }
    if tool == "llama-server" {
        if !has_arg(args, &["--host"]) {
            out.push(OsString::from("--host"));
            out.push(OsString::from("127.0.0.1"));
        }
        if !has_arg(args, &["--jinja", "--no-jinja"]) {
            out.push(OsString::from("--jinja"));
        }
    }
    target.push_args(&mut out);
    out.extend(args.iter().cloned());
    out
}

fn launch(tool: &str, source: ModelSource<'_>, args: &[OsString]) -> io::Result<()> {
    let (target, _) = resolve_source(source)?;
    let executable = resolve_tool(tool);
    let launch_args = build_launch_args(tool, &target, &crate::detected_vulkan_device(), args);
    let mut command = Command::new(&executable);
    command.args(&launch_args);
    if env::var_os("GGML_XDNA_KERNEL_DIR").is_none()
        && env::var_os("GGML_XDNA_DISABLE_SHARED").is_none()
    {
        command.env("GGML_XDNA_KERNEL_DIR", "auto");
    }
    // Replace the wrapper so the interactive tools keep their terminal and exit status.
    let err = command.exec();
    Err(io::Error::new(
        err.kind(),
        format!(
            "Cannot start {}: {err}. Install the ggml-xdna bundle or put the patched {tool} on PATH.",
            executable.display()
        ),
    ))
}

pub(crate) fn execute(action: Action<'_>) -> io::Result<()> {
    match action {
        Action::Help => {
            println!("{USAGE}");
            Ok(())
        }
        Action::List { print0 } => list(print0),
        Action::Show(model) => {
            let (path, bytes) = model_file(model)?;
            println!("Model: {}\nSize: {bytes} bytes", path.display());
            Ok(())
        }
        Action::Run(source, args) => launch("llama-cli", source, args),
        Action::Serve(source, args) => launch("llama-server", source, args),
        Action::Bench(bench_action) => bench::execute(bench_action),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os_vec(items: &[&str]) -> Vec<OsString> {
        items.iter().map(OsString::from).collect()
    }

    #[test]
    fn parses_model_commands_without_consuming_llama_arguments() {
        let args = os_vec(&["run", "Qwen 14B.gguf", "--", "-p", "Explain this phrase"]);
        assert_eq!(
            parse(&args),
            Ok(Action::Run(
                ModelSource::Local(OsStr::new("Qwen 14B.gguf")),
                &args[2..]
            ))
        );
        assert_eq!(
            parse(&os_vec(&["list", "--print0"])),
            Ok(Action::List { print0: true })
        );
        assert!(parse(&os_vec(&["serve"])).is_err());

        let hf_args = os_vec(&[
            "serve",
            "-hf",
            "bartowski/Qwen3-14B-GGUF:Q8_0",
            "--port",
            "9090",
        ]);
        assert_eq!(
            parse(&hf_args),
            Ok(Action::Serve(
                ModelSource::HuggingFace(OsStr::new("bartowski/Qwen3-14B-GGUF:Q8_0")),
                &hf_args[3..]
            ))
        );
        let hf_eq = os_vec(&["run", "--hf-repo=org/model:Q4_K_M"]);
        assert_eq!(
            parse(&hf_eq),
            Ok(Action::Run(
                ModelSource::HuggingFace(OsStr::new("org/model:Q4_K_M")),
                &hf_eq[2..]
            ))
        );
        assert!(parse(&os_vec(&["run", "-hf"])).is_err());
    }

    #[test]
    fn builds_launch_args_with_jinja_default_and_hf_passthrough() {
        let serve_local = build_launch_args(
            "llama-server",
            &ResolvedModelTarget::Local(PathBuf::from("/m/qwen.gguf")),
            "Vulkan1",
            &os_vec(&["--", "--alias", "local-model"]),
        );
        assert_eq!(
            serve_local,
            os_vec(&[
                "-dev",
                "Vulkan1",
                "-ngl",
                "99",
                "-b",
                "512",
                "-ub",
                "512",
                "--ctx-checkpoints",
                "0",
                "--host",
                "127.0.0.1",
                "--jinja",
                "-m",
                "/m/qwen.gguf",
                "--alias",
                "local-model",
            ])
        );

        let serve_no_jinja = build_launch_args(
            "llama-server",
            &ResolvedModelTarget::HuggingFace(OsString::from("org/model:Q4_K_M")),
            "Vulkan0",
            &os_vec(&["--no-jinja", "--host", "0.0.0.0"]),
        );
        assert!(!serve_no_jinja.contains(&OsString::from("--jinja")));
        assert!(!serve_no_jinja.contains(&OsString::from("127.0.0.1")));
        assert!(serve_no_jinja.contains(&OsString::from("-hf")));
        assert!(serve_no_jinja.contains(&OsString::from("org/model:Q4_K_M")));
    }

    #[test]
    fn parses_model_bench_subcommand() {
        let args = os_vec(&[
            "bench",
            "gemma-4-E2B-it-Q4_K_M.gguf",
            "--compare",
            "--",
            "-r",
            "1",
        ]);
        assert_eq!(
            parse(&args),
            Ok(Action::Bench(bench::CommandAction::Run(bench::Options {
                model: ModelSource::Local(OsStr::new("gemma-4-E2B-it-Q4_K_M.gguf")),
                compare: true,
                energy: false,
                trace: false,
                format: bench::OutputFormat::Auto,
                extra_args: vec![OsStr::new("-r"), OsStr::new("1")],
            })))
        );
        assert_eq!(
            parse(&os_vec(&["bench", "--help"])),
            Ok(Action::Bench(bench::CommandAction::Help))
        );
    }
}
