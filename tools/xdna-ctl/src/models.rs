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

  list [--print0]                List GGUF files and their sizes (or NUL-separated paths)
  show <model>                   Show a GGUF's path and size
  run <model> [llama-cli args]   Run a model with the bundled llama-cli
  serve <model> [server args]    Serve a model on localhost with llama-server
  bench <model> [options]        Benchmark a model (or --compare stock vs. hybrid)

Set GGML_XDNA_MODELS_DIR to choose the inventory (default: ~/.cache/ggml-xdna/models).
A model is a path from the inventory list, an absolute path, or a path starting with ./ or ../.";

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Action<'a> {
    Help,
    List { print0: bool },
    Show(&'a OsStr),
    Run(&'a OsStr, &'a [OsString]),
    Serve(&'a OsStr, &'a [OsString]),
    Bench(bench::CommandAction<'a>),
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
        [command, model, args @ ..] if command == "run" => Ok(Action::Run(model, args)),
        [command, model, args @ ..] if command == "serve" => Ok(Action::Serve(model, args)),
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

fn launch(tool: &str, model: &OsStr, args: &[OsString]) -> io::Result<()> {
    let (path, _) = model_file(model)?;
    let executable = resolve_tool(tool);
    let args = match args {
        [separator, rest @ ..] if separator == "--" => rest,
        _ => args,
    };
    let mut command = Command::new(&executable);
    if !args.iter().any(|arg| {
        arg.to_str().is_some_and(|s| {
            s == "-dev" || s == "--device" || s.starts_with("-dev=") || s.starts_with("--device=")
        })
    }) {
        command.args(["-dev", &crate::detected_vulkan_device()]);
    }
    command.args([
        "-ngl",
        "99",
        "-b",
        "512",
        "-ub",
        "512",
        "--ctx-checkpoints",
        "0",
    ]);
    if tool == "llama-server" {
        command.args(["--host", "127.0.0.1"]);
    }
    if env::var_os("GGML_XDNA_KERNEL_DIR").is_none()
        && env::var_os("GGML_XDNA_DISABLE_SHARED").is_none()
    {
        command.env("GGML_XDNA_KERNEL_DIR", "auto");
    }
    // Replace the wrapper so the interactive tools keep their terminal and exit status.
    let err = command.arg("-m").arg(path).args(args).exec();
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
        Action::Run(model, args) => launch("llama-cli", model, args),
        Action::Serve(model, args) => launch("llama-server", model, args),
        Action::Bench(bench_action) => bench::execute(bench_action),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_commands_without_consuming_llama_arguments() {
        let args = [
            "run".into(),
            "Qwen 14B.gguf".into(),
            "--".into(),
            "-p".into(),
            "Explain this phrase".into(),
        ];
        assert_eq!(parse(&args), Ok(Action::Run(&args[1], &args[2..])));
        assert_eq!(
            parse(&["list".into(), "--print0".into()]),
            Ok(Action::List { print0: true })
        );
        assert!(parse(&["serve".into()]).is_err());
    }

    #[test]
    fn parses_model_bench_subcommand() {
        let args = [
            "bench".into(),
            "gemma-4-E2B-it-Q4_K_M.gguf".into(),
            "--compare".into(),
            "--".into(),
            "-r".into(),
            "1".into(),
        ];
        assert_eq!(
            parse(&args),
            Ok(Action::Bench(bench::CommandAction::Run(bench::Options {
                model: OsStr::new("gemma-4-E2B-it-Q4_K_M.gguf"),
                compare: true,
                energy: false,
                trace: false,
                format: bench::OutputFormat::Auto,
                extra_args: vec![OsStr::new("-r"), OsStr::new("1")],
            })))
        );
        assert_eq!(
            parse(&["bench".into(), "--help".into()]),
            Ok(Action::Bench(bench::CommandAction::Help))
        );
    }
}
