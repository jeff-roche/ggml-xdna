use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    for (src, spv) in [
        ("shaders/fill_pattern.comp", "fill_pattern.spv"),
        ("shaders/gemm_concurrent.comp", "gemm_concurrent.spv"),
    ] {
        let shader_src = PathBuf::from(src);
        let shader_spv = out_dir.join(spv);
        println!("cargo:rerun-if-changed={src}");
        let status = Command::new("glslc")
            .args([
                "-O",
                shader_src.to_str().unwrap(),
                "-o",
                shader_spv.to_str().unwrap(),
            ])
            .status()
            .expect("failed to execute glslc (install shaderc / glslc)");
        assert!(status.success(), "glslc failed to compile {src}");
    }
}
