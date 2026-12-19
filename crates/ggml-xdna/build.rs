use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ggml_root = manifest_dir.join("../../third_party/llama.cpp/ggml");
    let include_dir = ggml_root.join("include");
    let src_dir = ggml_root.join("src");
    let backend_impl_h = src_dir.join("ggml-backend-impl.h");

    println!("cargo:rerun-if-changed={}", backend_impl_h.display());

    let wrapper = r#"
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
"#;

    let bindings = bindgen::Builder::default()
        .header_contents("wrapper.h", wrapper)
        .clang_arg(format!("-I{}", include_dir.display()))
        .clang_arg(format!("-I{}", src_dir.display()))
        .allowlist_file(".*ggml.*\\.h")
        .blocklist_type("max_align_t")
        .derive_default(true)
        .generate()
        .expect("bindgen failed on ggml-backend-impl.h");

    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap()).join("ggml_bindings.rs");
    bindings
        .write_to_file(out_path)
        .expect("failed to write ggml_bindings.rs");
}
