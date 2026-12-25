use std::env;
use std::path::PathBuf;

fn main() {
    let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let include_dir = crate_dir.join("include");
    std::fs::create_dir_all(&include_dir).expect("failed to create include/ directory");

    let out_file = include_dir.join("q4_xdna2_layout.h");
    let config_file = crate_dir.join("cbindgen.toml");

    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");

    let config = cbindgen::Config::from_file(&config_file).expect("failed to load cbindgen.toml");

    let mut header = Vec::new();
    cbindgen::Builder::new()
        .with_crate(&crate_dir)
        .with_config(config)
        .generate()
        .expect("cbindgen failed to generate q4_xdna2_layout.h")
        .write(&mut header);

    // Append C/C++ static assertions & ggml_vk_export_dmabuf declaration before the closing guard.
    let header_str = String::from_utf8(header).expect("generated header is not valid UTF-8");
    let extra = r#"
#ifdef __cplusplus
extern "C" {
#endif

/* Exported by patched ggml-vulkan and resolved via dlsym(RTLD_DEFAULT, ...) by libggml-xdna.so */
bool ggml_vk_export_dmabuf(const void *ggml_buffer, xdna_vk_slab_export_t *out);

#ifdef __cplusplus
} /* extern "C" */
#endif

#if defined(__cplusplus)
static_assert(sizeof(q4_xdna2_activation_tile_t) == Q4_XDNA2_ACTIVATION_TILE_BYTES, "activation tile size mismatch");
static_assert(offsetof(q4_xdna2_activation_tile_t, scales) == 4096, "activation scales offset mismatch");
static_assert(offsetof(q4_xdna2_activation_tile_t, scaled_sums) == 4608, "activation sums offset mismatch");
static_assert(sizeof(q4_xdna2_tile_t) == Q4_XDNA2_TILE_BYTES, "q4_xdna2_tile_t size mismatch");
static_assert(alignof(q4_xdna2_tile_t) == Q4_XDNA2_TILE_ALIGN, "q4_xdna2_tile_t alignment mismatch");
static_assert(offsetof(q4_xdna2_tile_t, qweights) == 0, "qweights offset mismatch");
static_assert(offsetof(q4_xdna2_tile_t, scales) == 2048, "scales offset mismatch");
static_assert(offsetof(q4_xdna2_tile_t, mins) == 2304, "mins offset mismatch");
static_assert(sizeof(q4_xdna2_superblock_t) == Q4_XDNA2_V3_SUPERBLOCK_BYTES, "q4_xdna2_superblock_t size mismatch");
static_assert(alignof(q4_xdna2_superblock_t) == Q4_XDNA2_TILE_ALIGN, "q4_xdna2_superblock_t alignment mismatch");
static_assert(offsetof(q4_xdna2_superblock_t, qweights) == Q4_XDNA2_V3_HEADER_BYTES, "q4v3 qweights offset mismatch");
static_assert(sizeof(mxfp4_xdna2_superblock_t) == MXFP4_XDNA2_SUPERBLOCK_BYTES, "mxfp4_xdna2_superblock_t size mismatch");
static_assert(alignof(mxfp4_xdna2_superblock_t) == Q4_XDNA2_TILE_ALIGN, "mxfp4_xdna2_superblock_t alignment mismatch");
static_assert(offsetof(mxfp4_xdna2_superblock_t, scales) == 0, "mxfp4 scales offset mismatch");
static_assert(offsetof(mxfp4_xdna2_superblock_t, qweights) == MXFP4_XDNA2_HEADER_BYTES, "mxfp4 qweights offset mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(q4_xdna2_tile_t) == Q4_XDNA2_TILE_BYTES, "q4_xdna2_tile_t size mismatch");
_Static_assert(_Alignof(q4_xdna2_tile_t) == Q4_XDNA2_TILE_ALIGN, "q4_xdna2_tile_t alignment mismatch");
_Static_assert(offsetof(q4_xdna2_tile_t, qweights) == 0, "qweights offset mismatch");
_Static_assert(offsetof(q4_xdna2_tile_t, scales) == 2048, "scales offset mismatch");
_Static_assert(offsetof(q4_xdna2_tile_t, mins) == 2304, "mins offset mismatch");
#endif
"#;

    let guard_end = "#endif  /* Q4_XDNA2_LAYOUT_H */";
    let final_header = if let Some(idx) = header_str.rfind(guard_end) {
        let mut s = String::with_capacity(header_str.len() + extra.len());
        s.push_str(&header_str[..idx]);
        s.push_str(extra);
        s.push('\n');
        s.push_str(&header_str[idx..]);
        s
    } else {
        format!("{header_str}\n{extra}\n")
    };

    // Only rewrite if contents changed to avoid unnecessary C++ rebuilds.
    let needs_write = match std::fs::read_to_string(&out_file) {
        Ok(existing) => existing != final_header,
        Err(_) => true,
    };
    if needs_write {
        std::fs::write(&out_file, final_header).expect("failed to write include/q4_xdna2_layout.h");
    }
}
