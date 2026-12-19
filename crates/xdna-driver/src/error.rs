use thiserror::Error;

#[derive(Debug, Error)]
pub enum XdnaError {
    #[error("failed to open device {path}: {source}")]
    Open {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("ioctl {name} failed: {source}")]
    Ioctl {
        name: &'static str,
        #[source]
        source: std::io::Error,
    },

    #[error("mmap failed (size={size}, offset={offset:#x}): {source}")]
    Mmap {
        size: usize,
        offset: u64,
        #[source]
        source: std::io::Error,
    },

    #[error("slab size {slab_bytes} exceeds max_bo_bytes ceiling {max_bytes}")]
    SlabExceedsCeiling { slab_bytes: u64, max_bytes: u64 },

    #[error("fstat on dmabuf fd {fd} failed: {source}")]
    Fstat {
        fd: i32,
        #[source]
        source: std::io::Error,
    },
}

pub type Result<T> = std::result::Result<T, XdnaError>;
