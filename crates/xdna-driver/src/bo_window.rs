use std::collections::HashMap;
use std::os::fd::RawFd;
use std::sync::Arc;

use crate::device::{BoInfo, XdnaDevice};
use crate::error::{Result, XdnaError};

/// Default hard ceiling on simultaneously mapped `amdxdna` BOs (18 GiB).
/// Avoids the known ~26 GiB silent NaN buffer corruption bug in `amdxdna`.
pub const DEFAULT_MAX_BO_BYTES: u64 = 18 * 1024 * 1024 * 1024;

/// Unique cache key for a Vulkan-owned `dma-buf` slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlabKey {
    pub dmabuf_inode: u64,
    pub slab_id: u64,
}

impl SlabKey {
    /// Constructs a `SlabKey` by querying the kernel inode of `dmabuf_fd` via `fstat`.
    pub fn from_fd(dmabuf_fd: RawFd, slab_id: u64) -> Result<Self> {
        let mut st: libc::stat = unsafe { core::mem::zeroed() };
        let ret = unsafe { libc::fstat(dmabuf_fd, &mut st) };
        if ret < 0 {
            return Err(XdnaError::Fstat {
                fd: dmabuf_fd,
                source: std::io::Error::last_os_error(),
            });
        }
        Ok(Self {
            dmabuf_inode: st.st_ino,
            slab_id,
        })
    }
}

/// Metadata for a currently mapped `amdxdna` BO handle.
#[derive(Clone, Copy, Debug)]
pub struct MappedBo {
    pub handle: u32,
    pub byte_size: u64,
    pub xdna_addr: u64,
    pub map_offset: u64,
    last_used_tick: u64,
}

/// Statistics tracked by `BoWindowManager`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoWindowStats {
    pub mapped_bytes: u64,
    pub max_bo_bytes: u64,
    pub active_slabs: usize,
    pub imports: u64,
    pub hits: u64,
    pub evictions: u64,
}

/// Abstraction over `amdxdna` PRIME import / GEM close to enable deterministic unit tests.
pub trait BoBackend {
    fn import_dmabuf(&self, dmabuf_fd: RawFd) -> Result<(u32, Option<BoInfo>)>;
    fn close_bo(&self, handle: u32) -> Result<()>;
}

impl BoBackend for XdnaDevice {
    fn import_dmabuf(&self, dmabuf_fd: RawFd) -> Result<(u32, Option<BoInfo>)> {
        let handle = self.prime_fd_to_handle(dmabuf_fd)?;
        Ok((handle, None))
    }

    fn close_bo(&self, handle: u32) -> Result<()> {
        self.gem_close(handle)
    }
}

impl<B: BoBackend> BoBackend for Arc<B> {
    fn import_dmabuf(&self, dmabuf_fd: RawFd) -> Result<(u32, Option<BoInfo>)> {
        (**self).import_dmabuf(dmabuf_fd)
    }

    fn close_bo(&self, handle: u32) -> Result<()> {
        (**self).close_bo(handle)
    }
}

/// Sliding-window LRU manager for `PRIME_FD_TO_HANDLE` / `DRM_IOCTL_GEM_CLOSE`
/// enforcing the 18 GiB `amdxdna` BO mapping ceiling with zero RAM copies.
pub struct BoWindowManager<B: BoBackend = Arc<XdnaDevice>> {
    backend: B,
    max_bo_bytes: u64,
    mapped_bytes: u64,
    tick: u64,
    entries: HashMap<SlabKey, MappedBo>,
    imports: u64,
    hits: u64,
    evictions: u64,
}

impl<B: BoBackend> BoWindowManager<B> {
    /// Creates a new manager with the specified `max_bo_bytes` ceiling.
    pub fn new(backend: B, max_bo_bytes: u64) -> Self {
        Self {
            backend,
            max_bo_bytes,
            mapped_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            imports: 0,
            hits: 0,
            evictions: 0,
        }
    }

    /// Creates a new manager using `GGML_XDNA_MAX_BO_GB` (default `18` GiB).
    pub fn from_env(backend: B) -> Self {
        let max_bytes = std::env::var("GGML_XDNA_MAX_BO_GB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&gb| gb > 0)
            .map(|gb| gb * 1024 * 1024 * 1024)
            .unwrap_or(DEFAULT_MAX_BO_BYTES);
        Self::new(backend, max_bytes)
    }

    pub fn stats(&self) -> BoWindowStats {
        BoWindowStats {
            mapped_bytes: self.mapped_bytes,
            max_bo_bytes: self.max_bo_bytes,
            active_slabs: self.entries.len(),
            imports: self.imports,
            hits: self.hits,
            evictions: self.evictions,
        }
    }

    /// Acquires a mapped `amdxdna` GEM BO handle for `(key, dmabuf_fd, byte_size)`.
    /// Evicts least-recently-used slabs via `DRM_IOCTL_GEM_CLOSE` if importing
    /// would exceed `max_bo_bytes`.
    pub fn acquire(&mut self, key: SlabKey, dmabuf_fd: RawFd, byte_size: u64) -> Result<MappedBo> {
        if byte_size > self.max_bo_bytes {
            return Err(XdnaError::SlabExceedsCeiling {
                slab_bytes: byte_size,
                max_bytes: self.max_bo_bytes,
            });
        }

        self.tick += 1;
        let now = self.tick;

        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used_tick = now;
            self.hits += 1;
            return Ok(*entry);
        }

        // Evict least-recently-used slabs until the new slab fits under max_bo_bytes.
        while self.mapped_bytes.saturating_add(byte_size) > self.max_bo_bytes {
            let lru_key = match self
                .entries
                .iter()
                .min_by_key(|(_, v)| v.last_used_tick)
                .map(|(k, _)| *k)
            {
                Some(k) => k,
                None => break,
            };
            self.evict_key(&lru_key)?;
        }

        let (handle, info) = self.backend.import_dmabuf(dmabuf_fd)?;
        let mapped = MappedBo {
            handle,
            byte_size,
            xdna_addr: info.map(|i| i.xdna_addr).unwrap_or(0),
            map_offset: info.map(|i| i.map_offset).unwrap_or(0),
            last_used_tick: now,
        };
        self.entries.insert(key, mapped);
        self.mapped_bytes += byte_size;
        self.imports += 1;
        Ok(mapped)
    }

    /// Explicitly evicts a specific slab if currently mapped.
    pub fn evict_key(&mut self, key: &SlabKey) -> Result<bool> {
        if let Some(entry) = self.entries.remove(key) {
            self.backend.close_bo(entry.handle)?;
            self.mapped_bytes = self.mapped_bytes.saturating_sub(entry.byte_size);
            self.evictions += 1;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Closes all currently mapped GEM handles and resets `mapped_bytes` to 0.
    pub fn clear(&mut self) -> Result<()> {
        let keys: Vec<SlabKey> = self.entries.keys().copied().collect();
        for key in keys {
            self.evict_key(&key)?;
        }
        Ok(())
    }
}

impl<B: BoBackend> Drop for BoWindowManager<B> {
    fn drop(&mut self) {
        let _ = self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    struct MockBackend {
        next_handle: RefCell<u32>,
        closed: RefCell<Vec<u32>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                next_handle: RefCell::new(1),
                closed: RefCell::new(Vec::new()),
            }
        }
    }

    impl BoBackend for MockBackend {
        fn import_dmabuf(&self, _dmabuf_fd: RawFd) -> Result<(u32, Option<BoInfo>)> {
            let mut h = self.next_handle.borrow_mut();
            let handle = *h;
            *h += 1;
            Ok((handle, None))
        }

        fn close_bo(&self, handle: u32) -> Result<()> {
            self.closed.borrow_mut().push(handle);
            Ok(())
        }
    }

    #[test]
    fn test_lru_eviction_at_18gib_ceiling() {
        let gib = 1024u64 * 1024 * 1024;
        let backend = MockBackend::new();
        let mut mgr = BoWindowManager::new(backend, 18 * gib);

        // Import 18 slabs of 1 GiB each -> hits ceiling exactly with 0 evictions.
        for i in 0..18u64 {
            let key = SlabKey {
                dmabuf_inode: 1000 + i,
                slab_id: i,
            };
            let bo = mgr.acquire(key, -1, gib).unwrap();
            assert_eq!(bo.handle, (i + 1) as u32);
        }
        assert_eq!(mgr.stats().mapped_bytes, 18 * gib);
        assert_eq!(mgr.stats().evictions, 0);

        // Touch slab 0 so slab 1 becomes the LRU victim.
        let key0 = SlabKey {
            dmabuf_inode: 1000,
            slab_id: 0,
        };
        let bo0 = mgr.acquire(key0, -1, gib).unwrap();
        assert_eq!(bo0.handle, 1);
        assert_eq!(mgr.stats().hits, 1);

        // Import slabs 18 and 19 -> must evict slabs 1 (handle 2) and 2 (handle 3).
        for i in 18..20u64 {
            let key = SlabKey {
                dmabuf_inode: 1000 + i,
                slab_id: i,
            };
            mgr.acquire(key, -1, gib).unwrap();
            assert!(mgr.stats().mapped_bytes <= 18 * gib);
        }

        assert_eq!(mgr.stats().evictions, 2);
        assert_eq!(mgr.stats().active_slabs, 18);
        assert_eq!(*mgr.backend.closed.borrow(), vec![2, 3]);
    }
}
