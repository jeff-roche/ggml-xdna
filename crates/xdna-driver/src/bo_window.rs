use std::collections::HashMap;
use std::os::fd::RawFd;
use std::sync::Arc;

use crate::device::{BoInfo, MmapRegion, XdnaDevice};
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

struct WindowEntry {
    bo: MappedBo,
    mapping: Option<MmapRegion>,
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

/// Abstraction over `amdxdna` PRIME imports, mappings and GEM close.
pub trait BoBackend {
    fn import_dmabuf(&self, dmabuf_fd: RawFd) -> Result<(u32, Option<BoInfo>)>;
    fn close_bo(&self, handle: u32) -> Result<()>;

    fn map_bo(&self, _handle: u32, _size: usize) -> Result<(BoInfo, MmapRegion)> {
        Err(XdnaError::InvalidKernel(
            "this BO backend does not support SVA mappings",
        ))
    }
}

impl BoBackend for XdnaDevice {
    fn import_dmabuf(&self, dmabuf_fd: RawFd) -> Result<(u32, Option<BoInfo>)> {
        let handle = self.prime_fd_to_handle(dmabuf_fd)?;
        Ok((handle, None))
    }

    fn close_bo(&self, handle: u32) -> Result<()> {
        self.gem_close(handle)
    }

    fn map_bo(&self, handle: u32, size: usize) -> Result<(BoInfo, MmapRegion)> {
        // Map through the accel node so amdxdna registers the SVA address.
        let mapping = self.mmap_bo(self.get_bo_info(handle)?.map_offset, size)?;
        let info = self.get_bo_info(handle)?;
        if info.xdna_addr == 0 || info.xdna_addr == u64::MAX {
            return Err(XdnaError::InvalidKernel(
                "PRIME import has no device address",
            ));
        }
        Ok((info, mapping))
    }
}

impl<B: BoBackend> BoBackend for Arc<B> {
    fn import_dmabuf(&self, dmabuf_fd: RawFd) -> Result<(u32, Option<BoInfo>)> {
        (**self).import_dmabuf(dmabuf_fd)
    }

    fn close_bo(&self, handle: u32) -> Result<()> {
        (**self).close_bo(handle)
    }

    fn map_bo(&self, handle: u32, size: usize) -> Result<(BoInfo, MmapRegion)> {
        (**self).map_bo(handle, size)
    }
}

/// Sliding-window LRU manager for `PRIME_FD_TO_HANDLE` / `DRM_IOCTL_GEM_CLOSE`
/// enforcing the 18 GiB `amdxdna` BO mapping ceiling with zero RAM copies.
pub struct BoWindowManager<B: BoBackend = Arc<XdnaDevice>> {
    backend: B,
    max_bo_bytes: u64,
    mapped_bytes: u64,
    tick: u64,
    entries: HashMap<SlabKey, WindowEntry>,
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
            .and_then(|gb| gb.checked_mul(1024 * 1024 * 1024))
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
            entry.bo.last_used_tick = now;
            self.hits += 1;
            return Ok(entry.bo);
        }

        // Evict least-recently-used slabs until the new slab fits under max_bo_bytes.
        while self.mapped_bytes.saturating_add(byte_size) > self.max_bo_bytes {
            let lru_key = match self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.bo.last_used_tick)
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
        self.entries.insert(
            key,
            WindowEntry {
                bo: mapped,
                mapping: None,
            },
        );
        self.mapped_bytes += byte_size;
        self.imports += 1;
        Ok(mapped)
    }

    /// Acquires an import and retains its SVA mapping for the lifetime of the window entry.
    pub fn acquire_mapped(
        &mut self,
        key: SlabKey,
        dmabuf_fd: RawFd,
        byte_size: u64,
    ) -> Result<MappedBo> {
        let bo = self.acquire(key, dmabuf_fd, byte_size)?;
        let entry = self
            .entries
            .get_mut(&key)
            .expect("acquired BO is in the window");
        if entry.mapping.is_none() {
            let size = usize::try_from(bo.byte_size).map_err(|_| {
                XdnaError::InvalidKernel("shared BO size does not fit the address space")
            })?;
            let (info, mapping) = self.backend.map_bo(bo.handle, size)?;
            entry.bo.xdna_addr = info.xdna_addr;
            entry.bo.map_offset = info.map_offset;
            entry.mapping = Some(mapping);
        }
        Ok(entry.bo)
    }

    pub fn mapping(&self, key: SlabKey) -> Option<&MmapRegion> {
        self.entries.get(&key)?.mapping.as_ref()
    }

    /// Explicitly evicts a specific slab if currently mapped.
    pub fn evict_key(&mut self, key: &SlabKey) -> Result<bool> {
        if let Some(entry) = self.entries.get_mut(key) {
            // Unregister the SVA mapping before closing the GEM handle. On a
            // close error the entry still owns the handle and counts against the cap.
            if let Some(mapping) = entry.mapping.take() {
                drop(mapping);
                entry.bo.xdna_addr = 0;
            }
            self.backend.close_bo(entry.bo.handle)?;
            self.mapped_bytes -= entry.bo.byte_size;
            self.entries.remove(key);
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
    use std::fs::File;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::MetadataExt;

    struct MockBackend {
        next_handle: RefCell<u32>,
        closed: RefCell<Vec<u32>>,
        mapped: RefCell<HashMap<u32, File>>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                next_handle: RefCell::new(1),
                closed: RefCell::new(Vec::new()),
                mapped: RefCell::new(HashMap::new()),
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
            if let Some(file) = self.mapped.borrow_mut().remove(&handle) {
                let inode = file.metadata().unwrap().ino().to_string();
                let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
                // Look for this backing file, not the address. Parallel
                // threads can map something else at the just-freed address.
                assert!(
                    !maps.lines().any(|line| {
                        let mut fields = line.split_whitespace().skip(4);
                        fields.next() == Some(inode.as_str())
                            && fields.next() == Some("/memfd:ggml-xdna-bo-test")
                    }),
                    "SVA mapping must be gone before GEM_CLOSE"
                );
            }
            self.closed.borrow_mut().push(handle);
            Ok(())
        }

        fn map_bo(&self, handle: u32, size: usize) -> Result<(BoInfo, MmapRegion)> {
            let fd =
                unsafe { libc::memfd_create(c"ggml-xdna-bo-test".as_ptr(), libc::MFD_CLOEXEC) };
            assert!(fd >= 0, "{}", std::io::Error::last_os_error());
            let file = unsafe { File::from_raw_fd(fd) };
            file.set_len(size as u64).unwrap();
            let mapping = crate::mmap_fd(file.as_raw_fd(), 0, size)?;
            let address = mapping.as_ptr() as usize;
            assert!(self.mapped.borrow_mut().insert(handle, file).is_none());
            Ok((
                BoInfo {
                    handle,
                    xdna_addr: address as u64,
                    ..Default::default()
                },
                mapping,
            ))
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

    #[test]
    fn mapped_window_reuses_sva_and_unmaps_on_eviction() {
        let mut mgr = BoWindowManager::new(MockBackend::new(), 4096);
        let first = SlabKey {
            dmabuf_inode: 1,
            slab_id: 0,
        };
        let second = SlabKey {
            dmabuf_inode: 2,
            slab_id: 0,
        };
        let original = mgr.acquire_mapped(first, -1, 4096).unwrap();
        let cached = mgr.acquire_mapped(first, -1, 4096).unwrap();
        assert_eq!(cached.handle, original.handle);
        assert_eq!(cached.xdna_addr, original.xdna_addr);
        assert_eq!(
            mgr.mapping(first).unwrap().as_ptr() as u64,
            original.xdna_addr
        );

        mgr.acquire_mapped(second, -1, 4096).unwrap();
        assert!(mgr.mapping(first).is_none());
        assert_eq!(*mgr.backend.closed.borrow(), vec![original.handle]);
        assert_eq!(mgr.stats().mapped_bytes, 4096);
        mgr.clear().unwrap();
        assert!(mgr.mapping(second).is_none());
        assert_eq!(mgr.stats().mapped_bytes, 0);
    }

    #[test]
    fn looped_three_pass_schedule_has_zero_reimports_on_passes_two_and_three() {
        // Models Inkling-2-Mini's 24 physical layers with layers 6..17 looped 3 times
        // (48 effective layer visits, 5 projections per layer = 120 physical projections,
        // 240 visits per forward pass) stored across 4 shared dma-buf slabs (~0.70 GiB total).
        let slab_bytes = 200 * 1024 * 1024u64;
        let mut mgr = BoWindowManager::new(MockBackend::new(), DEFAULT_MAX_BO_BYTES);
        let slabs: Vec<SlabKey> = (0..4u64)
            .map(|i| SlabKey {
                dmabuf_inode: 4200 + i,
                slab_id: i,
            })
            .collect();

        // Build the 48-layer looped execution order: 0..6, (6..18) x 3, 18..24.
        let mut schedule = Vec::with_capacity(48);
        schedule.extend(0..6usize);
        for _pass in 0..3 {
            schedule.extend(6..18usize);
        }
        schedule.extend(18..24usize);
        assert_eq!(schedule.len(), 48);

        let mut handles_seen = HashMap::new();
        for (visit_idx, &layer) in schedule.iter().enumerate() {
            let slab = slabs[layer / 6];
            for _proj in 0..5 {
                let bo = mgr.acquire(slab, -1, slab_bytes).unwrap();
                let first_handle = *handles_seen.entry(slab).or_insert(bo.handle);
                assert_eq!(bo.handle, first_handle);
            }
            if visit_idx == 17 {
                // End of first pass through layers 6..17: slabs 0..2 imported once each.
                assert_eq!(mgr.stats().imports, 3);
                assert_eq!(mgr.stats().evictions, 0);
            }
        }
        // All 4 slabs imported exactly once across 240 projection visits (236 hits, 0 evictions).
        assert_eq!(mgr.stats().imports, 4);
        assert_eq!(mgr.stats().hits, 240 - 4);
        assert_eq!(mgr.stats().evictions, 0);
        assert_eq!(mgr.stats().mapped_bytes, 4 * slab_bytes);
    }
}
