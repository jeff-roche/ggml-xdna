use q4_xdna2_abi::Q4Xdna2Tile;

#[derive(Clone, Copy)]
pub(crate) struct CacheFlush {
    line_bytes: usize,
    optimized: bool,
}

impl CacheFlush {
    pub(crate) fn detect() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{__cpuid, __cpuid_count};

            let cpu = __cpuid(1);
            let line_bytes = ((cpu.ebx >> 8) & 0xff) as usize * 8;
            if cpu.edx & (1 << 19) == 0 || !line_bytes.is_power_of_two() {
                return None;
            }
            let optimized = __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ebx & (1 << 23) != 0;
            Some(Self {
                line_bytes,
                optimized,
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        None
    }

    #[inline]
    pub(crate) fn tile(self, tile: &Q4Xdna2Tile) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let base = std::ptr::from_ref(tile).cast::<u8>();
            let first = self.line_bytes - (base.addr() & (self.line_bytes - 1));
            let lines = std::iter::once(0)
                .chain((first..std::mem::size_of_val(tile)).step_by(self.line_bytes));
            if self.optimized {
                for line in lines {
                    std::arch::asm!("clflushopt [{address}]", address = in(reg) base.add(line),
                        options(nostack, preserves_flags));
                }
            } else {
                for line in lines {
                    std::arch::x86_64::_mm_clflush(base.add(line));
                }
            }
        }
    }

    pub(crate) fn finish(self) {
        // Each worker must order its own CLFLUSHOPT operations before the
        // caller publishes the tensor with one MFENCE.
        #[cfg(target_arch = "x86_64")]
        {
            rayon::broadcast(|_| unsafe { std::arch::x86_64::_mm_sfence() });
            unsafe { std::arch::x86_64::_mm_mfence() };
        }
    }
}
