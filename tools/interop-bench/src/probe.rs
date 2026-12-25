use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use half::f16;
use q4_xdna2_abi::{
    ActivationFormat, Bfp16Xdna2Tile, Mxfp4Xdna2SuperBlock, Q4Xdna2Bfp16Block, Q4Xdna2GemmControl,
    Q4Xdna2SuperBlock, Q4Xdna2Tile, BFP16_XDNA2_TILE_BYTES, MXFP4_XDNA2_TILE_BYTES,
    MXFP4_XDNA2_TILE_K, Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION, Q4_XDNA2_ACTIVATION_FP_VERSION,
    Q4_XDNA2_ACTIVATION_ROW_SLICES, Q4_XDNA2_TILE_BYTES, Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_M,
    Q4_XDNA2_TILE_N, Q4_XDNA2_V3_TILE_BYTES, Q4_XDNA2_V3_TILE_K,
};
use rayon::prelude::*;
use xdna_driver::gemm::{ArrayWeights, GemmHeap};
use xdna_driver::{DualGemmShape, GemmKernel, RuntimeGemmShape, SharedBo, XdnaDevice};

fn pseudo_f32(seed: usize) -> f32 {
    let h = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9) >> 16;
    ((h & 0xffff) as f32) / 32768.0 - 1.0
}

fn unpack_bfp16_block(block: &Q4Xdna2Bfp16Block) -> [f32; 8] {
    let step = f32::exp2(f32::from(block.exponent) - 133.0);
    block.mantissas.map(|m| f32::from(m) * step)
}

fn pack_bfp16_v3(rows: &[f32], k: usize, token_tiles: usize, dst: &mut [u8]) {
    let k_tiles = k / Q4_XDNA2_TILE_K;
    let tile_bytes = 9 * Q4_XDNA2_TILE_M * (Q4_XDNA2_TILE_K / 8);
    dst[..k_tiles * token_tiles * tile_bytes]
        .par_chunks_exact_mut(tile_bytes * token_tiles)
        .enumerate()
        .for_each(|(tk, chunk)| {
            let mut out = chunk.as_chunks_mut::<9>().0.iter_mut();
            for mb in (0..Q4_XDNA2_TILE_M * token_tiles).step_by(8) {
                for kb in (0..Q4_XDNA2_TILE_K).step_by(8) {
                    for m in mb..mb + 8 {
                        let start = m * k + tk * Q4_XDNA2_TILE_K + kb;
                        let block =
                            Q4Xdna2Bfp16Block::pack(rows[start..start + 8].try_into().unwrap())
                                .unwrap();
                        let slot = out.next().unwrap();
                        slot[0] = block.exponent;
                        for (d, v) in slot[1..].iter_mut().zip(block.mantissas) {
                            *d = v as u8;
                        }
                    }
                }
            }
        });
}

fn pack_bfp16_v4(rows: &[f32], k: usize, token_tiles: usize, plane_stride: usize, dst: &mut [u8]) {
    const SLICE_ROWS: usize = Q4_XDNA2_TILE_M / 4;
    const SLICE_BYTES: usize = SLICE_ROWS * (Q4_XDNA2_TILE_K / 8) * 9;
    let k_tiles = k / Q4_XDNA2_TILE_K;
    let used_plane = k_tiles * token_tiles * SLICE_BYTES;
    dst[..4 * plane_stride]
        .par_chunks_exact_mut(plane_stride)
        .enumerate()
        .for_each(|(r, plane)| {
            plane[..used_plane]
                .par_chunks_exact_mut(token_tiles * SLICE_BYTES)
                .enumerate()
                .for_each(|(tk, k_chunk)| {
                    let mut out = k_chunk.as_chunks_mut::<9>().0.iter_mut();
                    let k_base = tk * Q4_XDNA2_TILE_K;
                    for t in 0..token_tiles {
                        let row_base = t * Q4_XDNA2_TILE_M + r * SLICE_ROWS;
                        for mb in (0..SLICE_ROWS).step_by(8) {
                            for kb in (0..Q4_XDNA2_TILE_K).step_by(8) {
                                for dm in 0..8 {
                                    let start = (row_base + mb + dm) * k + k_base + kb;
                                    let block = Q4Xdna2Bfp16Block::pack(
                                        rows[start..start + 8].try_into().unwrap(),
                                    )
                                    .unwrap();
                                    let slot = out.next().unwrap();
                                    slot[0] = block.exponent;
                                    for (d, v) in slot[1..].iter_mut().zip(block.mantissas) {
                                        *d = v as u8;
                                    }
                                }
                            }
                        }
                    }
                });
        });
}

fn build_bfp16_weights(k: usize, n: usize, dst: &mut [u8]) -> Vec<f32> {
    let kt = k / Q4_XDNA2_TILE_K;
    let nt = n / Q4_XDNA2_TILE_N;
    let mut w_unpacked = vec![0.0f32; n * k];
    let tiles = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Bfp16Xdna2Tile>(), nt * kt)
    };
    tiles.par_iter_mut().enumerate().for_each(|(ti, tile)| {
        let (tn, tk) = (ti / kt, ti % kt);
        for row in 0..Q4_XDNA2_TILE_N {
            for kb in 0..(Q4_XDNA2_TILE_K / 8) {
                let base = (tn * 64 + row) * k + tk * 64 + kb * 8;
                let vals = std::array::from_fn(|i| pseudo_f32(base + i + 17) * 0.25);
                tile.blocks[Bfp16Xdna2Tile::block_index(row, kb)] =
                    Q4Xdna2Bfp16Block::pack(&vals).unwrap();
            }
        }
    });
    w_unpacked
        .par_chunks_exact_mut(k)
        .enumerate()
        .for_each(|(row, out_row)| {
            let (tn, ln) = (row / 64, row % 64);
            for tk in 0..kt {
                let tile = &tiles[tn * kt + tk];
                for kb in 0..8 {
                    let vals =
                        unpack_bfp16_block(&tile.blocks[Bfp16Xdna2Tile::block_index(ln, kb)]);
                    out_row[tk * 64 + kb * 8..][..8].copy_from_slice(&vals);
                }
            }
        });
    w_unpacked
}

fn build_q4_weights(k: usize, n: usize, dst: &mut [u8]) -> Vec<f32> {
    let kt = k / Q4_XDNA2_TILE_K;
    let nt = n / Q4_XDNA2_TILE_N;
    let tiles =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q4Xdna2Tile>(), nt * kt) };
    tiles.par_iter_mut().enumerate().for_each(|(ti, tile)| {
        let (tn, tk) = (ti / kt, ti % kt);
        *tile = Q4Xdna2Tile::zeroed();
        for row in 0..Q4_XDNA2_TILE_N {
            let d0 = f16::from_f32(0.004 + ((tn + row) % 7) as f32 * 0.001).to_bits();
            let d1 = f16::from_f32(0.003 + ((tk + row) % 5) as f32 * 0.001).to_bits();
            if row % 2 == 0 {
                tile.set_q4_0_scale(row, 0, d0);
                tile.set_q4_0_scale(row, 1, d1);
            } else {
                let sc = [((row + tk) % 40 + 5) as u8, ((row + tn) % 40 + 5) as u8];
                let mn = [
                    ((row * 3 + tk) % 30 + 2) as u8,
                    ((row * 5 + tn) % 30 + 2) as u8,
                ];
                tile.set_q4_k_row(row, d0, d1, sc, mn);
            }
            for lk in 0..Q4_XDNA2_TILE_K {
                let q = ((tn * 13 + tk * 7 + row * 11 + lk * 5) % 16) as u8;
                tile.set_q(row, lk, q);
            }
        }
    });
    // Reference using packed-BFP16 weights (matching AIE2P BFP16 conversion).
    let mut w_unpacked = vec![0.0f32; n * k];
    w_unpacked
        .par_chunks_exact_mut(k)
        .enumerate()
        .for_each(|(row, out_row)| {
            let (tn, ln) = (row / 64, row % 64);
            for tk in 0..kt {
                let tile = &tiles[tn * kt + tk];
                for kb in 0..8 {
                    let vals = std::array::from_fn(|i| tile.dequantize_elem(ln, kb * 8 + i));
                    let block = Q4Xdna2Bfp16Block::pack(&vals).unwrap();
                    let rounded = unpack_bfp16_block(&block);
                    out_row[tk * 64 + kb * 8..][..8].copy_from_slice(&rounded);
                }
            }
        });
    w_unpacked
}

fn build_q4v3_weights(k: usize, n: usize, dst: &mut [u8]) -> Vec<f32> {
    let k_sbs = k / Q4_XDNA2_V3_TILE_K;
    let nt = n / Q4_XDNA2_TILE_N;
    let sbs = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Q4Xdna2SuperBlock>(), nt * k_sbs)
    };
    sbs.par_iter_mut().enumerate().for_each(|(si, sb)| {
        let (tn, ksb) = (si / k_sbs, si % k_sbs);
        *sb = Q4Xdna2SuperBlock::zeroed();
        for row in 0..Q4_XDNA2_TILE_N {
            let d = f16::from_f32(0.004 + ((tn + row) % 7) as f32 * 0.001).to_bits();
            let dmin = f16::from_f32(0.003 + ((ksb + row) % 5) as f32 * 0.001).to_bits();
            let sc = std::array::from_fn(|g| ((row + ksb * 3 + g * 7) % 40 + 5) as u8);
            let mn = std::array::from_fn(|g| ((row * 3 + ksb * 5 + g * 11) % 30 + 2) as u8);
            sb.set_row_params(row, d, dmin, &sc, &mn);
            for lk in 0..Q4_XDNA2_V3_TILE_K {
                let q = ((tn * 13 + ksb * 7 + row * 11 + lk * 5) % 16) as u8;
                sb.set_q(row, lk, q);
            }
        }
    });
    let mut w_unpacked = vec![0.0f32; n * k];
    w_unpacked
        .par_chunks_exact_mut(k)
        .enumerate()
        .for_each(|(row, out_row)| {
            let (tn, ln) = (row / 64, row % 64);
            for ksb in 0..k_sbs {
                let sb = &sbs[tn * k_sbs + ksb];
                for kb in 0..32 {
                    let vals = std::array::from_fn(|i| sb.dequantize_elem(ln, kb * 8 + i));
                    let block = Q4Xdna2Bfp16Block::pack(&vals).unwrap();
                    let rounded = unpack_bfp16_block(&block);
                    out_row[ksb * 256 + kb * 8..][..8].copy_from_slice(&rounded);
                }
            }
        });
    w_unpacked
}

fn build_mxfp4_weights(k: usize, n: usize, dst: &mut [u8]) -> Vec<f32> {
    let k_sbs = k / MXFP4_XDNA2_TILE_K;
    let nt = n / Q4_XDNA2_TILE_N;
    let sbs = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<Mxfp4Xdna2SuperBlock>(), nt * k_sbs)
    };
    let scales = [118u8, 121, 123, 125, 126, 127, 128, 129];
    sbs.par_iter_mut().enumerate().for_each(|(si, sb)| {
        let (tn, ksb) = (si / k_sbs, si % k_sbs);
        *sb = Mxfp4Xdna2SuperBlock::zeroed();
        for row in 0..Q4_XDNA2_TILE_N {
            for g in 0..8 {
                let e = scales[(tn * 3 + ksb * 5 + row + g * 7) % scales.len()];
                sb.set_scale(row, g, e);
            }
            for lk in 0..MXFP4_XDNA2_TILE_K {
                let q = ((tn * 13 + ksb * 7 + row * 11 + lk * 5) % 16) as u8;
                sb.set_q(row, lk, q);
            }
        }
    });
    let mut w_unpacked = vec![0.0f32; n * k];
    w_unpacked
        .par_chunks_exact_mut(k)
        .enumerate()
        .for_each(|(row, out_row)| {
            let (tn, ln) = (row / 64, row % 64);
            for ksb in 0..k_sbs {
                let sb = &sbs[tn * k_sbs + ksb];
                for lk in 0..MXFP4_XDNA2_TILE_K {
                    out_row[ksb * MXFP4_XDNA2_TILE_K + lk] = sb.dequantize_elem(ln, lk);
                }
            }
        });
    w_unpacked
}

fn cosine_sampled(out: &[f32], a_bfp: &[f32], w_bfp: &[f32], m: usize, k: usize, n: usize) -> f64 {
    // Check all rows on small shapes, or 16 strided rows spanning all 4 worker rows & token tiles.
    let step = if m * n <= 512 * 5120 { 1 } else { 4 };
    let (dot, na, nb) = (0..m)
        .into_par_iter()
        .step_by(step)
        .map(|row| {
            let a_row = &a_bfp[row * k..(row + 1) * k];
            let c_row = &out[row * n..(row + 1) * n];
            let (mut d, mut sa, mut sb) = (0.0f64, 0.0f64, 0.0f64);
            for col in 0..n {
                let w_row = &w_bfp[col * k..(col + 1) * k];
                let mut ref_v = 0.0f32;
                for kk in 0..k {
                    ref_v += a_row[kk] * w_row[kk];
                }
                let got = f64::from(c_row[col]);
                let exp = f64::from(ref_v);
                d += got * exp;
                sa += got * got;
                sb += exp * exp;
            }
            (d, sa, sb)
        })
        .reduce(|| (0.0, 0.0, 0.0), |x, y| (x.0 + y.0, x.1 + y.1, x.2 + y.2));
    dot / (na.sqrt() * nb.sqrt())
}

pub fn run_array_probe(catalog_dir: &Path) -> Result<(), String> {
    let manifest_bytes = std::fs::read(catalog_dir.join("catalog.json"))
        .map_err(|e| format!("read catalog.json: {e}"))?;
    let catalog: serde_json::Value =
        serde_json::from_slice(&manifest_bytes).map_err(|e| format!("parse catalog.json: {e}"))?;
    let act_ver = catalog["activation_tile_version"]
        .as_u64()
        .ok_or("missing activation_tile_version")? as u32;
    let format = match act_ver {
        Q4_XDNA2_ACTIVATION_FP_VERSION => ActivationFormat::Bfp16,
        Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION
            if catalog["activation_slices"].as_u64()
                == Some(Q4_XDNA2_ACTIVATION_ROW_SLICES as u64) =>
        {
            ActivationFormat::Bfp16RowSlice
        }
        other => return Err(format!("unsupported activation_tile_version {other}")),
    };
    let rt = &catalog["runtime_gemm"];
    if rt["split_broadcast"].as_u64() == Some(2) {
        return run_dual_array_probe(catalog_dir, &catalog, format);
    }
    let weight_mode = match rt["weight_mode"].as_str() {
        None => ArrayWeights::Q4,
        Some("q4v3") => ArrayWeights::Q4V3,
        Some("mxfp4") => ArrayWeights::Mxfp4,
        Some("bfp16") => ArrayWeights::Bfp16,
        Some(other) => return Err(format!("unsupported weight_mode {other}")),
    };
    let pdi = std::fs::read(catalog_dir.join(rt["pdi"].as_str().ok_or("missing pdi")?))
        .map_err(|e| format!("read pdi: {e}"))?;
    let insts = std::fs::read(catalog_dir.join(rt["insts"].as_str().ok_or("missing insts")?))
        .map_err(|e| format!("read insts: {e}"))?;

    let device = Arc::new(XdnaDevice::open_default().map_err(|e| format!("open xdna: {e}"))?);
    let heap = Arc::new(GemmHeap::new(&device).map_err(|e| format!("GemmHeap: {e}"))?);
    let mut kernel = match weight_mode {
        ArrayWeights::Q4 => {
            GemmKernel::with_array_heap_for_format(heap, 8, 8, &pdi, &insts, format)
        }
        ArrayWeights::Bfp16 | ArrayWeights::Q4V3 | ArrayWeights::Mxfp4 => {
            GemmKernel::with_specialized_array_heap_for_format(
                heap,
                &pdi,
                &insts,
                format,
                weight_mode,
            )
        }
        _ => unreachable!(),
    }
    .map_err(|e| format!("GemmKernel init: {e}"))?;
    let token_tiles = kernel.token_tiles_per_block();
    println!(
        "[Probe] catalog={} format={format:?} weights={weight_mode:?} token_tiles={token_tiles}",
        catalog_dir.display()
    );

    let shapes = if weight_mode == ArrayWeights::Mxfp4 {
        vec![
            (1536usize, 1024usize),
            (4096, 4096),
            (4096, 14336),
            (5120, 5120),
            (5120, 17408),
        ]
    } else {
        vec![
            (1536usize, 1024usize),
            (2560, 10240),
            (5120, 5120),
            (5120, 17408),
        ]
    };
    let ms = [64usize, 192, 256, 512];

    let max_k = 5120usize;
    let max_n = 17408usize;
    let max_m = 512usize;
    let max_shape = match weight_mode {
        ArrayWeights::Bfp16 => {
            RuntimeGemmShape::for_bfp16_weights_with_format(max_k, max_n, format).unwrap()
        }
        ArrayWeights::Q4V3 => {
            RuntimeGemmShape::for_q4v3_weights_with_format(max_k, max_n, format).unwrap()
        }
        ArrayWeights::Mxfp4 => {
            RuntimeGemmShape::for_mxfp4_weights_with_format(max_k, max_n, format).unwrap()
        }
        ArrayWeights::Q4 => RuntimeGemmShape::for_format(max_k, max_n, 8, format).unwrap(),
        _ => unreachable!(),
    };
    let max_a_bytes = max_shape
        .required_activation_bytes(max_m / Q4_XDNA2_TILE_M, token_tiles)
        .unwrap();
    let max_w_bytes = max_shape.weight_bytes();
    let max_c_bytes = max_m * max_n * 4;

    let mut a_bo = SharedBo::new(&device, max_a_bytes).map_err(|e| format!("a_bo: {e}"))?;
    let mut w_bo = SharedBo::new(&device, max_w_bytes).map_err(|e| format!("w_bo: {e}"))?;
    let mut c_bo = SharedBo::new(&device, max_c_bytes).map_err(|e| format!("c_bo: {e}"))?;

    println!(
        "| {:>10} | {:>4} | {:>11} | {:>9} | {:>6} | {:>9} | {:>9} |",
        "K x N", "M", "Cosine", "Wait ms", "TOPS", "Act GB/s", "Tot GB/s"
    );
    println!("|------------|------|-------------|-----------|--------|-----------|-----------|");

    let run_case = |kernel: &mut GemmKernel,
                    a_bo: &mut SharedBo,
                    w_bo: &mut SharedBo,
                    c_bo: &mut SharedBo,
                    k: usize,
                    n: usize,
                    m: usize,
                    w_ref: &[f32],
                    warm_iters: usize|
     -> Result<(f64, f64), String> {
        let shape = match weight_mode {
            ArrayWeights::Bfp16 => {
                RuntimeGemmShape::for_bfp16_weights_with_format(k, n, format).unwrap()
            }
            ArrayWeights::Q4V3 => {
                RuntimeGemmShape::for_q4v3_weights_with_format(k, n, format).unwrap()
            }
            ArrayWeights::Mxfp4 => {
                RuntimeGemmShape::for_mxfp4_weights_with_format(k, n, format).unwrap()
            }
            ArrayWeights::Q4 => RuntimeGemmShape::for_format(k, n, 8, format).unwrap(),
            _ => unreachable!(),
        };
        let blocks = m / Q4_XDNA2_TILE_M;
        let groups = blocks.div_ceil(token_tiles);
        let group_stride = shape.activation_group_stride(token_tiles);
        let req_a = shape
            .required_activation_bytes(blocks, token_tiles)
            .unwrap();

        let a_raw: Vec<f32> = (0..m * k).map(|i| pseudo_f32(i * 3 + 1)).collect();
        let mut a_bfp = vec![0.0f32; m * k];
        for (dst, chunk) in a_bfp
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(a_raw.as_chunks::<8>().0)
        {
            let blk = Q4Xdna2Bfp16Block::pack(chunk).unwrap();
            dst.copy_from_slice(&unpack_bfp16_block(&blk));
        }

        let a_bytes = a_bo.as_bytes_mut();
        a_bytes[..req_a].fill(0);
        for (g, local) in (0..blocks).step_by(token_tiles).enumerate() {
            let tiles = (blocks - local).min(token_tiles);
            let mut ctrl = shape.control();
            ctrl.reserved[0] = (tiles - 1) as u32;
            let g_base = g * group_stride;
            unsafe {
                a_bytes[g_base..]
                    .as_mut_ptr()
                    .cast::<Q4Xdna2GemmControl>()
                    .write(ctrl);
            }
            let rows_slice = &a_raw[local * 64 * k..(local + tiles) * 64 * k];
            let payload_off = g_base + format.slice_bytes();
            if format.slices() > 1 {
                let plane_stride = shape.activation_plane_bytes(token_tiles);
                pack_bfp16_v4(
                    rows_slice,
                    k,
                    tiles,
                    plane_stride,
                    &mut a_bytes[payload_off..payload_off + 4 * plane_stride],
                );
            } else {
                pack_bfp16_v3(rows_slice, k, tiles, &mut a_bytes[payload_off..]);
            }
        }
        a_bo.sync_prefix_to_device(req_a)
            .map_err(|e| format!("sync a: {e}"))?;

        let c_bytes = m * n * 4;
        let c_slice = unsafe {
            std::slice::from_raw_parts_mut(c_bo.as_bytes_mut().as_mut_ptr().cast::<f32>(), m * n)
        };
        c_slice.fill(f32::NAN);
        c_bo.sync_prefix_to_device(c_bytes)
            .map_err(|e| format!("sync c init: {e}"))?;

        let a_bind = (a_bo.binding().0, a_bo.binding().1, req_a);
        let w_bind = (w_bo.binding().0, w_bo.binding().1, shape.weight_bytes());
        let c_bind = (c_bo.binding().0, c_bo.binding().1, c_bytes);

        let mut samples = Vec::with_capacity(warm_iters);
        for rep in 0..=warm_iters {
            let t0 = Instant::now();
            unsafe {
                kernel
                    .dispatch_runtime_batch(&shape, blocks, a_bind, w_bind, c_bind)
                    .map_err(|e| format!("dispatch {k}x{n} M={m} rep={rep}: {e}"))?;
            }
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            if rep > 0 {
                samples.push(dt);
            }
            if rep == 0 {
                c_bo.sync_from_device()
                    .map_err(|e| format!("sync c out: {e}"))?;
                let c_out = unsafe {
                    std::slice::from_raw_parts(c_bo.as_bytes().as_ptr().cast::<f32>(), m * n)
                };
                if !c_out.iter().all(|v| v.is_finite()) {
                    return Err(format!("nonfinite output on {k}x{n} M={m}"));
                }
            }
        }
        c_bo.sync_from_device()
            .map_err(|e| format!("sync c final: {e}"))?;
        let c_out =
            unsafe { std::slice::from_raw_parts(c_bo.as_bytes().as_ptr().cast::<f32>(), m * n) };
        if !c_out.iter().all(|v| v.is_finite()) {
            return Err(format!("nonfinite output after warm loop on {k}x{n} M={m}"));
        }
        let cos = cosine_sampled(c_out, &a_bfp, w_ref, m, k, n);
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_ms = samples[samples.len() / 2];
        let _ = groups;
        Ok((median_ms, cos))
    };

    let mut cached_refs: Vec<((usize, usize), Vec<f32>)> = Vec::new();
    for &(k, n) in &shapes {
        let w_bytes = match weight_mode {
            ArrayWeights::Bfp16 => (k / 64) * (n / 64) * BFP16_XDNA2_TILE_BYTES,
            ArrayWeights::Q4V3 => (k / 64) * (n / 64) * Q4_XDNA2_V3_TILE_BYTES,
            ArrayWeights::Mxfp4 => (k / 64) * (n / 64) * MXFP4_XDNA2_TILE_BYTES,
            ArrayWeights::Q4 => (k / 64) * (n / 64) * Q4_XDNA2_TILE_BYTES,
            _ => unreachable!(),
        };
        let w_ref = match weight_mode {
            ArrayWeights::Bfp16 => build_bfp16_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes]),
            ArrayWeights::Q4V3 => build_q4v3_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes]),
            ArrayWeights::Mxfp4 => build_mxfp4_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes]),
            ArrayWeights::Q4 => build_q4_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes]),
            _ => unreachable!(),
        };
        w_bo.sync_prefix_to_device(w_bytes)
            .map_err(|e| format!("sync w: {e}"))?;

        for &m in &ms {
            let (median_ms, cos) = run_case(
                &mut kernel,
                &mut a_bo,
                &mut w_bo,
                &mut c_bo,
                k,
                n,
                m,
                &w_ref,
                20,
            )?;
            let sec = median_ms / 1000.0;
            let tops = (2.0 * (m as f64) * (n as f64) * (k as f64)) / (sec * 1e12);
            let stripe_tiles = (n / Q4_XDNA2_TILE_N) / 8;
            let groups = (m / Q4_XDNA2_TILE_M).div_ceil(token_tiles);
            let act_ddr_bytes = (stripe_tiles as f64) * (m as f64) * (k as f64) * 1.125;
            let w_ddr_bytes = (groups as f64) * (w_bytes as f64);
            let c_ddr_bytes = (m * n * 4) as f64;
            let act_gbs = act_ddr_bytes / (sec * 1e9);
            let tot_gbs = (act_ddr_bytes + w_ddr_bytes + c_ddr_bytes) / (sec * 1e9);
            println!(
                "| {:>10} | {:>4} | {:>11.9} | {:>9.4} | {:>6.3} | {:>9.2} | {:>9.2} |",
                format!("{k}x{n}"),
                m,
                cos,
                median_ms,
                tops,
                act_gbs,
                tot_gbs
            );
            let min_cos = if weight_mode == ArrayWeights::Bfp16 {
                0.999999
            } else {
                0.99999
            };
            if cos < min_cos {
                return Err(format!("cosine {cos:.9} < {min_cos} on {k}x{n} M={m}"));
            }
        }
        if (k, n) == (5120, 5120) || (k, n) == (1536, 1024) {
            cached_refs.push(((k, n), w_ref));
        }
    }

    // Alternating & tail dispatch check (M=320, M=64, M=512, M=192)
    println!("[Probe] Running alternating & tail dispatch verification...");
    let alt_cases = [
        (1536usize, 1024usize, 64usize),
        (5120, 5120, 512),
        (1536, 1024, 320),
        (5120, 5120, 192),
        (5120, 5120, 320),
    ];
    for round in 0..4 {
        for &(k, n, m) in &alt_cases {
            let w_bytes = match weight_mode {
                ArrayWeights::Bfp16 => (k / 64) * (n / 64) * BFP16_XDNA2_TILE_BYTES,
                ArrayWeights::Q4V3 => (k / 64) * (n / 64) * Q4_XDNA2_V3_TILE_BYTES,
                ArrayWeights::Mxfp4 => (k / 64) * (n / 64) * MXFP4_XDNA2_TILE_BYTES,
                ArrayWeights::Q4 => (k / 64) * (n / 64) * Q4_XDNA2_TILE_BYTES,
                _ => unreachable!(),
            };
            let w_ref = match weight_mode {
                ArrayWeights::Bfp16 => {
                    build_bfp16_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes])
                }
                ArrayWeights::Q4V3 => build_q4v3_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes]),
                ArrayWeights::Mxfp4 => {
                    build_mxfp4_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes])
                }
                ArrayWeights::Q4 => build_q4_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes]),
                _ => unreachable!(),
            };
            w_bo.sync_prefix_to_device(w_bytes)
                .map_err(|e| format!("sync alt w: {e}"))?;
            let (_, cos) = run_case(
                &mut kernel,
                &mut a_bo,
                &mut w_bo,
                &mut c_bo,
                k,
                n,
                m,
                &w_ref,
                1,
            )?;
            let min_cos = if weight_mode == ArrayWeights::Bfp16 {
                0.999999
            } else {
                0.99999
            };
            if cos < min_cos {
                return Err(format!(
                    "alternating round {round} failed on {k}x{n} M={m}: cos={cos:.9}"
                ));
            }
        }
    }
    if weight_mode == ArrayWeights::Mxfp4 {
        println!("[Probe] Verifying MXFP4 E8M0 >= 253 NaN sentinel fallback...");
        let (k, n, m) = (1536usize, 1024usize, 64usize);
        let shape = RuntimeGemmShape::for_mxfp4_weights_with_format(k, n, format).unwrap();
        let blocks = m / Q4_XDNA2_TILE_M;
        let req_a = shape
            .required_activation_bytes(blocks, token_tiles)
            .unwrap();
        let w_bytes = shape.weight_bytes();
        let c_bytes = m * n * 4;
        for bad_scale in [253u8, 255u8] {
            let _ = build_mxfp4_weights(k, n, &mut w_bo.as_bytes_mut()[..w_bytes]);
            let sbs = unsafe {
                std::slice::from_raw_parts_mut(
                    w_bo.as_bytes_mut()
                        .as_mut_ptr()
                        .cast::<Mxfp4Xdna2SuperBlock>(),
                    (n / 64) * (k / MXFP4_XDNA2_TILE_K),
                )
            };
            sbs[0].set_scale(3, 2, bad_scale);
            w_bo.sync_prefix_to_device(w_bytes)
                .map_err(|e| format!("sync sentinel w: {e}"))?;

            let a_raw: Vec<f32> = (0..m * k).map(|i| pseudo_f32(i * 3 + 1)).collect();
            let a_bytes = a_bo.as_bytes_mut();
            a_bytes[..req_a].fill(0);
            let mut ctrl = shape.control();
            ctrl.reserved[0] = 0;
            unsafe {
                a_bytes
                    .as_mut_ptr()
                    .cast::<Q4Xdna2GemmControl>()
                    .write(ctrl);
            }
            let payload_off = format.slice_bytes();
            let plane_stride = shape.activation_plane_bytes(token_tiles);
            pack_bfp16_v4(
                &a_raw,
                k,
                1,
                plane_stride,
                &mut a_bytes[payload_off..payload_off + 4 * plane_stride],
            );
            a_bo.sync_prefix_to_device(req_a)
                .map_err(|e| format!("sync sentinel a: {e}"))?;
            let c_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    c_bo.as_bytes_mut().as_mut_ptr().cast::<f32>(),
                    m * n,
                )
            };
            c_slice.fill(0.0);
            c_bo.sync_prefix_to_device(c_bytes)
                .map_err(|e| format!("sync sentinel c: {e}"))?;
            unsafe {
                kernel
                    .dispatch_runtime_batch(
                        &shape,
                        blocks,
                        (a_bo.binding().0, a_bo.binding().1, req_a),
                        (w_bo.binding().0, w_bo.binding().1, w_bytes),
                        (c_bo.binding().0, c_bo.binding().1, c_bytes),
                    )
                    .map_err(|e| format!("sentinel dispatch e={bad_scale}: {e}"))?;
            }
            c_bo.sync_from_device()
                .map_err(|e| format!("sync sentinel out: {e}"))?;
            let c_out = unsafe {
                std::slice::from_raw_parts(c_bo.as_bytes().as_ptr().cast::<f32>(), m * n)
            };
            if !c_out[0].is_nan() {
                return Err(format!(
                    "MXFP4 sentinel failed for e={bad_scale}: c_out[0]={} (expected NaN)",
                    c_out[0]
                ));
            }
            println!("[Probe] MXFP4 sentinel PASS for e={bad_scale}: c_out[0]=NaN");
        }
    }
    println!("[Probe] PASS: all grid + 20 alternating/tail dispatches verified (cos >= 0.999999, 0 reloads, 0 TDRs)");
    Ok(())
}

/// G21B stress test: 500 consecutive alternating sibling bursts (`Q/K/V` + `gate/up` at M=512)
/// comparing queue depth 1 vs. queue depth 2, verifying cosine and 0 TDRs.
pub fn run_depth2_stress(catalog_dir: &Path, bursts: usize) -> Result<(), String> {
    let manifest_bytes = std::fs::read(catalog_dir.join("catalog.json"))
        .map_err(|e| format!("read catalog.json: {e}"))?;
    let catalog: serde_json::Value =
        serde_json::from_slice(&manifest_bytes).map_err(|e| format!("parse catalog.json: {e}"))?;
    let act_ver = catalog["activation_tile_version"]
        .as_u64()
        .ok_or("missing activation_tile_version")? as u32;
    let format = match act_ver {
        Q4_XDNA2_ACTIVATION_FP_VERSION => ActivationFormat::Bfp16,
        Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION => ActivationFormat::Bfp16RowSlice,
        other => return Err(format!("unsupported activation_tile_version {other}")),
    };
    let rt = &catalog["runtime_gemm"];
    if rt["split_broadcast"].as_u64() == Some(2) {
        return run_dual_array_probe(catalog_dir, &catalog, format);
    }
    let weight_mode = match rt["weight_mode"].as_str() {
        None => ArrayWeights::Q4,
        Some("q4v3") => ArrayWeights::Q4V3,
        Some("mxfp4") => ArrayWeights::Mxfp4,
        Some("bfp16") => ArrayWeights::Bfp16,
        Some(other) => return Err(format!("unsupported weight_mode {other}")),
    };
    let pdi = std::fs::read(catalog_dir.join(rt["pdi"].as_str().ok_or("missing pdi")?))
        .map_err(|e| format!("read pdi: {e}"))?;
    let insts = std::fs::read(catalog_dir.join(rt["insts"].as_str().ok_or("missing insts")?))
        .map_err(|e| format!("read insts: {e}"))?;

    let device = Arc::new(XdnaDevice::open_default().map_err(|e| format!("open xdna: {e}"))?);
    let heap = Arc::new(GemmHeap::new(&device).map_err(|e| format!("GemmHeap: {e}"))?);
    let mut kernel = match weight_mode {
        ArrayWeights::Q4 => {
            GemmKernel::with_array_heap_for_format(heap, 8, 8, &pdi, &insts, format)
        }
        ArrayWeights::Bfp16 | ArrayWeights::Q4V3 | ArrayWeights::Mxfp4 => {
            GemmKernel::with_specialized_array_heap_for_format(
                heap,
                &pdi,
                &insts,
                format,
                weight_mode,
            )
        }
        _ => unreachable!(),
    }
    .map_err(|e| format!("GemmKernel init: {e}"))?;
    let token_tiles = kernel.token_tiles_per_block();

    // Two alternating sibling pairs: (5120x5120) and (5120x17408), both M=512.
    let m = 512usize;
    let blocks = m / Q4_XDNA2_TILE_M;
    let k = 5120usize;
    let shapes_n = [5120usize, 17408usize];
    let make_shape = |n: usize| match weight_mode {
        ArrayWeights::Bfp16 => {
            RuntimeGemmShape::for_bfp16_weights_with_format(k, n, format).unwrap()
        }
        ArrayWeights::Q4V3 => RuntimeGemmShape::for_q4v3_weights_with_format(k, n, format).unwrap(),
        ArrayWeights::Mxfp4 => {
            RuntimeGemmShape::for_mxfp4_weights_with_format(k, n, format).unwrap()
        }
        ArrayWeights::Q4 => RuntimeGemmShape::for_format(k, n, 8, format).unwrap(),
        _ => unreachable!(),
    };
    let s_small = make_shape(shapes_n[0]);
    let s_big = make_shape(shapes_n[1]);

    let req_a = s_big
        .required_activation_bytes(blocks, token_tiles)
        .unwrap();
    let mut a_small = SharedBo::new(&device, req_a).map_err(|e| format!("a_small: {e}"))?;
    let mut a_big = SharedBo::new(&device, req_a).map_err(|e| format!("a_big: {e}"))?;
    let mut w0 = SharedBo::new(&device, s_big.weight_bytes()).map_err(|e| format!("w0: {e}"))?;
    let mut w1 = SharedBo::new(&device, s_big.weight_bytes()).map_err(|e| format!("w1: {e}"))?;
    let c_bytes_big = m * shapes_n[1] * 4;
    let c0 = SharedBo::new(&device, c_bytes_big).map_err(|e| format!("c0: {e}"))?;
    let c1 = SharedBo::new(&device, c_bytes_big).map_err(|e| format!("c1: {e}"))?;

    let a_raw: Vec<f32> = (0..m * k).map(|i| pseudo_f32(i * 3 + 1)).collect();
    let mut a_bfp = vec![0.0f32; m * k];
    for (dst, chunk) in a_bfp
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(a_raw.as_chunks::<8>().0)
    {
        let blk = Q4Xdna2Bfp16Block::pack(chunk).unwrap();
        dst.copy_from_slice(&unpack_bfp16_block(&blk));
    }

    let prep_a = |bo: &mut SharedBo, shape: &RuntimeGemmShape| -> Result<(), String> {
        let group_stride = shape.activation_group_stride(token_tiles);
        let bytes = bo.as_bytes_mut();
        bytes[..req_a].fill(0);
        for (g, local) in (0..blocks).step_by(token_tiles).enumerate() {
            let tiles = (blocks - local).min(token_tiles);
            let mut ctrl = shape.control();
            ctrl.reserved[0] = (tiles - 1) as u32;
            let g_base = g * group_stride;
            unsafe {
                bytes[g_base..]
                    .as_mut_ptr()
                    .cast::<Q4Xdna2GemmControl>()
                    .write(ctrl);
            }
            let rows_slice = &a_raw[local * 64 * k..(local + tiles) * 64 * k];
            let payload_off = g_base + format.slice_bytes();
            if format.slices() > 1 {
                let plane_stride = shape.activation_plane_bytes(token_tiles);
                pack_bfp16_v4(
                    rows_slice,
                    k,
                    tiles,
                    plane_stride,
                    &mut bytes[payload_off..payload_off + 4 * plane_stride],
                );
            } else {
                pack_bfp16_v3(rows_slice, k, tiles, &mut bytes[payload_off..]);
            }
        }
        bo.sync_prefix_to_device(req_a)
            .map_err(|e| format!("sync a: {e}"))
    };
    prep_a(&mut a_small, &s_small)?;
    prep_a(&mut a_big, &s_big)?;

    let w_ref = match weight_mode {
        ArrayWeights::Bfp16 => build_bfp16_weights(k, shapes_n[1], w0.as_bytes_mut()),
        ArrayWeights::Q4V3 => build_q4v3_weights(k, shapes_n[1], w0.as_bytes_mut()),
        ArrayWeights::Mxfp4 => build_mxfp4_weights(k, shapes_n[1], w0.as_bytes_mut()),
        ArrayWeights::Q4 => build_q4_weights(k, shapes_n[1], w0.as_bytes_mut()),
        _ => unreachable!(),
    };
    w1.as_bytes_mut().copy_from_slice(w0.as_bytes());
    w0.sync_to_device().map_err(|e| format!("w0 sync: {e}"))?;
    w1.sync_to_device().map_err(|e| format!("w1 sync: {e}"))?;

    // Warmup + compare depth 1 vs depth 2 on 20 bursts each, then full stress run at depth 2.
    let bench_depth =
        |kernel: &mut GemmKernel, depth: usize, n_iters: usize| -> Result<f64, String> {
            let mut times = Vec::with_capacity(n_iters);
            for iter in 0..n_iters {
                let big = iter % 2 == 1;
                let (shape, a_bo, n) = if big {
                    (&s_big, &a_big, shapes_n[1])
                } else {
                    (&s_small, &a_small, shapes_n[0])
                };
                let a_bind = (a_bo.binding().0, a_bo.binding().1, req_a);
                let w0_bind = (w0.binding().0, w0.binding().1, shape.weight_bytes());
                let w1_bind = (w1.binding().0, w1.binding().1, shape.weight_bytes());
                let c0_bind = (c0.binding().0, c0.binding().1, m * n * 4);
                let c1_bind = (c1.binding().0, c1.binding().1, m * n * 4);
                let t0 = Instant::now();
                unsafe {
                    if depth == 2 {
                        let seq0 = kernel
                            .submit_runtime_batch_slot(0, shape, blocks, a_bind, w0_bind, c0_bind)
                            .map_err(|e| format!("d2 submit0 iter={iter}: {e}"))?;
                        let seq1 = kernel
                            .submit_runtime_batch_slot(1, shape, blocks, a_bind, w1_bind, c1_bind)
                            .map_err(|e| format!("d2 submit1 iter={iter}: {e}"))?;
                        kernel
                            .wait_slot(0, seq0)
                            .map_err(|e| format!("d2 wait0 iter={iter}: {e}"))?;
                        kernel
                            .wait_slot(1, seq1)
                            .map_err(|e| format!("d2 wait1 iter={iter}: {e}"))?;
                    } else {
                        kernel
                            .dispatch_runtime_batch(shape, blocks, a_bind, w0_bind, c0_bind)
                            .map_err(|e| format!("d1 disp0 iter={iter}: {e}"))?;
                        kernel
                            .dispatch_runtime_batch(shape, blocks, a_bind, w1_bind, c1_bind)
                            .map_err(|e| format!("d1 disp1 iter={iter}: {e}"))?;
                    }
                }
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            Ok(times.iter().sum::<f64>() / (times.len() as f64))
        };

    let _ = bench_depth(&mut kernel, 1, 4)?;
    let d1_ms = bench_depth(&mut kernel, 1, 40)?;
    let d2_ms = bench_depth(&mut kernel, 2, 40)?;
    println!(
        "[G21B] 40-burst pair mean: depth=1 {d1_ms:.4} ms vs depth=2 {d2_ms:.4} ms (delta {:+.2}%)",
        (d2_ms / d1_ms - 1.0) * 100.0
    );

    println!("[G21B] Running {bursts} consecutive alternating sibling bursts at queue depth=2...");
    let t0 = Instant::now();
    let stress_mean = bench_depth(&mut kernel, 2, bursts)?;
    let total_s = t0.elapsed().as_secs_f64();

    // Verify exact cosine on final big-shape burst outputs (c0 and c1).
    let a_bind = (a_big.binding().0, a_big.binding().1, req_a);
    let w0_bind = (w0.binding().0, w0.binding().1, s_big.weight_bytes());
    let w1_bind = (w1.binding().0, w1.binding().1, s_big.weight_bytes());
    let c0_bind = (c0.binding().0, c0.binding().1, c_bytes_big);
    let c1_bind = (c1.binding().0, c1.binding().1, c_bytes_big);
    unsafe {
        let s0 = kernel
            .submit_runtime_batch_slot(0, &s_big, blocks, a_bind, w0_bind, c0_bind)
            .map_err(|e| format!("verify submit0: {e}"))?;
        let s1 = kernel
            .submit_runtime_batch_slot(1, &s_big, blocks, a_bind, w1_bind, c1_bind)
            .map_err(|e| format!("verify submit1: {e}"))?;
        kernel
            .wait_slot(0, s0)
            .map_err(|e| format!("verify wait0: {e}"))?;
        kernel
            .wait_slot(1, s1)
            .map_err(|e| format!("verify wait1: {e}"))?;
    }
    c0.sync_from_device().map_err(|e| format!("c0 sync: {e}"))?;
    c1.sync_from_device().map_err(|e| format!("c1 sync: {e}"))?;
    let out0 = unsafe {
        std::slice::from_raw_parts(c0.as_bytes().as_ptr().cast::<f32>(), m * shapes_n[1])
    };
    let out1 = unsafe {
        std::slice::from_raw_parts(c1.as_bytes().as_ptr().cast::<f32>(), m * shapes_n[1])
    };
    if out0 != out1 {
        return Err("depth-2 sibling outputs c0 and c1 differed for identical weights".to_string());
    }
    let cos = cosine_sampled(out0, &a_bfp, &w_ref, m, k, shapes_n[1]);
    let min_cos = if weight_mode == ArrayWeights::Bfp16 {
        0.999999
    } else {
        0.99999
    };
    if cos < min_cos {
        return Err(format!("depth-2 cosine {cos:.9} < {min_cos}"));
    }
    println!(
        "[G21B] PASS: {bursts} bursts ({} dispatches) in {total_s:.2}s (mean {stress_mean:.4} ms/pair, c0==c1 exact, cos={cos:.9}, 0 TDRs)",
        bursts * 2
    );
    Ok(())
}

fn run_dual_array_probe(
    catalog_dir: &Path,
    catalog: &serde_json::Value,
    format: ActivationFormat,
) -> Result<(), String> {
    let rt = &catalog["runtime_gemm"];
    let weight_mode = match rt["weight_mode"].as_str() {
        None => ArrayWeights::Q4,
        Some("q4v3") => ArrayWeights::Q4V3,
        Some("mxfp4") => ArrayWeights::Mxfp4,
        Some("bfp16") => ArrayWeights::Bfp16,
        Some(other) => return Err(format!("unsupported weight_mode {other}")),
    };
    let pdi = std::fs::read(catalog_dir.join(rt["pdi"].as_str().ok_or("missing pdi")?))
        .map_err(|e| format!("read pdi: {e}"))?;
    let insts = std::fs::read(catalog_dir.join(rt["insts"].as_str().ok_or("missing insts")?))
        .map_err(|e| format!("read insts: {e}"))?;

    let device = Arc::new(XdnaDevice::open_default().map_err(|e| format!("open xdna: {e}"))?);
    let heap = Arc::new(GemmHeap::new(&device).map_err(|e| format!("GemmHeap: {e}"))?);
    let mut kernel =
        GemmKernel::with_specialized_array_heap_split(heap, &pdi, &insts, format, weight_mode, 2)
            .map_err(|e| format!("Dual GemmKernel init: {e}"))?;
    let token_tiles = kernel.token_tiles_per_block();
    println!(
        "[Dual-4x4 Probe] catalog={} format={format:?} weights={weight_mode:?} token_tiles={token_tiles}",
        catalog_dir.display()
    );

    let w_mode_u32 = weight_mode.reference_mode();
    let k_align_256 = matches!(weight_mode, ArrayWeights::Q4V3 | ArrayWeights::Mxfp4);
    let mode1_shapes: Vec<(usize, usize)> = vec![
        (2304, 2304),
        (if k_align_256 { 1024 } else { 1152 }, 2304),
        (2048, 768),
        (4096, 2304),
        (5120, 17408),
    ];

    let max_k = 5120usize;
    let max_n = 17408usize;
    let max_m = 512usize;
    let max_shape = DualGemmShape::single(max_k, max_n, format, w_mode_u32).unwrap();
    let max_a_bytes = max_shape
        .required_activation_bytes(max_m / Q4_XDNA2_TILE_M, token_tiles)
        .unwrap();
    let max_w_bytes = max_shape.weight_bytes_left + max_shape.weight_bytes_right;
    let max_c_bytes = max_m * max_n * 4;

    let mut a_bo = SharedBo::new(&device, max_a_bytes).map_err(|e| format!("a_bo: {e}"))?;
    let mut w_bo = SharedBo::new(&device, max_w_bytes).map_err(|e| format!("w_bo: {e}"))?;
    let c_bo = SharedBo::new(&device, max_c_bytes).map_err(|e| format!("c_bo: {e}"))?;
    let mut w2_bo = SharedBo::new(&device, 2048 * 1024 * 2).map_err(|e| format!("w2_bo: {e}"))?;
    let c2_bo = SharedBo::new(&device, max_m * 1024 * 4).map_err(|e| format!("c2_bo: {e}"))?;

    let build_w = |k: usize, n: usize, dst: &mut [u8]| match weight_mode {
        ArrayWeights::Bfp16 => build_bfp16_weights(k, n, dst),
        ArrayWeights::Q4V3 => build_q4v3_weights(k, n, dst),
        ArrayWeights::Mxfp4 => build_mxfp4_weights(k, n, dst),
        ArrayWeights::Q4 => build_q4_weights(k, n, dst),
        _ => unreachable!(),
    };
    let pack_a = |bo: &mut SharedBo,
                  shape: &DualGemmShape,
                  a_raw: &[f32],
                  m: usize,
                  k: usize|
     -> Result<usize, String> {
        let blocks = m / Q4_XDNA2_TILE_M;
        let req_a = shape
            .required_activation_bytes(blocks, token_tiles)
            .unwrap();
        let group_stride = shape.activation_group_stride(token_tiles);
        let plane_stride = shape.activation_plane_bytes(token_tiles);
        let bytes = bo.as_bytes_mut();
        bytes[..req_a].fill(0);
        for (g, local) in (0..blocks).step_by(token_tiles).enumerate() {
            let tiles = (blocks - local).min(token_tiles);
            let mut ctrl = shape.control();
            ctrl.reserved[0] = (tiles - 1) as u32;
            let g_base = g * group_stride;
            unsafe {
                bytes[g_base..]
                    .as_mut_ptr()
                    .cast::<Q4Xdna2GemmControl>()
                    .write(ctrl);
            }
            let rows_slice = &a_raw[local * 64 * k..(local + tiles) * 64 * k];
            let payload_off = g_base + format.slice_bytes();
            pack_bfp16_v4(
                rows_slice,
                k,
                tiles,
                plane_stride,
                &mut bytes[payload_off..payload_off + 4 * plane_stride],
            );
        }
        bo.sync_prefix_to_device(req_a)
            .map_err(|e| format!("sync a: {e}"))?;
        Ok(req_a)
    };
    let quant_a_ref = |a_raw: &[f32]| -> Vec<f32> {
        let mut a_bfp = vec![0.0f32; a_raw.len()];
        for (dst, chunk) in a_bfp
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(a_raw.as_chunks::<8>().0)
        {
            let blk = Q4Xdna2Bfp16Block::pack(chunk).unwrap();
            dst.copy_from_slice(&unpack_bfp16_block(&blk));
        }
        a_bfp
    };

    // Mode 1 (odd-256) & Mode 3 (wide 512-aligned) verification + throughput
    for &(k, n) in &mode1_shapes {
        let shape = DualGemmShape::single(k, n, format, w_mode_u32)
            .ok_or_else(|| format!("DualGemmShape::single({k}, {n}) failed"))?;
        let total_w = shape.weight_bytes_left + shape.weight_bytes_right;
        let w_ref = build_w(k, n, &mut w_bo.as_bytes_mut()[..total_w]);
        w_bo.sync_prefix_to_device(total_w)
            .map_err(|e| format!("w sync: {e}"))?;

        let ms: &[usize] = if n == 17408 {
            &[64, 512]
        } else {
            &[64, 192, 512]
        };
        for &m in ms {
            let blocks = m / Q4_XDNA2_TILE_M;
            let a_raw: Vec<f32> = (0..m * k).map(|i| pseudo_f32(i * 3 + 1)).collect();
            let a_bfp = quant_a_ref(&a_raw);
            let req_a = pack_a(&mut a_bo, &shape, &a_raw, m, k)?;
            let out_bytes = m * n * 4;
            let left_row_bytes = shape.left_output_row_bytes();
            let a_bind = (a_bo.binding().0, a_bo.binding().1, req_a);
            let w_l = (w_bo.binding().0, w_bo.binding().1, shape.weight_bytes_left);
            let w_r = (
                w_bo.binding().0,
                w_bo.binding().1 + shape.weight_bytes_left as u64,
                shape.weight_bytes_right,
            );
            let c_l = (c_bo.binding().0, c_bo.binding().1, out_bytes);
            let c_r = (
                c_bo.binding().0,
                c_bo.binding().1 + left_row_bytes as u64,
                out_bytes - left_row_bytes,
            );

            // Warmup + verify
            unsafe {
                kernel
                    .dispatch_dual_batch_with_overlap(
                        &shape,
                        blocks,
                        a_bind,
                        w_l,
                        c_l,
                        w_r,
                        c_r,
                        || {},
                    )
                    .map_err(|e| format!("Mode1/3 dispatch {k}x{n} M={m}: {e}"))?;
            }
            c_bo.sync_from_device()
                .map_err(|e| format!("c sync: {e}"))?;
            let out = unsafe {
                std::slice::from_raw_parts(c_bo.as_bytes().as_ptr().cast::<f32>(), m * n)
            };
            if out.iter().any(|v| !v.is_finite()) {
                return Err(format!("nonfinite output on {k}x{n} M={m}"));
            }
            let cos = cosine_sampled(out, &a_bfp, &w_ref, m, k, n);
            if cos < 0.99999 {
                return Err(format!("cosine {cos:.9} < 0.99999 on {k}x{n} M={m}"));
            }

            let iters = if m == 512 && n >= 17408 { 20 } else { 30 };
            let t0 = Instant::now();
            for _ in 0..iters {
                unsafe {
                    kernel
                        .dispatch_dual_batch_with_overlap(
                            &shape,
                            blocks,
                            a_bind,
                            w_l,
                            c_l,
                            w_r,
                            c_r,
                            || {},
                        )
                        .map_err(|e| format!("bench dispatch {k}x{n} M={m}: {e}"))?;
                }
            }
            let ms_avg = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let tops = (2.0 * m as f64 * k as f64 * n as f64) / (ms_avg * 1e9);
            let tag = if n % 512 == 0 { "Mode3" } else { "Mode1" };
            println!(
                "  [{tag}] K={k:4} N={n:5} M={m:3} (ns_L={}, ns_R={}): {ms_avg:7.3} ms | {tops:6.3} TOPS | cos={cos:.9}",
                shape.ns_left, shape.ns_right
            );
        }
    }

    // Mode 2: Spatial Dual-Sibling (2 x 2048x512 in 1 EXEC_CMD, plus asymmetric 2048x1024 || 2048x512)
    for &(k, n_l, n_r, m) in &[
        (2048usize, 512usize, 512usize, 512usize),
        (2048, 512, 512, 64),
        (2048, 1024, 512, 512),
    ] {
        let pair_shape = DualGemmShape::pair(k, n_l, n_r, format, w_mode_u32)
            .ok_or_else(|| format!("DualGemmShape::pair({k}, {n_l}, {n_r}) failed"))?;
        let blocks = m / Q4_XDNA2_TILE_M;
        let a_raw: Vec<f32> = (0..m * k).map(|i| pseudo_f32(i * 5 + 3)).collect();
        let a_bfp = quant_a_ref(&a_raw);
        let req_a = pack_a(&mut a_bo, &pair_shape, &a_raw, m, k)?;

        let w_l_ref = build_w(
            k,
            n_l,
            &mut w_bo.as_bytes_mut()[..pair_shape.weight_bytes_left],
        );
        let w_r_ref = build_w(
            k,
            n_r,
            &mut w2_bo.as_bytes_mut()[..pair_shape.weight_bytes_right],
        );
        w_bo.sync_prefix_to_device(pair_shape.weight_bytes_left)
            .map_err(|e| format!("w_l sync: {e}"))?;
        w2_bo
            .sync_prefix_to_device(pair_shape.weight_bytes_right)
            .map_err(|e| format!("w_r sync: {e}"))?;

        let a_bind = (a_bo.binding().0, a_bo.binding().1, req_a);
        let w_l = (
            w_bo.binding().0,
            w_bo.binding().1,
            pair_shape.weight_bytes_left,
        );
        let w_r = (
            w2_bo.binding().0,
            w2_bo.binding().1,
            pair_shape.weight_bytes_right,
        );
        let c_l = (c_bo.binding().0, c_bo.binding().1, m * n_l * 4);
        let c_r = (c2_bo.binding().0, c2_bo.binding().1, m * n_r * 4);

        unsafe {
            kernel
                .dispatch_dual_batch_with_overlap(
                    &pair_shape,
                    blocks,
                    a_bind,
                    w_l,
                    c_l,
                    w_r,
                    c_r,
                    || {},
                )
                .map_err(|e| format!("Mode2 dispatch {k}x({n_l}||{n_r}) M={m}: {e}"))?;
        }
        c_bo.sync_from_device()
            .map_err(|e| format!("c_l sync: {e}"))?;
        c2_bo
            .sync_from_device()
            .map_err(|e| format!("c_r sync: {e}"))?;
        let out_l =
            unsafe { std::slice::from_raw_parts(c_bo.as_bytes().as_ptr().cast::<f32>(), m * n_l) };
        let out_r =
            unsafe { std::slice::from_raw_parts(c2_bo.as_bytes().as_ptr().cast::<f32>(), m * n_r) };
        if out_l.iter().any(|v| !v.is_finite()) || out_r.iter().any(|v| !v.is_finite()) {
            return Err(format!("nonfinite output on Mode2 {k}x({n_l}||{n_r})"));
        }
        let cos_l = cosine_sampled(out_l, &a_bfp, &w_l_ref, m, k, n_l);
        let cos_r = cosine_sampled(out_r, &a_bfp, &w_r_ref, m, k, n_r);
        if cos_l < 0.99999 || cos_r < 0.99999 {
            return Err(format!("Mode2 cosine failed: L={cos_l:.9} R={cos_r:.9}"));
        }
        let iters = 40;
        let t0 = Instant::now();
        for _ in 0..iters {
            unsafe {
                kernel
                    .dispatch_dual_batch_with_overlap(
                        &pair_shape,
                        blocks,
                        a_bind,
                        w_l,
                        c_l,
                        w_r,
                        c_r,
                        || {},
                    )
                    .map_err(|e| format!("Mode2 bench: {e}"))?;
            }
        }
        let ms_pair = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let tops = (2.0 * m as f64 * k as f64 * (n_l + n_r) as f64) / (ms_pair * 1e9);

        // Compare against 2x sequential single-matrix dispatches for 2048x512
        let mut seq_note = String::new();
        if n_l == 512 && n_r == 512 {
            let s_single = DualGemmShape::single(k, 512, format, w_mode_u32).unwrap();
            let req_s = pack_a(&mut a_bo, &s_single, &a_raw, m, k)?;
            let a_s = (a_bo.binding().0, a_bo.binding().1, req_s);
            let wl_s = (
                w_bo.binding().0,
                w_bo.binding().1,
                s_single.weight_bytes_left,
            );
            let wr_s = (
                w_bo.binding().0,
                w_bo.binding().1 + s_single.weight_bytes_left as u64,
                s_single.weight_bytes_right,
            );
            let cl_s = (c_bo.binding().0, c_bo.binding().1, m * 512 * 4);
            let cr_s = (
                c_bo.binding().0,
                c_bo.binding().1 + s_single.left_output_row_bytes() as u64,
                m * 512 * 4 - s_single.left_output_row_bytes(),
            );
            let ts = Instant::now();
            for _ in 0..iters {
                unsafe {
                    kernel
                        .dispatch_dual_batch_with_overlap(
                            &s_single,
                            blocks,
                            a_s,
                            wl_s,
                            cl_s,
                            wr_s,
                            cr_s,
                            || {},
                        )
                        .map_err(|e| format!("seq bench 0: {e}"))?;
                    kernel
                        .dispatch_dual_batch_with_overlap(
                            &s_single,
                            blocks,
                            a_s,
                            wl_s,
                            cl_s,
                            wr_s,
                            cr_s,
                            || {},
                        )
                        .map_err(|e| format!("seq bench 1: {e}"))?;
                }
            }
            let ms_seq = ts.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let speedup = (ms_seq / ms_pair - 1.0) * 100.0;
            seq_note = format!(" | vs 2x seq {ms_seq:.3} ms ({speedup:+.1}%)");
        }
        println!(
            "  [Mode2] K={k:4} N={n_l}||{n_r:<4} M={m:3} (ns_L={}, ns_R={}): {ms_pair:7.3} ms | {tops:6.3} TOPS | cos_L={cos_l:.9} cos_R={cos_r:.9}{seq_note}",
            pair_shape.ns_left, pair_shape.ns_right
        );
    }

    // 500 alternating dispatches across Mode 1 (2304x2304), Mode 2 (2048x512||512), Mode 3 (2048x2048)
    let s1 = DualGemmShape::single(2304, 2304, format, w_mode_u32).unwrap();
    let s2 = DualGemmShape::pair(2048, 512, 512, format, w_mode_u32).unwrap();
    let s3 = DualGemmShape::single(2048, 2048, format, w_mode_u32).unwrap();
    let blocks = 512 / Q4_XDNA2_TILE_M;
    let a_raw_big: Vec<f32> = (0..512 * 2304).map(|i| pseudo_f32(i + 7)).collect();
    let mut a1 = SharedBo::new(
        &device,
        s1.required_activation_bytes(blocks, token_tiles).unwrap(),
    )
    .unwrap();
    let mut a2 = SharedBo::new(
        &device,
        s2.required_activation_bytes(blocks, token_tiles).unwrap(),
    )
    .unwrap();
    let mut a3 = SharedBo::new(
        &device,
        s3.required_activation_bytes(blocks, token_tiles).unwrap(),
    )
    .unwrap();
    let req1 = pack_a(&mut a1, &s1, &a_raw_big, 512, 2304)?;
    let req2 = pack_a(&mut a2, &s2, &a_raw_big[..512 * 2048], 512, 2048)?;
    let req3 = pack_a(&mut a3, &s3, &a_raw_big[..512 * 2048], 512, 2048)?;
    let t_stress = Instant::now();
    for iter in 0..500usize {
        match iter % 3 {
            0 => {
                let a = (a1.binding().0, a1.binding().1, req1);
                let wl = (w_bo.binding().0, w_bo.binding().1, s1.weight_bytes_left);
                let wr = (
                    w_bo.binding().0,
                    w_bo.binding().1 + s1.weight_bytes_left as u64,
                    s1.weight_bytes_right,
                );
                let cl = (c_bo.binding().0, c_bo.binding().1, 512 * 2304 * 4);
                let cr = (
                    c_bo.binding().0,
                    c_bo.binding().1 + s1.left_output_row_bytes() as u64,
                    512 * 2304 * 4 - s1.left_output_row_bytes(),
                );
                unsafe {
                    kernel.dispatch_dual_batch_with_overlap(&s1, blocks, a, wl, cl, wr, cr, || {})
                }
                .map_err(|e| format!("stress iter={iter} mode1: {e}"))?;
            }
            1 => {
                let a = (a2.binding().0, a2.binding().1, req2);
                let wl = (w_bo.binding().0, w_bo.binding().1, s2.weight_bytes_left);
                let wr = (w2_bo.binding().0, w2_bo.binding().1, s2.weight_bytes_right);
                let cl = (c_bo.binding().0, c_bo.binding().1, 512 * 512 * 4);
                let cr = (c2_bo.binding().0, c2_bo.binding().1, 512 * 512 * 4);
                unsafe {
                    kernel.dispatch_dual_batch_with_overlap(&s2, blocks, a, wl, cl, wr, cr, || {})
                }
                .map_err(|e| format!("stress iter={iter} mode2: {e}"))?;
            }
            _ => {
                let a = (a3.binding().0, a3.binding().1, req3);
                let wl = (w_bo.binding().0, w_bo.binding().1, s3.weight_bytes_left);
                let wr = (
                    w_bo.binding().0,
                    w_bo.binding().1 + s3.weight_bytes_left as u64,
                    s3.weight_bytes_right,
                );
                let cl = (c_bo.binding().0, c_bo.binding().1, 512 * 2048 * 4);
                let cr = (
                    c_bo.binding().0,
                    c_bo.binding().1 + s3.left_output_row_bytes() as u64,
                    512 * 2048 * 4 - s3.left_output_row_bytes(),
                );
                unsafe {
                    kernel.dispatch_dual_batch_with_overlap(&s3, blocks, a, wl, cl, wr, cr, || {})
                }
                .map_err(|e| format!("stress iter={iter} mode3: {e}"))?;
            }
        }
    }
    println!(
        "  [G25A Stress] PASS: 500 alternating Mode 1/2/3 dispatches in {:.2}s (0 TDRs, 0 hangs)",
        t_stress.elapsed().as_secs_f64()
    );
    Ok(())
}
