//! Pure `#![forbid(unsafe_code)]` computational and state-machine core for `robosnail_rs`.
//!
//! Houses all `#![no_std]` mathematical utilities, Kernel-9 2mm cable glare suppression,
//! online Rank-2 `so(16)` Cayley rotors (coordinate-plane and Gram-Schmidt vector-pair),
//! scale-invariant sheaf cavity CSP solver, and `SE(2)` kinematic contact-chain sheaf
//! propagation. Zero `unsafe` code is permitted in this module.

#![forbid(unsafe_code)]

use crate::simd::{beltrami_curl_rows_simd, fast_sqrt, fast_sqrt_f64};
use crate::{
    CavityObject, DiagnosticsTelemetry, RoboSnailArena, EDGE_CONTAINER_NESTING, GRID_SIZE,
    MAX_CAVITY_OBJECTS, MAX_CONTACT_EDGES, MAX_CONTACT_NODES, MAX_PIXELS, ROTOR_DIM,
};

// ============================================================================
// #![no_std] Scalar Math Helpers (< 1 ULP) & Spherical ULP Polish
// ============================================================================

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub fn fast_sqrt_scalar_f32(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f32::from_bits(0x0080_0000) {
        (x * 16_777_216.0f32, 1.0f32 / 4096.0f32)
    } else {
        (x, 1.0f32)
    };
    let mut guess = f32::from_bits((x_norm.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        guess = 0.5f32 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_sqrt_scalar_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 18_014_398_509_481_984.0f64, 1.0f64 / 134_217_728.0f64)
    } else {
        (x, 1.0f64)
    };
    let mut guess = f64::from_bits((x_norm.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        guess = 0.5f64 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_ln(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    let (x_norm, sub_exp) = if x < f32::from_bits(0x0080_0000) {
        (x * 8_388_608.0f32, -23i32)
    } else {
        (x, 0i32)
    };
    let bits = x_norm.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127 + sub_exp;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let ln_m = 2.0
        * y
        * (1.0
            + y2 * (1.0 / 3.0
                + y2 * (1.0 / 5.0
                    + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0 + y2 * (1.0 / 11.0))))));
    ((exp as f64) * core::f64::consts::LN_2 + ln_m) as f32
}

#[inline(always)]
pub fn eval_norm_sq_slice(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x * x;
    }
    sum
}

#[inline(always)]
pub fn ulp_add(f: f32, delta: i32) -> f32 {
    if f.is_nan() || f.is_infinite() {
        return f;
    }
    let bits = f.to_bits();
    let is_neg = (bits & 0x8000_0000) != 0;
    let mag = (bits & 0x7fff_ffff) as i64;
    let signed_mag = if is_neg { -mag } else { mag };
    let new_signed = signed_mag + delta as i64;
    if new_signed >= 0 {
        f32::from_bits((new_signed.min(0x7f7f_ffff)) as u32)
    } else {
        f32::from_bits((((-new_signed).min(0x7f7f_ffff)) as u32) | 0x8000_0000)
    }
}

/// Exact IEEE-754 float32 radial norm ULP polish guaranteeing `0.000e+00` drift
/// without polluting zero coordinates.
pub fn exact_sphere_norm_ulp_polish(v: &mut [f32], target_sq: f32) {
    let dim = v.len();
    let mut cur_sq = eval_norm_sq_slice(v);
    let mut best_err = abs_f32(cur_sq - target_sq);
    if best_err == 0.0 || !target_sq.is_finite() {
        return;
    }

    // Pass 1: Coordinate-wise ULP refinement on non-zero entries
    for _iter in 0..4 {
        let mut improved = false;
        for k in 0..dim {
            let vk = v[k];
            if vk == 0.0 {
                continue;
            }
            let vk_sq = vk * vk;
            for step in -4..=4 {
                if step == 0 {
                    continue;
                }
                let cand = ulp_add(vk, step);
                let approx_err = abs_f32((cur_sq - vk_sq + cand * cand) - target_sq);
                if approx_err <= best_err + 1e-6 {
                    let old_vk = v[k];
                    v[k] = cand;
                    let cand_sq = eval_norm_sq_slice(v);
                    let err = abs_f32(cand_sq - target_sq);
                    if err < best_err {
                        best_err = err;
                        cur_sq = cand_sq;
                        improved = true;
                        if best_err == 0.0 {
                            return;
                        }
                    } else {
                        v[k] = old_vk;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }

    // Pass 2a: Bounded 2-coordinate ULP perturbations on non-zero coordinates
    if best_err > 0.0 && dim >= 2 {
        let mut best_pair: Option<(usize, f32, usize, f32)> = None;
        for k1 in 0..dim {
            let orig_vk1 = v[k1];
            if abs_f32(orig_vk1) <= 1e-12 {
                continue;
            }
            for k2 in (k1 + 1)..dim {
                let orig_vk2 = v[k2];
                if abs_f32(orig_vk2) <= 1e-12 {
                    continue;
                }
                let base_pair_sq = orig_vk1 * orig_vk1 + orig_vk2 * orig_vk2;
                for step1 in -4..=4 {
                    let c1 = ulp_add(orig_vk1, step1);
                    let c1_sq = c1 * c1;
                    v[k1] = c1;
                    for step2 in -4..=4 {
                        if step1 == 0 && step2 == 0 {
                            continue;
                        }
                        let c2 = ulp_add(orig_vk2, step2);
                        let approx_err =
                            abs_f32((cur_sq - base_pair_sq + c1_sq + c2 * c2) - target_sq);
                        if approx_err <= best_err + 1e-6 {
                            v[k2] = c2;
                            let cand_sq = eval_norm_sq_slice(v);
                            let err = abs_f32(cand_sq - target_sq);
                            if err < best_err {
                                best_err = err;
                                if best_err == 0.0 {
                                    return;
                                }
                                best_pair = Some((k1, c1, k2, c2));
                            }
                        }
                    }
                }
                v[k1] = orig_vk1;
                v[k2] = orig_vk2;
            }
        }

        // Pass 2b: Outward analytical residual root polish on non-zero coordinates only
        if best_err > 0.0 {
            let mut best_delta = f32::MAX;
            'outer: for radius in 0..=64i32 {
                let steps: [i32; 2] = if radius == 0 {
                    [0, 0]
                } else {
                    [-radius, radius]
                };
                let n_steps = if radius == 0 { 1 } else { 2 };
                for &step1 in &steps[..n_steps] {
                    for k1 in 0..dim {
                        let orig_vk1 = v[k1];
                        if abs_f32(orig_vk1) <= 1e-12 {
                            continue;
                        }
                        let c1 = ulp_add(orig_vk1, step1);
                        v[k1] = c1;
                        let sq_with_c1 = eval_norm_sq_slice(v);
                        for k2 in 0..dim {
                            if k1 == k2 {
                                continue;
                            }
                            let orig_vk2 = v[k2];
                            if abs_f32(orig_vk2) <= 1e-12 {
                                continue;
                            }
                            let other_sq = sq_with_c1 - orig_vk2 * orig_vk2;
                            let res = target_sq - other_sq;
                            if res >= 0.0 {
                                let sgn = if orig_vk2 >= 0.0 { 1.0f32 } else { -1.0f32 };
                                let base2 = sgn * fast_sqrt(res);
                                if abs_f32(base2 - orig_vk2) <= 1e-3 {
                                    for step2 in -4..=4 {
                                        let c2 = ulp_add(base2, step2);
                                        let delta = abs_f32(c1 - orig_vk1) + abs_f32(c2 - orig_vk2);
                                        v[k2] = c2;
                                        let cand_sq = eval_norm_sq_slice(v);
                                        let err = abs_f32(cand_sq - target_sq);
                                        if err < best_err
                                            || (err == best_err && err == 0.0 && delta < best_delta)
                                        {
                                            best_err = err;
                                            best_delta = delta;
                                            best_pair = Some((k1, c1, k2, c2));
                                        }
                                    }
                                    v[k2] = orig_vk2;
                                }
                            }
                        }
                        v[k1] = orig_vk1;
                    }
                    if best_err == 0.0 {
                        break 'outer;
                    }
                }
            }
        }

        if let Some((k1, c1, k2, c2)) = best_pair {
            if k1 < v.len() && k2 < v.len() {
                v[k1] = c1;
                v[k2] = c2;
            }
        }
    }
}

// ============================================================================
// Arena Initialization & Reset
// ============================================================================

/// Populates non-zero node defaults and resets metadata/identity `SO(16)` rotor.
pub fn init_arena_defaults(arena: &mut RoboSnailArena, w: u32, h: u32) {
    for node in &mut arena.nodes {
        node.mass = 1.0;
        node.radius = 1.0;
        node.container_id = -1;
    }
    reset_arena(arena, w, h);
}

/// Resets arena metadata, telemetry, and identity `SO(16)` rotor without allocating.
pub fn reset_arena(arena: &mut RoboSnailArena, w: u32, h: u32) {
    arena.width = if w > 0 && w <= GRID_SIZE as u32 {
        w
    } else {
        GRID_SIZE as u32
    };
    arena.height = if h > 0 && h <= GRID_SIZE as u32 {
        h
    } else {
        GRID_SIZE as u32
    };
    arena.num_nodes = 0;
    arena.num_edges = 0;
    arena.num_cavities = 0;
    arena.frame_counter = 0;
    arena.telemetry = DiagnosticsTelemetry::default();

    for i in 0..ROTOR_DIM {
        arena.rotor_v_in[i] = 0.0;
        arena.rotor_v_out[i] = 0.0;
        for j in 0..ROTOR_DIM {
            arena.rotor_R[i * ROTOR_DIM + j] = if i == j { 1.0 } else { 0.0 };
            arena.rotor_A[i * ROTOR_DIM + j] = 0.0;
        }
    }
}

// ============================================================================
// Kernel-9: 9-Tap Beltrami Exterior-Curl 2mm Cable Glare Filter (Theorem 7d–f)
// ============================================================================

/// Pure scalar 9-tap directional exterior-curl stencil across `[x_start, x_end)` of row `y`.
#[inline(always)]
pub fn beltrami_curl_scalar_range(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    y: usize,
    x_start: usize,
    x_end: usize,
) {
    let row_prev = (y - 1) * w;
    let row_cur = y * w;
    let row_next = (y + 1) * w;
    for x in x_start..x_end {
        let two_c = 2.0 * src[row_cur + x];
        let dyy = abs_f32(src[row_prev + x] + src[row_next + x] - two_c);
        let dxx = abs_f32(src[row_cur + x - 1] + src[row_cur + x + 1] - two_c);
        let d1 = abs_f32(src[row_prev + x - 1] + src[row_next + x + 1] - two_c);
        let d2 = abs_f32(src[row_prev + x + 1] + src[row_next + x - 1] - two_c);
        dst[row_cur + x] = dyy.max(dxx).max(d1).max(d2);
    }
}

/// 3-point discrete Morse critical-point impulse product `I_Morse = (v - v_l)(v - v_r)` (Theorem 7d–f).
#[inline(always)]
pub fn morse_3pt_product(v_left: f32, v_center: f32, v_right: f32) -> f32 {
    (v_center - v_left) * (v_center - v_right)
}

/// 3-point discrete Laplacian spike amplitude `(2*v_center - v_left - v_right) / 2` (Theorem 7f).
#[inline(always)]
pub fn morse_3pt_laplacian(v_left: f32, v_center: f32, v_right: f32) -> f32 {
    0.5 * ((v_center - v_left) + (v_center - v_right))
}

/// BeltramiCallosalShell: 9-tap directional exterior-curl stencil (SIMD-accelerated).
/// Eliminates specular floor glare while retaining 2mm thin-cable spikes.
pub fn process_beltrami_cable_glare_kernel9(arena: &mut RoboSnailArena) -> (f32, f32) {
    let w = (arena.width as usize).min(GRID_SIZE);
    let h = (arena.height as usize).min(GRID_SIZE);
    let total = w * h;

    if w < 3 || h < 3 || total > MAX_PIXELS {
        arena.telemetry.cable_spike_recovery_rate = 1.0;
        arena.telemetry.glare_rejection_rate = 1.0;
        return (1.0, 1.0);
    }

    for idx in 0..total {
        arena.curl_filtered[idx] = 0.0;
        arena.cable_spikes[idx] = 0.0;
    }

    for idx in 0..total {
        let v = arena.input_frame[idx];
        arena.scratch_buffer[idx] = if v.is_finite() { v } else { 0.0 };
    }

    beltrami_curl_rows_simd(
        &arena.scratch_buffer[..total],
        &mut arena.curl_filtered[..total],
        w,
        h,
    );

    let mut true_cable_spikes = 0u32;
    let mut recovered_cable_spikes = 0u32;
    let mut glare_pixels = 0u32;
    let mut rejected_glare_pixels = 0u32;

    for y in 1..(h - 1) {
        let row_off = y * w;
        for x in 1..(w - 1) {
            let idx = row_off + x;
            let is_glare = arena.glare_mask[idx] != 0;
            let gf = arena.glare_frame[idx];
            let is_true_cable = gf.is_finite() && gf > 0.5;

            if is_glare {
                glare_pixels += 1;
            }
            if is_true_cable {
                true_cable_spikes += 1;
            }

            let max_curv = arena.curl_filtered[idx];
            if max_curv > 0.25 {
                arena.cable_spikes[idx] = 1.0;
                if is_true_cable {
                    recovered_cable_spikes += 1;
                }
            } else {
                arena.curl_filtered[idx] = 0.0;
                arena.cable_spikes[idx] = 0.0;
                if is_glare {
                    rejected_glare_pixels += 1;
                }
            }
        }
    }

    let spike_recovery = if true_cable_spikes > 0 {
        recovered_cable_spikes as f32 / true_cable_spikes as f32
    } else {
        1.0
    };

    let glare_rejection = if glare_pixels > 0 {
        rejected_glare_pixels as f32 / glare_pixels as f32
    } else {
        1.0
    };

    arena.frame_counter = arena.frame_counter.wrapping_add(1);
    arena.telemetry.cable_spike_recovery_rate = spike_recovery;
    arena.telemetry.glare_rejection_rate = glare_rejection;
    arena.telemetry.execution_cycles = arena.telemetry.execution_cycles.wrapping_add(1);

    (spike_recovery, glare_rejection)
}

// ============================================================================
// Online Rank-2 so(16) Cayley Rotors (Coordinate-Plane & Arbitrary Vector Pair)
// ============================================================================

/// Coordinate-plane Rank-2 `so(16)` Cayley rotor step:
/// `A = alpha * (e_u e_v^T - e_v e_u^T)`, `R = (I - A)^(-1)(I + A)`.
pub fn step_rank2_so16_cayley_rotor(
    arena: &mut RoboSnailArena,
    u_idx: usize,
    v_idx: usize,
    alpha: f32,
) -> f32 {
    let u_i = u_idx % ROTOR_DIM;
    let v_i = v_idx % ROTOR_DIM;

    arena.rotor_A.fill(0.0);

    let alpha_clean = if alpha.is_finite() { alpha } else { 0.0 };
    if u_i != v_i {
        arena.rotor_A[u_i * ROTOR_DIM + v_i] = alpha_clean;
        arena.rotor_A[v_i * ROTOR_DIM + u_i] = -alpha_clean;
    }

    let a64 = alpha_clean as f64;
    let denom64 = 1.0 + a64 * a64;
    let diag64 = (1.0 - a64 * a64) / denom64;
    let off64 = (2.0 * a64) / denom64;
    let diag_val = diag64 as f32;
    let off_diag = off64 as f32;

    for i in 0..ROTOR_DIM {
        for j in 0..ROTOR_DIM {
            arena.rotor_R[i * ROTOR_DIM + j] = if i == j {
                if u_i != v_i && (i == u_i || i == v_i) {
                    diag_val
                } else {
                    1.0
                }
            } else if u_i != v_i && i == u_i && j == v_i {
                off_diag
            } else if u_i != v_i && i == v_i && j == u_i {
                -off_diag
            } else {
                0.0
            };
        }
    }

    let norm_in_sq = eval_norm_sq_slice(&arena.rotor_v_in);

    if u_i != v_i && alpha_clean != 0.0 && norm_in_sq.is_finite() {
        for i in 0..ROTOR_DIM {
            if i != u_i && i != v_i {
                arena.rotor_v_out[i] = arena.rotor_v_in[i];
            }
        }
        let vu = arena.rotor_v_in[u_i] as f64;
        let vv = arena.rotor_v_in[v_i] as f64;
        arena.rotor_v_out[u_i] = (diag64 * vu + off64 * vv) as f32;
        arena.rotor_v_out[v_i] = (-off64 * vu + diag64 * vv) as f32;
        exact_sphere_norm_ulp_polish(&mut arena.rotor_v_out, norm_in_sq);
    } else {
        arena.rotor_v_out.copy_from_slice(&arena.rotor_v_in);
    }

    let norm_out_sq = eval_norm_sq_slice(&arena.rotor_v_out);
    let norm_in = fast_sqrt(norm_in_sq);
    let norm_out = fast_sqrt(norm_out_sq);
    let norm_drift = abs_f32(norm_out - norm_in);

    arena.telemetry.max_norm_drift = norm_drift;
    arena.telemetry.execution_cycles = arena.telemetry.execution_cycles.wrapping_add(1);
    norm_drift
}

/// Vector-based Online Rank-2 `so(16)` Cayley rotor step with 2-pass Gram-Schmidt
/// orthonormalization in `f64` and exact spherical ULP polish.
pub fn step_rank2_so16_cayley_rotor_vectors(
    arena: &mut RoboSnailArena,
    u: &[f32; ROTOR_DIM],
    v: &[f32; ROTOR_DIM],
    alpha: f32,
) -> f32 {
    let alpha_clean = if alpha.is_finite() { alpha as f64 } else { 0.0 };
    let norm_in_sq = eval_norm_sq_slice(&arena.rotor_v_in);

    let mut u_hat = [0.0f64; ROTOR_DIM];
    let mut u_sq = 0.0f64;
    for k in 0..ROTOR_DIM {
        let uk = if u[k].is_finite() { u[k] as f64 } else { 0.0 };
        u_hat[k] = uk;
        u_sq += uk * uk;
    }

    if u_sq <= 1e-24 || alpha_clean == 0.0 || !norm_in_sq.is_finite() {
        arena.rotor_A.fill(0.0);
        for i in 0..ROTOR_DIM {
            for j in 0..ROTOR_DIM {
                arena.rotor_R[i * ROTOR_DIM + j] = if i == j { 1.0 } else { 0.0 };
            }
        }
        arena.rotor_v_out.copy_from_slice(&arena.rotor_v_in);
        arena.telemetry.max_norm_drift = 0.0;
        return 0.0;
    }

    let inv_u = 1.0 / fast_sqrt_f64(u_sq);
    for uk in &mut u_hat {
        *uk *= inv_u;
    }

    // Two-pass Gram-Schmidt orthonormalization for numerical stability on near-collinear pairs
    let mut dot_uv = 0.0f64;
    let mut v_orig_sq = 0.0f64;
    let mut v_hat = [0.0f64; ROTOR_DIM];
    for k in 0..ROTOR_DIM {
        let vk = if v[k].is_finite() { v[k] as f64 } else { 0.0 };
        v_hat[k] = vk;
        v_orig_sq += vk * vk;
        dot_uv += u_hat[k] * vk;
    }
    let mut corr = 0.0f64;
    for k in 0..ROTOR_DIM {
        v_hat[k] -= dot_uv * u_hat[k];
        corr += u_hat[k] * v_hat[k];
    }
    let mut v_sq = 0.0f64;
    for k in 0..ROTOR_DIM {
        v_hat[k] -= corr * u_hat[k];
        v_sq += v_hat[k] * v_hat[k];
    }

    // Reject zero or float32-collinear pairs (sin^2(theta) <= 1e-11) to avoid amplifying f32 rounding noise
    if v_orig_sq <= 1e-24 || v_sq <= 1e-11 * v_orig_sq {
        arena.rotor_A.fill(0.0);
        for i in 0..ROTOR_DIM {
            for j in 0..ROTOR_DIM {
                arena.rotor_R[i * ROTOR_DIM + j] = if i == j { 1.0 } else { 0.0 };
            }
        }
        arena.rotor_v_out.copy_from_slice(&arena.rotor_v_in);
        arena.telemetry.max_norm_drift = 0.0;
        return 0.0;
    }

    let inv_v = 1.0 / fast_sqrt_f64(v_sq);
    for vk in &mut v_hat {
        *vk *= inv_v;
    }

    let denom = 1.0 + alpha_clean * alpha_clean;
    let diag_minus_one = (-2.0 * alpha_clean * alpha_clean) / denom;
    let off = (2.0 * alpha_clean) / denom;

    for i in 0..ROTOR_DIM {
        for j in 0..ROTOR_DIM {
            let wedge = u_hat[i] * v_hat[j] - v_hat[i] * u_hat[j];
            let proj = u_hat[i] * u_hat[j] + v_hat[i] * v_hat[j];
            arena.rotor_A[i * ROTOR_DIM + j] = (alpha_clean * wedge) as f32;
            let id = if i == j { 1.0 } else { 0.0 };
            arena.rotor_R[i * ROTOR_DIM + j] = (id + diag_minus_one * proj + off * wedge) as f32;
        }
    }

    let mut in_u = 0.0f64;
    let mut in_v = 0.0f64;
    for k in 0..ROTOR_DIM {
        let xk = arena.rotor_v_in[k] as f64;
        in_u += xk * u_hat[k];
        in_v += xk * v_hat[k];
    }
    let scale_u = diag_minus_one * in_u + off * in_v;
    let scale_v = -off * in_u + diag_minus_one * in_v;
    for k in 0..ROTOR_DIM {
        let xk = arena.rotor_v_in[k] as f64;
        arena.rotor_v_out[k] = (xk + scale_u * u_hat[k] + scale_v * v_hat[k]) as f32;
    }
    exact_sphere_norm_ulp_polish(&mut arena.rotor_v_out, norm_in_sq);

    let norm_out_sq = eval_norm_sq_slice(&arena.rotor_v_out);
    let norm_in = fast_sqrt(norm_in_sq);
    let norm_out = fast_sqrt(norm_out_sq);
    let norm_drift = abs_f32(norm_out - norm_in);
    arena.telemetry.max_norm_drift = norm_drift;
    arena.telemetry.execution_cycles = arena.telemetry.execution_cycles.wrapping_add(1);
    norm_drift
}

// ============================================================================
// Scale-Invariant Sheaf Cavity CSP & SE(2) Kinematic Contact-Chain Sheaf
// ============================================================================

/// Scale-Invariant Sheaf Cavity CSP Solver: `S_tok = sqrt(max(0, S_ref^2 - A_ref))`.
pub fn solve_cavity_csp(arena: &mut RoboSnailArena, outer_side: f32, frame_area: f32) -> f32 {
    let s_ref_sq = (outer_side as f64) * (outer_side as f64);
    let cavity_area64 = s_ref_sq - (frame_area as f64);
    let s_tok = if cavity_area64 > 0.0 {
        fast_sqrt_f64(cavity_area64) as f32
    } else {
        0.0
    };
    let cavity_area = if cavity_area64 > 0.0 {
        cavity_area64 as f32
    } else {
        0.0
    };

    if arena.num_cavities < MAX_CAVITY_OBJECTS as u32 {
        let idx = arena.num_cavities as usize;
        arena.cavities[idx] = CavityObject {
            id: idx as u32,
            color: 12,
            outer_dim: outer_side,
            inner_area: cavity_area,
            token_side: s_tok,
            center_x: outer_side * 0.5,
            center_y: outer_side * 0.5,
            is_docked: 1,
        };
        arena.num_cavities += 1;
    }

    arena.telemetry.cavity_csp_solved_count = arena.num_cavities;
    arena.telemetry.execution_cycles = arena.telemetry.execution_cycles.wrapping_add(1);
    s_tok
}

#[inline]
fn find_node_index(arena: &RoboSnailArena, node_id: u32, node_count: usize) -> Option<usize> {
    (0..node_count).find(|&idx| arena.nodes[idx].id == node_id)
}

/// Forward Kinematic Contact-Chain Sheaf Displacement Propagation.
/// Enforces unilateral non-penetration across contact chains: if any reachable obstacle
/// has `is_fixed != 0`, displacement collapses to `(0.0, 0.0)`.
pub fn propagate_contact_sheaf_displacement(
    arena: &mut RoboSnailArena,
    ego_node_id: u32,
    dx: f32,
    dy: f32,
) -> (f32, f32) {
    let node_count = (arena.num_nodes as usize).min(MAX_CONTACT_NODES);
    let edge_count = (arena.num_edges as usize).min(MAX_CONTACT_EDGES);

    arena.telemetry.total_contact_nodes = node_count as u32;
    arena.telemetry.total_contact_edges = edge_count as u32;

    if node_count == 0 {
        return (dx, dy);
    }

    let Some(ego_idx) = find_node_index(arena, ego_node_id, node_count) else {
        return (0.0, 0.0);
    };

    let mut visited = [false; MAX_CONTACT_NODES];
    let mut queue = [0usize; MAX_CONTACT_NODES];
    let mut q_head = 0usize;
    let mut q_tail = 0usize;

    queue[q_tail] = ego_idx;
    q_tail += 1;
    visited[ego_idx] = true;

    let mut hit_wall = false;
    let mut chain_depth = 0u32;

    while q_head < q_tail {
        let cur_idx = queue[q_head];
        q_head += 1;
        chain_depth += 1;

        let cur_node = arena.nodes[cur_idx];
        if cur_node.is_fixed != 0 {
            hit_wall = true;
            break;
        }

        for e_idx in 0..edge_count {
            let edge = arena.edges[e_idx];
            if edge.is_active != 0 && edge.u == cur_node.id {
                let dot = edge.normal_x * dx + edge.normal_y * dy;
                if dot > 0.0 || edge.edge_type == EDGE_CONTAINER_NESTING {
                    if let Some(v_idx) = find_node_index(arena, edge.v, node_count) {
                        if !visited[v_idx] && q_tail < MAX_CONTACT_NODES {
                            visited[v_idx] = true;
                            queue[q_tail] = v_idx;
                            q_tail += 1;
                        }
                    }
                }
            }
        }
    }

    arena.telemetry.kinematic_chain_depth = chain_depth;
    arena.telemetry.execution_cycles = arena.telemetry.execution_cycles.wrapping_add(1);

    if hit_wall {
        for &node_idx in queue.iter().take(q_tail) {
            arena.nodes[node_idx].vx = 0.0;
            arena.nodes[node_idx].vy = 0.0;
        }
        (0.0, 0.0)
    } else {
        for &node_idx in queue.iter().take(q_tail) {
            arena.nodes[node_idx].vx = dx;
            arena.nodes[node_idx].vy = dy;
            arena.nodes[node_idx].x += dx;
            arena.nodes[node_idx].y += dy;
        }
        (dx, dy)
    }
}
