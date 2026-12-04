//! Property-Based Testing (PBT) suite encoding Lean 4 Theorems (`formalization/OcclusionTriad.lean`)
//! and embodied-robotics invariants directly against `robosnail_rs`.
//!
//! All tests use non-panicking `prop_assert!` / `prop_assert_eq!` and `failure_persistence: None`
//! so the suite runs cleanly in debug, `--release`, and `cargo +nightly miri test`.

use core::mem::{align_of, offset_of, size_of};
use proptest::prelude::*;
use robosnail_rs::{
    robosnail_arena_init, robosnail_arena_size_bytes, robosnail_cavity_csp_solve,
    robosnail_cayley_rotor_step, robosnail_cayley_rotor_step_vectors, robosnail_get_diagnostics,
    robosnail_load_glare_frame, robosnail_process_cable_glare, robosnail_set_contact_graph,
    robosnail_set_rotor_input, robosnail_solve_contact_sheaf, safe_core, simd, CavityObject,
    DiagnosticsTelemetry, RoboContactEdge, RoboContactNode, RoboSnailArena, ARENA_MAX_CEILING_BYTES,
    ARENA_SIZE_BYTES, EDGE_CONTAINER_NESTING, EDGE_UNILATERAL, GRID_SIZE, MAX_CAVITY_OBJECTS,
    MAX_CONTACT_EDGES, MAX_CONTACT_NODES, MAX_PIXELS, RING_BUFFER_SIZE, ROTOR_DIM,
};

// ============================================================================
// Configuration & Helpers
// ============================================================================

fn pbt_config(native_cases: u32, miri_cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases: if cfg!(miri) { miri_cases } else { native_cases },
        failure_persistence: None,
        max_shrink_iters: if cfg!(miri) { 16 } else { 512 },
        ..ProptestConfig::default()
    }
}

fn mod_f32(bound: f32) -> impl Strategy<Value = f32> {
    prop_oneof![
        10 => -bound..=bound,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(1.0e-4f32),
        1 => Just(-1.0e-4f32),
        1 => Just(1.0f32),
        1 => Just(-1.0f32),
    ]
}

fn non_finite_f32() -> impl Strategy<Value = f32> {
    prop_oneof![
        Just(f32::NAN),
        Just(f32::INFINITY),
        Just(f32::NEG_INFINITY),
    ]
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fill_vec_f32(seed: u64, scale: f32, len: usize) -> Vec<f32> {
    let mut st = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = splitmix64(&mut st);
        let unit = ((bits >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

fn norm_f64(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn make_node(id: u32, x: f32, y: f32, is_fixed: u32) -> RoboContactNode {
    RoboContactNode {
        id,
        color: id,
        x,
        y,
        theta: 0.0,
        vx: 0.0,
        vy: 0.0,
        omega: 0.0,
        mass: 1.0,
        radius: 1.0,
        is_fixed,
        container_id: -1,
    }
}

fn make_edge(u: u32, v: u32, nx: f32, ny: f32, edge_type: u32) -> RoboContactEdge {
    RoboContactEdge {
        u,
        v,
        normal_x: nx,
        normal_y: ny,
        contact_distance: 0.0,
        is_active: 1,
        edge_type,
        _pad: 0,
    }
}

/// Allocates and initializes a 64-byte aligned `RoboSnailArena` on the heap
/// without putting 731 KB on the stack (safe on Windows 1 MB thread stack & Miri).
fn alloc_arena_boxed(w: u32, h: u32) -> Box<RoboSnailArena> {
    let layout = std::alloc::Layout::new::<RoboSnailArena>();
    unsafe {
        let raw = std::alloc::alloc(layout) as *mut RoboSnailArena;
        assert!(!raw.is_null(), "arena heap allocation failed");
        robosnail_arena_init(raw, w, h);
        Box::from_raw(raw)
    }
}

// ============================================================================
// Theorem 2.10a: Online Rank-2 so(16) Cayley Rotor Orthogonality & Norm
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 2))]

    /// **Theorem 2.10a (`cayley_rank2_orthogonality`)**:
    /// Coordinate-plane Rank-2 `so(16)` Cayley rotor satisfies:
    /// - Skew-symmetric generator `A^T == -A`, `diag(A) == 0`
    /// - Exact orthogonality `R^T R == I_16` and `R R^T == I_16`
    /// - Matrix-vector agreement `v_out == R * v_in`
    /// - Norm preservation `||v_out|| == ||v_in||`
    /// - Exact identity on `u_idx == v_idx` or `alpha == 0.0`, and inverse under `-alpha`.
    #[test]
    fn thm_2_10a_cayley_so16_basis_plane_orthogonality_and_inverse(
        u_idx in 0usize..ROTOR_DIM,
        v_idx in 0usize..ROTOR_DIM,
        alpha in mod_f32(25.0),
        v_in_vec in prop::collection::vec(mod_f32(10.0), ROTOR_DIM),
    ) {
        let mut arena = alloc_arena_boxed(16, 16);
        let v_in: [f32; ROTOR_DIM] = v_in_vec.try_into().unwrap();
        arena.rotor_v_in = v_in;

        let drift = safe_core::step_rank2_so16_cayley_rotor(&mut arena, u_idx, v_idx, alpha);
        prop_assert!(drift.is_finite() && drift >= 0.0);

        // Generator antisymmetry A^T == -A
        for i in 0..ROTOR_DIM {
            prop_assert_eq!(arena.rotor_A[i * ROTOR_DIM + i], 0.0);
            for j in 0..ROTOR_DIM {
                prop_assert_eq!(
                    arena.rotor_A[i * ROTOR_DIM + j],
                    -arena.rotor_A[j * ROTOR_DIM + i]
                );
            }
        }

        // Orthonormality R^T R == I_16
        for j in 0..ROTOR_DIM {
            for k in 0..ROTOR_DIM {
                let mut dot = 0.0f64;
                for i in 0..ROTOR_DIM {
                    dot += (arena.rotor_R[i * ROTOR_DIM + j] as f64)
                        * (arena.rotor_R[i * ROTOR_DIM + k] as f64);
                }
                let expected = if j == k { 1.0 } else { 0.0 };
                prop_assert!(
                    (dot - expected).abs() <= 1e-5,
                    "SO(16) orthogonality failed at ({}, {}): {}", j, k, dot
                );
            }
        }

        // Matrix-vector match & norm preservation
        let v_norm = norm_f64(&v_in);
        for i in 0..ROTOR_DIM {
            let mut mv = 0.0f64;
            for j in 0..ROTOR_DIM {
                mv += (arena.rotor_R[i * ROTOR_DIM + j] as f64) * (v_in[j] as f64);
            }
            prop_assert!(
                ((arena.rotor_v_out[i] as f64) - mv).abs() <= 1e-4 * v_norm.max(1.0),
                "R*v_in mismatch at i={}: {} vs {}", i, arena.rotor_v_out[i], mv
            );
        }
        let out_norm = norm_f64(&arena.rotor_v_out);
        prop_assert!(
            (out_norm - v_norm).abs() <= 1e-4 * v_norm.max(1.0),
            "norm drift: in={} out={} reported={}", v_norm, out_norm, drift
        );

        // Identity on degenerate plane or alpha == 0
        if u_idx == v_idx || alpha == 0.0 {
            prop_assert_eq!(arena.rotor_v_out, v_in);
            prop_assert_eq!(drift, 0.0);
        }

        // Exact inverse via -alpha
        arena.rotor_v_in = arena.rotor_v_out;
        let _ = safe_core::step_rank2_so16_cayley_rotor(&mut arena, u_idx, v_idx, -alpha);
        for k in 0..ROTOR_DIM {
            prop_assert!(
                ((arena.rotor_v_out[k] - v_in[k]) as f64).abs() <= 1e-4 * v_norm.max(1.0),
                "Cayley inverse mismatch at k={}: {} vs {}", k, arena.rotor_v_out[k], v_in[k]
            );
        }
    }

    /// **Theorem 2.10a₂ (`cayley_rank2_orthogonality_nd`, `skewWedge_gram_schmidt`)**:
    /// Arbitrary vector-pair Rank-2 `so(16)` Cayley rotor satisfies:
    /// - Skew-symmetric `rotor_A`, orthogonal `rotor_R^T rotor_R == I_16`
    /// - Exact Cayley linear equation `(I - A) v_out == (I + A) v_in`
    /// - Norm preservation, inverse under `-alpha`, collinear identity, and Gram-Schmidt invariance.
    #[test]
    fn thm_2_10a_cayley_so16_arbitrary_vectors_equation_and_gram_schmidt(
        seed in any::<u64>(),
        alpha in mod_f32(10.0),
        gs_shift in -3.0f32..3.0f32,
        v_in_vec in prop::collection::vec(mod_f32(5.0), ROTOR_DIM),
    ) {
        let mut arena = alloc_arena_boxed(16, 16);
        let mut u: [f32; ROTOR_DIM] = fill_vec_f32(seed, 3.0, ROTOR_DIM).try_into().unwrap();
        let mut v: [f32; ROTOR_DIM] = fill_vec_f32(seed ^ 0xA55A, 3.0, ROTOR_DIM).try_into().unwrap();
        // Guarantee non-zero linearly independent pair for non-trivial rotation checks
        u[0] += 2.0;
        v[1] += 2.0;
        let v_in: [f32; ROTOR_DIM] = v_in_vec.try_into().unwrap();
        arena.rotor_v_in = v_in;

        let drift = safe_core::step_rank2_so16_cayley_rotor_vectors(&mut arena, &u, &v, alpha);
        prop_assert!(drift.is_finite() && drift >= 0.0);

        // Skew-symmetry of A and orthogonality of R
        for i in 0..ROTOR_DIM {
            prop_assert!(arena.rotor_A[i * ROTOR_DIM + i].abs() <= 1e-6);
            for j in 0..ROTOR_DIM {
                prop_assert!(
                    (arena.rotor_A[i * ROTOR_DIM + j] + arena.rotor_A[j * ROTOR_DIM + i]).abs()
                        <= 1e-5
                );
            }
        }
        for j in 0..ROTOR_DIM {
            for k in 0..ROTOR_DIM {
                let mut dot = 0.0f64;
                for i in 0..ROTOR_DIM {
                    dot += (arena.rotor_R[i * ROTOR_DIM + j] as f64)
                        * (arena.rotor_R[i * ROTOR_DIM + k] as f64);
                }
                let expected = if j == k { 1.0 } else { 0.0 };
                prop_assert!(
                    (dot - expected).abs() <= 1e-4,
                    "vector SO(16) orthogonality failed at ({}, {}): {}", j, k, dot
                );
            }
        }

        // Exact Cayley equation: (I - A) y == (I + A) x
        let v_out = arena.rotor_v_out;
        let in_norm = norm_f64(&v_in);
        let eq_scale = ((alpha.abs() as f64) + 1.0) * in_norm.max(1.0);
        for i in 0..ROTOR_DIM {
            let mut lhs = v_out[i] as f64;
            let mut rhs = v_in[i] as f64;
            for j in 0..ROTOR_DIM {
                let aij = arena.rotor_A[i * ROTOR_DIM + j] as f64;
                lhs -= aij * (v_out[j] as f64);
                rhs += aij * (v_in[j] as f64);
            }
            prop_assert!(
                (lhs - rhs).abs() <= 1e-3 * eq_scale,
                "Cayley equation failed at i={}: lhs={} rhs={}", i, lhs, rhs
            );
        }

        // Norm preservation
        let out_norm = norm_f64(&v_out);
        prop_assert!((out_norm - in_norm).abs() <= 1e-4 * in_norm.max(1.0));

        // Gram-Schmidt wedge invariance: v' = v + gs_shift * u spans the exact same oriented plane
        let v_shifted: [f32; ROTOR_DIM] = core::array::from_fn(|k| v[k] + gs_shift * u[k]);
        arena.rotor_v_in = v_in;
        let _ = safe_core::step_rank2_so16_cayley_rotor_vectors(&mut arena, &u, &v_shifted, alpha);
        for k in 0..ROTOR_DIM {
            prop_assert!(
                ((arena.rotor_v_out[k] - v_out[k]) as f64).abs() <= 1e-3 * in_norm.max(1.0),
                "Gram-Schmidt invariance failed at k={}: {} vs {}", k, arena.rotor_v_out[k], v_out[k]
            );
        }

        // Exact inverse via -alpha
        arena.rotor_v_in = v_out;
        let _ = safe_core::step_rank2_so16_cayley_rotor_vectors(&mut arena, &u, &v, -alpha);
        for k in 0..ROTOR_DIM {
            prop_assert!(
                ((arena.rotor_v_out[k] - v_in[k]) as f64).abs() <= 1e-3 * in_norm.max(1.0),
                "vector Cayley inverse failed at k={}: {} vs {}", k, arena.rotor_v_out[k], v_in[k]
            );
        }

        // Collinear pair (u, -3*u) acts as exact identity
        let u_col: [f32; ROTOR_DIM] = core::array::from_fn(|k| -3.0 * u[k]);
        arena.rotor_v_in = v_in;
        let d_col = safe_core::step_rank2_so16_cayley_rotor_vectors(&mut arena, &u, &u_col, alpha);
        prop_assert_eq!(d_col, 0.0);
        prop_assert_eq!(arena.rotor_v_out, v_in);
    }
}

// ============================================================================
// Theorem 7d–f: Kernel-9 2mm Cable Glare Filter & 3-Point Discrete Morse
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 2))]

    /// **Theorem 7d–f (`morseImpulse_iff_strict_extremum`, `caliper_morse_rejects_washout_step`,
    /// `caliper_morse_shields_thin_stringer`) & Kernel-9 SIMD/Scalar Parity**:
    /// - Quad-SIMD `beltrami_curl_rows_simd` matches scalar `beltrami_curl_scalar_range` exactly
    /// - Linear ramps & constant glare planes yield `0.0` curvature and `1.0` glare rejection
    /// - Isolated 2mm thin-cable spikes (`|delta| > 0.15`) yield `1.0` spike recovery
    /// - 3-point discrete Morse product/Laplacian discriminates spikes vs flat/monotone/damped plateaus.
    #[test]
    fn thm_2_7_beltrami_kernel9_cable_glare_and_morse_invariants(
        w_raw in 5usize..=31usize,
        h_raw in 5usize..=23usize,
        seed in any::<u64>(),
        ramp_a in -2.0f32..2.0f32,
        ramp_b in -2.0f32..2.0f32,
        ramp_c in -5.0f32..5.0f32,
        v_bg in -20.0f32..20.0f32,
        spike_amp in 0.25f32..5.0f32,
        spike_sign in prop_oneof![Just(1.0f32), Just(-1.0f32)],
        ramp_extra in 0.0f32..5.0f32,
        damped_frac in 0.05f32..0.4f32,
    ) {
        let w = if cfg!(miri) { 5 + (w_raw % 6) } else { w_raw };
        let h = if cfg!(miri) { 5 + (h_raw % 5) } else { h_raw };
        let total = w * h;

        // 1. Exact SIMD vs scalar parity on arbitrary random frames (including non-multiple-of-4/8 widths)
        let src = fill_vec_f32(seed, 5.0, total);
        let mut dst_simd = vec![0.0f32; total];
        let mut dst_scalar = vec![0.0f32; total];
        simd::beltrami_curl_rows_simd(&src, &mut dst_simd, w, h);
        for y in 1..(h - 1) {
            safe_core::beltrami_curl_scalar_range(&src, &mut dst_scalar, w, y, 1, w - 1);
        }
        for idx in 0..total {
            prop_assert!(
                (dst_simd[idx] - dst_scalar[idx]).abs() <= 1e-5,
                "SIMD vs scalar curl mismatch at idx={}: simd={} scalar={}",
                idx, dst_simd[idx], dst_scalar[idx]
            );
        }

        // 2. Linear planar ramp / constant glare: curvature == 0, glare_rejection == 1.0, zero spikes
        let mut arena = alloc_arena_boxed(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                arena.input_frame[idx] = ramp_a * (x as f32) + ramp_b * (y as f32) + ramp_c;
                arena.glare_mask[idx] = 1;
                arena.glare_frame[idx] = 0.0;
            }
        }
        let (rec_ramp, rej_ramp) = safe_core::process_beltrami_cable_glare_kernel9(&mut arena);
        prop_assert_eq!(rec_ramp, 1.0);
        prop_assert_eq!(rej_ramp, 1.0);
        prop_assert!(arena.cable_spikes[..total].iter().all(|&s| s == 0.0));

        // 3. Isolated 2mm thin-cable spike on flat background: curvature == 2*|delta| > 0.25 -> recovery == 1.0
        let cy = h / 2;
        let cx = w / 2;
        let delta = spike_sign * spike_amp;
        for idx in 0..total {
            arena.input_frame[idx] = v_bg;
            arena.glare_mask[idx] = 1;
            arena.glare_frame[idx] = 0.0;
        }
        arena.input_frame[cy * w + cx] = v_bg + delta;
        arena.glare_mask[cy * w + cx] = 0;
        arena.glare_frame[cy * w + cx] = 1.0;

        let (rec_spike, _) = safe_core::process_beltrami_cable_glare_kernel9(&mut arena);
        prop_assert_eq!(rec_spike, 1.0);
        prop_assert_eq!(arena.cable_spikes[cy * w + cx], 1.0);
        prop_assert!(
            (arena.curl_filtered[cy * w + cx] - 2.0 * spike_amp).abs()
                <= 1e-4 * (v_bg.abs() + spike_amp + 1.0)
        );

        // 4. 3-point discrete Morse algebraic invariants (Theorems 7d, 7e, 7f)
        // Isolated spike: I_Morse == delta^2 > 0 and laplacian3pt == delta
        let i_spike = safe_core::morse_3pt_product(v_bg, v_bg + delta, v_bg);
        let lap_spike = safe_core::morse_3pt_laplacian(v_bg, v_bg + delta, v_bg);
        prop_assert!(i_spike > 0.0);
        prop_assert!((i_spike - delta * delta).abs() <= 1e-3 * (delta * delta + v_bg.abs() + 1.0));
        prop_assert!((lap_spike - delta).abs() <= 1e-4 * (delta.abs() + v_bg.abs() + 1.0));

        // Exact flat step plateau (v_center == v_right): I_Morse == 0.0
        let i_flat = safe_core::morse_3pt_product(v_bg, v_bg + delta, v_bg + delta);
        prop_assert_eq!(i_flat, 0.0);

        // Monotone ramp (v_right continues past v_center): I_Morse <= 0.0
        let i_ramp = safe_core::morse_3pt_product(v_bg, v_bg + delta, v_bg + delta + spike_sign * ramp_extra);
        prop_assert!(i_ramp <= 1e-5 * (delta * delta + 1.0));

        // Damped step plateau: v_right = v_center - damped_frac * delta
        // Here I_Morse > 0, same direction as impulse, and |v_right - v_center| < |v_right - v_left|
        let v_center = v_bg + delta;
        let v_damped = v_center - damped_frac * delta;
        let i_damped = safe_core::morse_3pt_product(v_bg, v_center, v_damped);
        let step_diff = (v_damped - v_center).abs();
        let return_diff = (v_damped - v_bg).abs();
        prop_assert!(i_damped > 0.0);
        prop_assert!((v_damped - v_bg) * delta > 0.0);
        prop_assert!(step_diff < return_diff);
    }
}

// ============================================================================
// Scale-Invariant Sheaf Cavity CSP & SE(2) Contact-Chain Sheaf (Theorem 2.10b)
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 2))]

    /// Verifies exact algebraic area conservation `S_tok^2 + A_ref == S_ref^2`,
    /// saturation clamping to `0.0` when `A_ref >= S_ref^2`, and positive scale homogeneity
    /// `solve(k * S_ref, k^2 * A_ref) == k * solve(S_ref, A_ref)`.
    #[test]
    fn cavity_csp_scale_invariance_and_bounds(
        outer_side in 0.1f32..100.0f32,
        area_frac in 0.0f32..1.5f32,
        scale_k in 0.2f32..10.0f32,
    ) {
        let mut arena = alloc_arena_boxed(16, 16);
        let frame_area = area_frac * outer_side * outer_side;
        let s_tok = safe_core::solve_cavity_csp(&mut arena, outer_side, frame_area);
        prop_assert!(s_tok.is_finite() && s_tok >= 0.0);

        if frame_area >= outer_side * outer_side {
            prop_assert_eq!(s_tok, 0.0);
        } else {
            let lhs = (s_tok as f64) * (s_tok as f64) + (frame_area as f64);
            let rhs = (outer_side as f64) * (outer_side as f64);
            prop_assert!(
                (lhs - rhs).abs() <= 1e-4 * rhs.max(1.0),
                "area conservation violated: s_tok^2 + A = {} vs S^2 = {}", lhs, rhs
            );
        }

        // Exact positive scale invariance
        let s_scaled = safe_core::solve_cavity_csp(
            &mut arena,
            scale_k * outer_side,
            scale_k * scale_k * frame_area,
        );
        let expected_scaled = (scale_k as f64) * (s_tok as f64);
        prop_assert!(
            ((s_scaled as f64) - expected_scaled).abs() <= 1e-3 * (expected_scaled + 1.0),
            "scale invariance violated: got={} expected={}", s_scaled, expected_scaled
        );
    }

    /// **Theorem 2.10b (`contact_sheaf_non_penetration_invariant`)**:
    /// - Pushing a free chain moves every reached movable node by `(dx, dy)`
    /// - Pushing into a fixed wall (`dot > 0`) collapses displacement to `(0, 0)` (0 interpenetration)
    /// - Retreating from a fixed wall (`dot <= 0` on unilateral edge) allows free motion `(dx, dy)`
    /// - Bilateral `EDGE_CONTAINER_NESTING` propagates regardless of direction and locks on fixed node
    /// - Fixed ego always returns `(0, 0)` and missing ego ID returns `(0, 0)`.
    #[test]
    fn thm_2_10b_contact_sheaf_chain_non_penetration_and_nesting(
        angle in -core::f32::consts::PI..=core::f32::consts::PI,
        speed in 0.1f32..10.0f32,
        tangential in -5.0f32..5.0f32,
    ) {
        let nx = angle.cos();
        let ny = angle.sin();
        // Pushing vector has dot(n, d_push) = speed > 0; retreating vector has dot(n, d_pull) = -speed < 0
        let push_dx = speed * nx - tangential * ny;
        let push_dy = speed * ny + tangential * nx;
        let pull_dx = -speed * nx - tangential * ny;
        let pull_dy = -speed * ny + tangential * nx;

        // 1. Free chain: ego(10) -> movable(20) -> movable(30), disconnected node(40)
        let mut arena = alloc_arena_boxed(16, 16);
        arena.nodes[0] = make_node(10, 0.0, 0.0, 0);
        arena.nodes[1] = make_node(20, 1.0, 0.0, 0);
        arena.nodes[2] = make_node(30, 2.0, 0.0, 0);
        arena.nodes[3] = make_node(40, 9.0, 9.0, 0);
        arena.num_nodes = 4;
        arena.edges[0] = make_edge(10, 20, nx, ny, EDGE_UNILATERAL);
        arena.edges[1] = make_edge(20, 30, nx, ny, EDGE_UNILATERAL);
        arena.num_edges = 2;

        let out_free = safe_core::propagate_contact_sheaf_displacement(&mut arena, 10, push_dx, push_dy);
        prop_assert_eq!(out_free, (push_dx, push_dy));
        prop_assert_eq!((arena.nodes[0].x, arena.nodes[0].y), (push_dx, push_dy));
        prop_assert_eq!((arena.nodes[1].x, arena.nodes[1].y), (1.0 + push_dx, push_dy));
        prop_assert_eq!((arena.nodes[2].x, arena.nodes[2].y), (2.0 + push_dx, push_dy));
        // Unconnected node untouched
        prop_assert_eq!((arena.nodes[3].x, arena.nodes[3].y), (9.0, 9.0));

        // 2. Wall-blocked chain: add unilateral edge 30 -> fixed wall(50)
        arena.nodes[4] = make_node(50, 3.0, 0.0, 1);
        arena.num_nodes = 5;
        arena.edges[2] = make_edge(30, 50, nx, ny, EDGE_UNILATERAL);
        arena.num_edges = 3;
        let pre_x0 = arena.nodes[0].x;
        let out_locked = safe_core::propagate_contact_sheaf_displacement(&mut arena, 10, push_dx, push_dy);
        prop_assert_eq!(out_locked, (0.0, 0.0));
        prop_assert_eq!(arena.nodes[0].x, pre_x0);
        prop_assert_eq!((arena.nodes[0].vx, arena.nodes[0].vy), (0.0, 0.0));
        prop_assert_eq!((arena.nodes[4].x, arena.nodes[4].y), (3.0, 0.0));

        // 3. Retreating from wall (dot < 0 on unilateral edge): ego moves freely, wall ignored
        let out_pull = safe_core::propagate_contact_sheaf_displacement(&mut arena, 10, pull_dx, pull_dy);
        prop_assert_eq!(out_pull, (pull_dx, pull_dy));
        prop_assert_eq!(arena.nodes[0].x, pre_x0 + pull_dx);

        // 4. Container nesting carries child even when pulling away, and locks if anchored to fixed node
        arena.nodes[0] = make_node(1, 0.0, 0.0, 0);
        arena.nodes[1] = make_node(2, 0.0, 0.0, 0);
        arena.num_nodes = 2;
        arena.edges[0] = make_edge(1, 2, nx, ny, EDGE_CONTAINER_NESTING);
        arena.num_edges = 1;
        let out_nest = safe_core::propagate_contact_sheaf_displacement(&mut arena, 1, pull_dx, pull_dy);
        prop_assert_eq!(out_nest, (pull_dx, pull_dy));
        prop_assert_eq!((arena.nodes[1].x, arena.nodes[1].y), (pull_dx, pull_dy));

        arena.nodes[1].is_fixed = 1;
        let out_nest_locked = safe_core::propagate_contact_sheaf_displacement(&mut arena, 1, pull_dx, pull_dy);
        prop_assert_eq!(out_nest_locked, (0.0, 0.0));

        // 5. Missing ego_id safely returns (0, 0)
        prop_assert_eq!(
            safe_core::propagate_contact_sheaf_displacement(&mut arena, 9999, push_dx, push_dy),
            (0.0, 0.0)
        );
    }
}

// ============================================================================
// Arena Layout Disjointness, Safe-Core <-> C-ABI Parity & Defensive Audit
// ============================================================================

#[test]
fn robosnail_arena_layout_64b_alignment_disjointness_and_lifecycle() {
    assert_eq!(robosnail_arena_size_bytes(), ARENA_SIZE_BYTES);
    assert_eq!(size_of::<RoboSnailArena>(), 731_456);
    assert!(size_of::<RoboSnailArena>() <= ARENA_MAX_CEILING_BYTES);
    assert_eq!(align_of::<RoboSnailArena>(), 64);
    assert_eq!(size_of::<RoboContactNode>(), 48);
    assert_eq!(size_of::<RoboContactEdge>(), 32);
    assert_eq!(size_of::<CavityObject>(), 32);
    assert_eq!(size_of::<DiagnosticsTelemetry>(), 32);

    let partitions: [(&str, usize, usize); 19] = [
        ("input_frame", offset_of!(RoboSnailArena, input_frame), MAX_PIXELS * 4),
        ("glare_frame", offset_of!(RoboSnailArena, glare_frame), MAX_PIXELS * 4),
        ("curl_filtered", offset_of!(RoboSnailArena, curl_filtered), MAX_PIXELS * 4),
        ("cable_spikes", offset_of!(RoboSnailArena, cable_spikes), MAX_PIXELS * 4),
        ("salience_map", offset_of!(RoboSnailArena, salience_map), MAX_PIXELS * 4),
        ("scratch_buffer", offset_of!(RoboSnailArena, scratch_buffer), MAX_PIXELS * 4),
        ("ring_buffer", offset_of!(RoboSnailArena, ring_buffer), RING_BUFFER_SIZE * 4),
        ("glare_mask", offset_of!(RoboSnailArena, glare_mask), MAX_PIXELS),
        ("clock_mask", offset_of!(RoboSnailArena, clock_mask), MAX_PIXELS),
        ("nope_mask", offset_of!(RoboSnailArena, nope_mask), MAX_PIXELS),
        ("scratch_mask", offset_of!(RoboSnailArena, scratch_mask), MAX_PIXELS),
        ("nodes", offset_of!(RoboSnailArena, nodes), MAX_CONTACT_NODES * 48),
        ("edges", offset_of!(RoboSnailArena, edges), MAX_CONTACT_EDGES * 32),
        ("cavities", offset_of!(RoboSnailArena, cavities), MAX_CAVITY_OBJECTS * 32),
        ("rotor_A", offset_of!(RoboSnailArena, rotor_A), ROTOR_DIM * ROTOR_DIM * 4),
        ("rotor_R", offset_of!(RoboSnailArena, rotor_R), ROTOR_DIM * ROTOR_DIM * 4),
        ("rotor_v_in", offset_of!(RoboSnailArena, rotor_v_in), ROTOR_DIM * 4),
        ("rotor_v_out", offset_of!(RoboSnailArena, rotor_v_out), ROTOR_DIM * 4),
        ("telemetry", offset_of!(RoboSnailArena, telemetry), 32),
    ];

    for (name, off, _) in &partitions {
        assert!(off.is_multiple_of(64), "partition {} not 64B aligned: {}", name, off);
    }
    for i in 0..partitions.len() {
        for j in (i + 1)..partitions.len() {
            assert!(
                partitions[i].1 + partitions[i].2 <= partitions[j].1,
                "partitions {} and {} overlap",
                partitions[i].0,
                partitions[j].0
            );
        }
    }

    let arena = alloc_arena_boxed(32, 24);
    assert!(((&*arena as *const RoboSnailArena) as usize).is_multiple_of(64));
    assert_eq!((arena.width, arena.height), (32, 24));
    assert_eq!(arena.nodes[0].mass, 1.0);
    assert_eq!(arena.nodes[0].radius, 1.0);
    assert_eq!(arena.nodes[0].container_id, -1);
    for i in 0..ROTOR_DIM {
        for j in 0..ROTOR_DIM {
            assert_eq!(arena.rotor_R[i * ROTOR_DIM + j], if i == j { 1.0 } else { 0.0 });
        }
    }
}

proptest! {
    #![proptest_config(pbt_config(48, 2))]

    /// Verifies bit-exact parity between `safe_core::*` and all 11 C-ABI entry points.
    #[test]
    fn safe_core_matches_c_abi_all_11_exports(
        seed in any::<u64>(),
        u_idx in 0u32..16u32,
        v_idx in 0u32..16u32,
        alpha in mod_f32(5.0),
        outer_side in 1.0f32..20.0f32,
        frame_area in 0.0f32..200.0f32,
        dx in mod_f32(5.0),
        dy in mod_f32(5.0),
    ) {
        let mut a_safe = alloc_arena_boxed(8, 8);
        let mut a_ffi = alloc_arena_boxed(8, 8);

        // 1. Glare frame load + Kernel-9 cable glare processing
        let frame = fill_vec_f32(seed, 1.0, 64);
        let gmask = vec![1u8; 64];
        let mut cmask = vec![0.0f32; 64];
        cmask[4 * 8 + 4] = 1.0;

        a_safe.width = 8;
        a_safe.height = 8;
        a_safe.input_frame[..64].copy_from_slice(&frame);
        a_safe.glare_mask[..64].copy_from_slice(&gmask);
        a_safe.glare_frame[..64].copy_from_slice(&cmask);
        let (rec_s, rej_s) = safe_core::process_beltrami_cable_glare_kernel9(&mut a_safe);

        let (mut rec_f, mut rej_f) = (-1.0f32, -1.0f32);
        prop_assert_eq!(
            unsafe {
                robosnail_load_glare_frame(
                    &mut *a_ffi,
                    frame.as_ptr(),
                    gmask.as_ptr(),
                    cmask.as_ptr(),
                    8,
                    8,
                )
            },
            0
        );
        prop_assert_eq!(
            unsafe { robosnail_process_cable_glare(&mut *a_ffi, &mut rec_f, &mut rej_f) },
            0
        );
        prop_assert_eq!(rec_s.to_bits(), rec_f.to_bits());
        prop_assert_eq!(rej_s.to_bits(), rej_f.to_bits());

        // 2. Rotor input + basis-plane Cayley step + vector Cayley step
        let vin: [f32; ROTOR_DIM] = fill_vec_f32(seed ^ 1, 2.0, ROTOR_DIM).try_into().unwrap();
        let uvec: [f32; ROTOR_DIM] = fill_vec_f32(seed ^ 2, 2.0, ROTOR_DIM).try_into().unwrap();
        let vvec: [f32; ROTOR_DIM] = fill_vec_f32(seed ^ 3, 2.0, ROTOR_DIM).try_into().unwrap();

        a_safe.rotor_v_in = vin;
        let d_s = safe_core::step_rank2_so16_cayley_rotor(&mut a_safe, u_idx as usize, v_idx as usize, alpha);
        let mut d_f = -1.0f32;
        prop_assert_eq!(unsafe { robosnail_set_rotor_input(&mut *a_ffi, vin.as_ptr()) }, 0);
        prop_assert_eq!(
            unsafe { robosnail_cayley_rotor_step(&mut *a_ffi, u_idx, v_idx, alpha, &mut d_f) },
            0
        );
        prop_assert_eq!(d_s.to_bits(), d_f.to_bits());
        prop_assert_eq!(a_safe.rotor_v_out, a_ffi.rotor_v_out);

        let dv_s = safe_core::step_rank2_so16_cayley_rotor_vectors(&mut a_safe, &uvec, &vvec, alpha);
        let mut dv_f = -1.0f32;
        prop_assert_eq!(
            unsafe {
                robosnail_cayley_rotor_step_vectors(
                    &mut *a_ffi,
                    uvec.as_ptr(),
                    vvec.as_ptr(),
                    alpha,
                    &mut dv_f,
                )
            },
            0
        );
        prop_assert_eq!(dv_s.to_bits(), dv_f.to_bits());
        prop_assert_eq!(a_safe.rotor_v_out, a_ffi.rotor_v_out);

        // 3. Cavity CSP
        let tok_s = safe_core::solve_cavity_csp(&mut a_safe, outer_side, frame_area);
        let mut tok_f = -1.0f32;
        prop_assert_eq!(
            unsafe { robosnail_cavity_csp_solve(&mut *a_ffi, outer_side, frame_area, &mut tok_f) },
            0
        );
        prop_assert_eq!(tok_s.to_bits(), tok_f.to_bits());

        // 4. Contact graph + contact sheaf + diagnostics
        let nodes = [make_node(0, 0.0, 0.0, 0), make_node(1, 1.0, 0.0, 1)];
        let edges = [make_edge(0, 1, 1.0, 0.0, EDGE_UNILATERAL)];
        a_safe.nodes[..2].copy_from_slice(&nodes);
        a_safe.edges[..1].copy_from_slice(&edges);
        a_safe.num_nodes = 2;
        a_safe.num_edges = 1;
        a_safe.telemetry.total_contact_nodes = 2;
        a_safe.telemetry.total_contact_edges = 1;
        let (sdx, sdy) = safe_core::propagate_contact_sheaf_displacement(&mut a_safe, 0, dx, dy);

        let (mut fdx, mut fdy) = (-1.0f32, -1.0f32);
        prop_assert_eq!(
            unsafe {
                robosnail_set_contact_graph(&mut *a_ffi, nodes.as_ptr(), 2, edges.as_ptr(), 1)
            },
            0
        );
        prop_assert_eq!(
            unsafe { robosnail_solve_contact_sheaf(&mut *a_ffi, 0, dx, dy, &mut fdx, &mut fdy) },
            0
        );
        prop_assert_eq!((sdx, sdy), (fdx, fdy));

        let mut diag = DiagnosticsTelemetry::default();
        prop_assert_eq!(unsafe { robosnail_get_diagnostics(&*a_ffi, &mut diag) }, 0);
        prop_assert_eq!(diag, a_safe.telemetry);
    }

    /// Defensive C-ABI audit: null pointers, misaligned pointers, overlapping slices/outputs,
    /// capacity overflows, negative/non-finite args, and atomic failure on invalid cable mask.
    #[test]
    fn c_abi_defensive_null_alignment_overlap_bounds_and_non_finite(
        bad_f32 in non_finite_f32(),
        bad_idx in 16u32..1000u32,
        bad_dim in prop_oneof![Just(0u32), (GRID_SIZE as u32 + 1)..=512u32],
    ) {
        let mut arena = alloc_arena_boxed(8, 8);
        let ok16 = [1.0f32; ROTOR_DIM];
        let mut bad16 = [1.0f32; ROTOR_DIM];
        bad16[5] = bad_f32;
        let ok64 = [0.5f32; 64];
        let mut bad64 = [0.5f32; 64];
        bad64[10] = bad_f32;

        // Backing `[u64; 16]` is 8-byte aligned so `+1` is guaranteed misaligned for f32/struct/arena
        let mut unaligned = [0u64; 16];
        let raw = unaligned.as_mut_ptr() as *mut u8;
        let mis_arena = (if (raw as usize).is_multiple_of(64) {
            unsafe { raw.add(1) }
        } else {
            raw
        }) as *mut RoboSnailArena;
        let mis_f32 = unsafe { raw.add(1) } as *mut f32;
        let mis_diag = unsafe { raw.add(1) } as *mut DiagnosticsTelemetry;

        // Null & misaligned arena pointers
        unsafe {
            robosnail_arena_init(core::ptr::null_mut(), 8, 8);
            robosnail_arena_init(mis_arena, 8, 8);
        }
        prop_assert_eq!(unsafe { robosnail_load_glare_frame(core::ptr::null_mut(), ok64.as_ptr(), core::ptr::null(), core::ptr::null(), 8, 8) }, -1);
        prop_assert_eq!(unsafe { robosnail_load_glare_frame(mis_arena, ok64.as_ptr(), core::ptr::null(), core::ptr::null(), 8, 8) }, -1);
        prop_assert_eq!(unsafe { robosnail_process_cable_glare(core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_set_rotor_input(core::ptr::null_mut(), ok16.as_ptr()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step(core::ptr::null_mut(), 0, 1, 0.2, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step_vectors(core::ptr::null_mut(), ok16.as_ptr(), ok16.as_ptr(), 0.2, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cavity_csp_solve(core::ptr::null_mut(), 4.0, 2.0, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_set_contact_graph(core::ptr::null_mut(), core::ptr::null(), 0, core::ptr::null(), 0) }, -1);
        prop_assert_eq!(unsafe { robosnail_solve_contact_sheaf(core::ptr::null_mut(), 0, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_get_diagnostics(core::ptr::null(), mis_diag) }, -1);

        // Bounds, null inputs, non-finite inputs, and atomic failure on bad true_cable_mask
        let ptr: *mut RoboSnailArena = &mut *arena;
        prop_assert_eq!(unsafe { robosnail_load_glare_frame(ptr, core::ptr::null(), core::ptr::null(), core::ptr::null(), 8, 8) }, -1);
        prop_assert_eq!(unsafe { robosnail_load_glare_frame(ptr, ok64.as_ptr(), core::ptr::null(), core::ptr::null(), bad_dim, 8) }, -1);
        prop_assert_eq!(unsafe { robosnail_load_glare_frame(ptr, bad64.as_ptr(), core::ptr::null(), core::ptr::null(), 8, 8) }, -1);
        // Atomic failure: bad true_cable_mask must not mutate arena.width
        prop_assert_eq!(unsafe { robosnail_load_glare_frame(ptr, ok64.as_ptr(), core::ptr::null(), bad64.as_ptr(), 4, 4) }, -1);
        prop_assert_eq!(arena.width, 8);

        let ptr: *mut RoboSnailArena = &mut *arena;
        prop_assert_eq!(unsafe { robosnail_set_rotor_input(ptr, bad16.as_ptr()) }, -1);
        prop_assert_eq!(unsafe { robosnail_set_rotor_input(ptr, mis_f32 as *const f32) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step(ptr, bad_idx, 0, 0.1, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step(ptr, 0, 1, bad_f32, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step(ptr, 0, 1, 0.1, mis_f32) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step(ptr, 0, 1, 0.1, ptr as *mut f32) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step_vectors(ptr, bad16.as_ptr(), ok16.as_ptr(), 0.1, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cayley_rotor_step_vectors(ptr, ok16.as_ptr(), ok16.as_ptr(), bad_f32, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cavity_csp_solve(ptr, -1.0, 2.0, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cavity_csp_solve(ptr, 4.0, -0.5, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cavity_csp_solve(ptr, bad_f32, 2.0, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_cavity_csp_solve(ptr, 4.0, 2.0, mis_f32) }, -1);
        prop_assert_eq!(unsafe { robosnail_set_contact_graph(ptr, core::ptr::null(), 1, core::ptr::null(), 0) }, -1);
        prop_assert_eq!(unsafe { robosnail_set_contact_graph(ptr, core::ptr::null(), (MAX_CONTACT_NODES + 1) as u32, core::ptr::null(), 0) }, -1);
        prop_assert_eq!(unsafe { robosnail_set_contact_graph(ptr, core::ptr::null(), 0, core::ptr::null(), (MAX_CONTACT_EDGES + 1) as u32) }, -1);
        prop_assert_eq!(unsafe { robosnail_solve_contact_sheaf(ptr, 0, bad_f32, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_solve_contact_sheaf(ptr, 0, 1.0, 0.0, mis_f32, core::ptr::null_mut()) }, -1);
        prop_assert_eq!(unsafe { robosnail_get_diagnostics(ptr as *const _, mis_diag) }, -1);
        prop_assert_eq!(unsafe { robosnail_get_diagnostics(ptr as *const _, ptr as *mut DiagnosticsTelemetry) }, -1);
    }
}
