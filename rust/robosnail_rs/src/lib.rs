//! robosnail_rs: Allocation-free `#![no_std]` Rust Quad-SIMD & C-ABI arena kernel for
//! embodied robotics, kinematic contact-chain sheaves, 2mm cable glare suppression,
//! scale-invariant sheaf cavity docking, and online Rank-2 `so(16)` Cayley rotor TTT.
//!
//! Architecture (Tier 1 Safe Core / Thin FFI Shell):
//! - [`safe_core`] (`#![forbid(unsafe_code)]`): Pure `#![no_std]` mathematical utilities,
//!   Kernel-9 2mm cable glare filter, online Rank-2 `so(16)` Cayley rotors, sheaf cavity CSP,
//!   and `SE(2)` kinematic contact-chain sheaf propagation.
//! - `simd`: Isolated Quad-SIMD leaf kernels (`AVX2`, `SSE2`, `NEON`, `WASM128`, scalar).
//! - `lib.rs`: Static `#[repr(C, align(64))]` `RoboSnailArena` (`731,456 B`) and all 11
//!   exported C-ABI symbols (`include/robosnail.h`) behind defensive null, alignment,
//!   bounds, finiteness, and overlap guards.

#![cfg_attr(not(any(feature = "std", test)), no_std)]

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #1", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable();
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn robosnail_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test))]
extern crate std;

pub mod safe_core;
pub mod simd;

use core::mem::{align_of, offset_of, size_of};

// Re-export public math helpers at crate root for backwards compatibility
pub use safe_core::{
    abs_f32, abs_f64, eval_norm_sq_slice, exact_sphere_norm_ulp_polish, fast_ln,
    fast_sqrt_scalar_f32, fast_sqrt_scalar_f64, ulp_add,
};
pub use simd::{fast_sqrt, fast_sqrt_f64};

#[inline(always)]
pub fn sqrt_f32(x: f32) -> f32 {
    fast_sqrt(x)
}

pub const GRID_SIZE: usize = 128;
pub const MAX_PIXELS: usize = GRID_SIZE * GRID_SIZE; // 16,384 floats = 65,536 bytes
pub const RING_BUFFER_SIZE: usize = MAX_PIXELS * 4; // 65,536 floats = 262,144 bytes
pub const MAX_CONTACT_NODES: usize = 64;
pub const MAX_CONTACT_EDGES: usize = 128;
pub const ROTOR_DIM: usize = 16;
pub const MAX_CAVITY_OBJECTS: usize = 32;
pub const ARENA_SIZE_BYTES: usize = 731_456;
pub const ARENA_MAX_CEILING_BYTES: usize = 2_097_152;

pub const EDGE_UNILATERAL: u32 = 0;
pub const EDGE_CONTAINER_NESTING: u32 = 1;
pub const EDGE_PEG_DOCKING: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoboContactNode {
    pub id: u32,
    pub color: u32,
    pub x: f32,
    pub y: f32,
    pub theta: f32,
    pub vx: f32,
    pub vy: f32,
    pub omega: f32,
    pub mass: f32,
    pub radius: f32,
    pub is_fixed: u32,
    pub container_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RoboContactEdge {
    pub u: u32,
    pub v: u32,
    pub normal_x: f32,
    pub normal_y: f32,
    pub contact_distance: f32,
    pub is_active: u32,
    pub edge_type: u32, // 0 = unilateral contact, 1 = container nesting, 2 = peg docking
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CavityObject {
    pub id: u32,
    pub color: u32,
    pub outer_dim: f32,
    pub inner_area: f32,
    pub token_side: f32,
    pub center_x: f32,
    pub center_y: f32,
    pub is_docked: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DiagnosticsTelemetry {
    pub cable_spike_recovery_rate: f32,
    pub glare_rejection_rate: f32,
    pub max_norm_drift: f32,
    pub total_contact_nodes: u32,
    pub total_contact_edges: u32,
    pub cavity_csp_solved_count: u32,
    pub kinematic_chain_depth: u32,
    pub execution_cycles: u32,
}

/// Static `RoboSnailArena` (`731,456 B <= 2,097,152 B` SRAM footprint).
/// All major sub-buffers are 64-byte cache-line aligned with zero dynamic heap allocations.
#[allow(non_snake_case)]
#[repr(C, align(64))]
pub struct RoboSnailArena {
    pub input_frame: [f32; MAX_PIXELS],              // offset       0, size  65,536 B
    pub glare_frame: [f32; MAX_PIXELS],              // offset  65,536, size  65,536 B
    pub curl_filtered: [f32; MAX_PIXELS],            // offset 131,072, size  65,536 B
    pub cable_spikes: [f32; MAX_PIXELS],             // offset 196,608, size  65,536 B
    pub salience_map: [f32; MAX_PIXELS],             // offset 262,144, size  65,536 B
    pub scratch_buffer: [f32; MAX_PIXELS],           // offset 327,680, size  65,536 B
    pub ring_buffer: [f32; RING_BUFFER_SIZE],        // offset 393,216, size 262,144 B
    pub glare_mask: [u8; MAX_PIXELS],                // offset 655,360, size  16,384 B
    pub clock_mask: [u8; MAX_PIXELS],                // offset 671,744, size  16,384 B
    pub nope_mask: [u8; MAX_PIXELS],                 // offset 688,128, size  16,384 B
    pub scratch_mask: [u8; MAX_PIXELS],              // offset 704,512, size  16,384 B
    pub nodes: [RoboContactNode; MAX_CONTACT_NODES], // offset 720,896, size   3,072 B
    pub edges: [RoboContactEdge; MAX_CONTACT_EDGES], // offset 723,968, size   4,096 B
    pub cavities: [CavityObject; MAX_CAVITY_OBJECTS], // offset 728,064, size  1,024 B
    pub rotor_A: [f32; ROTOR_DIM * ROTOR_DIM],       // offset 729,088, size   1,024 B
    pub rotor_R: [f32; ROTOR_DIM * ROTOR_DIM],       // offset 730,112, size   1,024 B
    pub rotor_v_in: [f32; ROTOR_DIM],                // offset 731,136, size      64 B
    pub rotor_v_out: [f32; ROTOR_DIM],               // offset 731,200, size      64 B
    pub telemetry: DiagnosticsTelemetry,             // offset 731,264, size      32 B
    pub num_nodes: u32,                              // offset 731,296
    pub num_edges: u32,                              // offset 731,300
    pub num_cavities: u32,                           // offset 731,304
    pub width: u32,                                  // offset 731,308
    pub height: u32,                                 // offset 731,312
    pub frame_counter: u32,                          // offset 731,316
    pub _padding: [u8; 136],                         // offset 731,320..731,456 (explicit 64B tail)
}

// Compile-time static SRAM size, alignment, and offset verification
const _: () = {
    assert!(size_of::<RoboContactNode>() == 48);
    assert!(size_of::<RoboContactEdge>() == 32);
    assert!(size_of::<CavityObject>() == 32);
    assert!(size_of::<DiagnosticsTelemetry>() == 32);
    assert!(align_of::<RoboSnailArena>() == 64);
    assert!(size_of::<RoboSnailArena>() == ARENA_SIZE_BYTES);
    assert!(size_of::<RoboSnailArena>() <= ARENA_MAX_CEILING_BYTES);
    assert!(offset_of!(RoboSnailArena, input_frame) == 0);
    assert!(offset_of!(RoboSnailArena, glare_frame) == 65_536);
    assert!(offset_of!(RoboSnailArena, curl_filtered) == 131_072);
    assert!(offset_of!(RoboSnailArena, cable_spikes) == 196_608);
    assert!(offset_of!(RoboSnailArena, salience_map) == 262_144);
    assert!(offset_of!(RoboSnailArena, scratch_buffer) == 327_680);
    assert!(offset_of!(RoboSnailArena, ring_buffer) == 393_216);
    assert!(offset_of!(RoboSnailArena, glare_mask) == 655_360);
    assert!(offset_of!(RoboSnailArena, clock_mask) == 671_744);
    assert!(offset_of!(RoboSnailArena, nope_mask) == 688_128);
    assert!(offset_of!(RoboSnailArena, scratch_mask) == 704_512);
    assert!(offset_of!(RoboSnailArena, nodes) == 720_896);
    assert!(offset_of!(RoboSnailArena, edges) == 723_968);
    assert!(offset_of!(RoboSnailArena, cavities) == 728_064);
    assert!(offset_of!(RoboSnailArena, rotor_A) == 729_088);
    assert!(offset_of!(RoboSnailArena, rotor_R) == 730_112);
    assert!(offset_of!(RoboSnailArena, rotor_v_in) == 731_136);
    assert!(offset_of!(RoboSnailArena, rotor_v_out) == 731_200);
    assert!(offset_of!(RoboSnailArena, telemetry) == 731_264);
    assert!(offset_of!(RoboSnailArena, num_nodes) == 731_296);
};

impl Default for RoboSnailArena {
    fn default() -> Self {
        Self::new()
    }
}

impl RoboSnailArena {
    pub const fn new() -> Self {
        Self {
            input_frame: [0.0; MAX_PIXELS],
            glare_frame: [0.0; MAX_PIXELS],
            curl_filtered: [0.0; MAX_PIXELS],
            cable_spikes: [0.0; MAX_PIXELS],
            salience_map: [0.0; MAX_PIXELS],
            scratch_buffer: [0.0; MAX_PIXELS],
            ring_buffer: [0.0; RING_BUFFER_SIZE],
            glare_mask: [0; MAX_PIXELS],
            clock_mask: [0; MAX_PIXELS],
            nope_mask: [0; MAX_PIXELS],
            scratch_mask: [0; MAX_PIXELS],
            nodes: [RoboContactNode {
                id: 0,
                color: 0,
                x: 0.0,
                y: 0.0,
                theta: 0.0,
                vx: 0.0,
                vy: 0.0,
                omega: 0.0,
                mass: 1.0,
                radius: 1.0,
                is_fixed: 0,
                container_id: -1,
            }; MAX_CONTACT_NODES],
            edges: [RoboContactEdge {
                u: 0,
                v: 0,
                normal_x: 0.0,
                normal_y: 0.0,
                contact_distance: 0.0,
                is_active: 0,
                edge_type: 0,
                _pad: 0,
            }; MAX_CONTACT_EDGES],
            cavities: [CavityObject {
                id: 0,
                color: 0,
                outer_dim: 0.0,
                inner_area: 0.0,
                token_side: 0.0,
                center_x: 0.0,
                center_y: 0.0,
                is_docked: 0,
            }; MAX_CAVITY_OBJECTS],
            rotor_A: [0.0; ROTOR_DIM * ROTOR_DIM],
            rotor_R: [0.0; ROTOR_DIM * ROTOR_DIM],
            rotor_v_in: [0.0; ROTOR_DIM],
            rotor_v_out: [0.0; ROTOR_DIM],
            telemetry: DiagnosticsTelemetry {
                cable_spike_recovery_rate: 0.0,
                glare_rejection_rate: 0.0,
                max_norm_drift: 0.0,
                total_contact_nodes: 0,
                total_contact_edges: 0,
                cavity_csp_solved_count: 0,
                kinematic_chain_depth: 0,
                execution_cycles: 0,
            },
            num_nodes: 0,
            num_edges: 0,
            num_cavities: 0,
            width: GRID_SIZE as u32,
            height: GRID_SIZE as u32,
            frame_counter: 0,
            _padding: [0; 136],
        }
    }

    pub fn reset(&mut self, w: u32, h: u32) {
        safe_core::reset_arena(self, w, h);
    }

    pub fn process_beltrami_cable_glare_kernel9(&mut self) -> (f32, f32) {
        safe_core::process_beltrami_cable_glare_kernel9(self)
    }

    pub fn step_rank2_so16_cayley_rotor(&mut self, u_idx: usize, v_idx: usize, alpha: f32) -> f32 {
        safe_core::step_rank2_so16_cayley_rotor(self, u_idx, v_idx, alpha)
    }

    pub fn step_rank2_so16_cayley_rotor_vectors(
        &mut self,
        u: &[f32; ROTOR_DIM],
        v: &[f32; ROTOR_DIM],
        alpha: f32,
    ) -> f32 {
        safe_core::step_rank2_so16_cayley_rotor_vectors(self, u, v, alpha)
    }

    pub fn solve_cavity_csp(&mut self, outer_side: f32, frame_area: f32) -> f32 {
        safe_core::solve_cavity_csp(self, outer_side, frame_area)
    }

    pub fn propagate_contact_sheaf_displacement(
        &mut self,
        ego_node_id: u32,
        dx: f32,
        dy: f32,
    ) -> (f32, f32) {
        safe_core::propagate_contact_sheaf_displacement(self, ego_node_id, dx, dy)
    }
}

// ============================================================================
// ROS 2 / ANSI C-ABI Exported Functions (Thin Defensive FFI Shell)
// ============================================================================

#[inline(always)]
fn is_valid_arena_ptr(ptr: *const RoboSnailArena) -> bool {
    !ptr.is_null() && ptr.is_aligned()
}

#[inline(always)]
fn range_disjoint_from_arena<T>(
    ptr: *const T,
    len: usize,
    arena_ptr: *const RoboSnailArena,
) -> bool {
    let Some(byte_len) = len.checked_mul(size_of::<T>()) else {
        return false;
    };
    if byte_len > isize::MAX as usize {
        return false;
    }
    let start = ptr as usize;
    let end = start.saturating_add(byte_len);
    let arena_start = arena_ptr as usize;
    let arena_end = arena_start.saturating_add(size_of::<RoboSnailArena>());
    end <= arena_start || start >= arena_end
}

#[inline(always)]
fn is_valid_opt_out_ptr<T>(ptr: *mut T, arena_ptr: *const RoboSnailArena) -> bool {
    if ptr.is_null() {
        return true;
    }
    ptr.is_aligned() && range_disjoint_from_arena(ptr as *const T, 1, arena_ptr)
}

#[inline(always)]
fn is_valid_in_slice<T>(ptr: *const T, len: usize, arena_ptr: *const RoboSnailArena) -> bool {
    !ptr.is_null() && ptr.is_aligned() && range_disjoint_from_arena(ptr, len, arena_ptr)
}

/// Returns `sizeof(RoboSnailArena)` in bytes (`731,456`).
#[no_mangle]
pub extern "C" fn robosnail_arena_size_bytes() -> usize {
    size_of::<RoboSnailArena>()
}

/// Initializes or resets a 64-byte aligned [`RoboSnailArena`] in-place (safe on uninitialized memory).
///
/// # Safety
/// If non-null and 64-byte aligned, `arena` must point to writable storage of size
/// `sizeof(RoboSnailArena)`.
#[no_mangle]
pub unsafe extern "C" fn robosnail_arena_init(
    arena: *mut RoboSnailArena,
    width: u32,
    height: u32,
) {
    if is_valid_arena_ptr(arena) {
        core::ptr::write_bytes(arena as *mut u8, 0, size_of::<RoboSnailArena>());
        safe_core::init_arena_defaults(&mut *arena, width, height);
    }
}

/// Copies a 2D sensory input frame (plus optional glare/cable masks) into the arena.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// `input_frame` must be aligned, disjoint from `arena`, and point to `width * height` finite `f32` values.
/// Optional `glare_mask` and `true_cable_mask` (if non-null) must be aligned, disjoint from `arena`,
/// and hold `width * height` entries.
#[no_mangle]
pub unsafe extern "C" fn robosnail_load_glare_frame(
    arena: *mut RoboSnailArena,
    input_frame: *const f32,
    glare_mask: *const u8,
    true_cable_mask: *const f32,
    width: u32,
    height: u32,
) -> i32 {
    if !is_valid_arena_ptr(arena) {
        return -1;
    }
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || w > GRID_SIZE || h > GRID_SIZE {
        return -1;
    }
    let Some(total) = w.checked_mul(h) else {
        return -1;
    };
    if total > MAX_PIXELS {
        return -1;
    }
    if !is_valid_in_slice(input_frame, total, arena) {
        return -1;
    }
    if !glare_mask.is_null() && !is_valid_in_slice(glare_mask, total, arena) {
        return -1;
    }
    if !true_cable_mask.is_null() && !is_valid_in_slice(true_cable_mask, total, arena) {
        return -1;
    }

    // Validate all inputs before mutating arena state (atomic failure guarantee)
    let in_slice = core::slice::from_raw_parts(input_frame, total);
    if !in_slice.iter().all(|x| x.is_finite()) {
        return -1;
    }
    let cm_opt = if !true_cable_mask.is_null() {
        let cm = core::slice::from_raw_parts(true_cable_mask, total);
        if !cm.iter().all(|x| x.is_finite()) {
            return -1;
        }
        Some(cm)
    } else {
        None
    };

    let a = &mut *arena;
    a.width = width;
    a.height = height;
    a.input_frame[..total].copy_from_slice(in_slice);
    if !glare_mask.is_null() {
        let gm = core::slice::from_raw_parts(glare_mask, total);
        a.glare_mask[..total].copy_from_slice(gm);
    } else {
        a.glare_mask[..total].fill(0);
    }
    if let Some(cm) = cm_opt {
        a.glare_frame[..total].copy_from_slice(cm);
    } else {
        a.glare_frame[..total].fill(0.0);
    }
    0
}

/// Processes cable glare and evaluates spike recovery and glare rejection rates.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// Output pointers `spike_recovery_out` and `glare_rejection_out` must be null or aligned & disjoint from `arena`.
#[no_mangle]
pub unsafe extern "C" fn robosnail_process_cable_glare(
    arena: *mut RoboSnailArena,
    spike_recovery_out: *mut f32,
    glare_rejection_out: *mut f32,
) -> i32 {
    if !is_valid_arena_ptr(arena)
        || !is_valid_opt_out_ptr(spike_recovery_out, arena)
        || !is_valid_opt_out_ptr(glare_rejection_out, arena)
    {
        return -1;
    }
    let (rec, rej) = safe_core::process_beltrami_cable_glare_kernel9(&mut *arena);
    if !spike_recovery_out.is_null() {
        *spike_recovery_out = rec;
    }
    if !glare_rejection_out.is_null() {
        *glare_rejection_out = rej;
    }
    0
}

/// Loads a 16-element finite state vector into `arena.rotor_v_in`.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// `v_in` must be aligned, disjoint from `arena`, and point to 16 readable finite `f32` values.
#[no_mangle]
pub unsafe extern "C" fn robosnail_set_rotor_input(
    arena: *mut RoboSnailArena,
    v_in: *const f32,
) -> i32 {
    if !is_valid_arena_ptr(arena) || !is_valid_in_slice(v_in, ROTOR_DIM, arena) {
        return -1;
    }
    let slice = core::slice::from_raw_parts(v_in, ROTOR_DIM);
    if !slice.iter().all(|x| x.is_finite()) {
        return -1;
    }
    (&mut *arena).rotor_v_in.copy_from_slice(slice);
    0
}

/// Performs an online rank-2 `so(16)` Cayley rotor step.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// If non-null, `norm_drift_out` must be aligned, disjoint from `arena`, and point to a writable `f32`.
#[no_mangle]
pub unsafe extern "C" fn robosnail_cayley_rotor_step(
    arena: *mut RoboSnailArena,
    u_idx: u32,
    v_idx: u32,
    alpha: f32,
    norm_drift_out: *mut f32,
) -> i32 {
    if !is_valid_arena_ptr(arena)
        || u_idx >= ROTOR_DIM as u32
        || v_idx >= ROTOR_DIM as u32
        || !alpha.is_finite()
        || !is_valid_opt_out_ptr(norm_drift_out, arena)
    {
        return -1;
    }
    let a = &mut *arena;
    if !a.rotor_v_in.iter().all(|x| x.is_finite()) {
        return -1;
    }
    let drift = safe_core::step_rank2_so16_cayley_rotor(a, u_idx as usize, v_idx as usize, alpha);
    if !norm_drift_out.is_null() {
        *norm_drift_out = drift;
    }
    0
}

/// Performs an online rank-2 `so(16)` Cayley rotor step from arbitrary generator vectors `u`, `v`.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// `u_vec` and `v_vec` must be aligned, disjoint from `arena`, and point to 16 readable finite `f32` values.
/// If non-null, `norm_drift_out` must be aligned, disjoint from `arena`, and point to a writable `f32`.
#[no_mangle]
pub unsafe extern "C" fn robosnail_cayley_rotor_step_vectors(
    arena: *mut RoboSnailArena,
    u_vec: *const f32,
    v_vec: *const f32,
    alpha: f32,
    norm_drift_out: *mut f32,
) -> i32 {
    if !is_valid_arena_ptr(arena)
        || !alpha.is_finite()
        || !is_valid_in_slice(u_vec, ROTOR_DIM, arena)
        || !is_valid_in_slice(v_vec, ROTOR_DIM, arena)
        || !is_valid_opt_out_ptr(norm_drift_out, arena)
    {
        return -1;
    }
    let u_slice = core::slice::from_raw_parts(u_vec, ROTOR_DIM);
    let v_slice = core::slice::from_raw_parts(v_vec, ROTOR_DIM);
    if !u_slice.iter().all(|x| x.is_finite()) || !v_slice.iter().all(|x| x.is_finite()) {
        return -1;
    }
    let a = &mut *arena;
    if !a.rotor_v_in.iter().all(|x| x.is_finite()) {
        return -1;
    }
    let mut u_arr = [0.0f32; ROTOR_DIM];
    let mut v_arr = [0.0f32; ROTOR_DIM];
    u_arr.copy_from_slice(u_slice);
    v_arr.copy_from_slice(v_slice);
    let drift = safe_core::step_rank2_so16_cayley_rotor_vectors(a, &u_arr, &v_arr, alpha);
    if !norm_drift_out.is_null() {
        *norm_drift_out = drift;
    }
    0
}

/// Solves the scale-invariant sheaf cavity CSP for docking token side dimension.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// If non-null, `token_side_out` must be aligned, disjoint from `arena`, and point to a writable `f32`.
#[no_mangle]
pub unsafe extern "C" fn robosnail_cavity_csp_solve(
    arena: *mut RoboSnailArena,
    outer_side: f32,
    frame_area: f32,
    token_side_out: *mut f32,
) -> i32 {
    if !is_valid_arena_ptr(arena)
        || !outer_side.is_finite()
        || !frame_area.is_finite()
        || outer_side < 0.0
        || frame_area < 0.0
        || !is_valid_opt_out_ptr(token_side_out, arena)
    {
        return -1;
    }
    let tok_side = safe_core::solve_cavity_csp(&mut *arena, outer_side, frame_area);
    if !token_side_out.is_null() {
        *token_side_out = tok_side;
    }
    0
}

/// Loads contact graph nodes and edges into the arena with strict bounds checking.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// If `num_nodes > 0`, `nodes` must be aligned, disjoint from `arena`, and point to `num_nodes` readable [`RoboContactNode`] structs.
/// If `num_edges > 0`, `edges` must be aligned, disjoint from `arena`, and point to `num_edges` readable [`RoboContactEdge`] structs.
#[no_mangle]
pub unsafe extern "C" fn robosnail_set_contact_graph(
    arena: *mut RoboSnailArena,
    nodes: *const RoboContactNode,
    num_nodes: u32,
    edges: *const RoboContactEdge,
    num_edges: u32,
) -> i32 {
    if !is_valid_arena_ptr(arena)
        || num_nodes as usize > MAX_CONTACT_NODES
        || num_edges as usize > MAX_CONTACT_EDGES
    {
        return -1;
    }
    if num_nodes > 0 && !is_valid_in_slice(nodes, num_nodes as usize, arena) {
        return -1;
    }
    if num_edges > 0 && !is_valid_in_slice(edges, num_edges as usize, arena) {
        return -1;
    }
    let a = &mut *arena;
    if num_nodes > 0 {
        let ns = core::slice::from_raw_parts(nodes, num_nodes as usize);
        a.nodes[..num_nodes as usize].copy_from_slice(ns);
    }
    if num_edges > 0 {
        let es = core::slice::from_raw_parts(edges, num_edges as usize);
        a.edges[..num_edges as usize].copy_from_slice(es);
    }
    a.num_nodes = num_nodes;
    a.num_edges = num_edges;
    a.telemetry.total_contact_nodes = num_nodes;
    a.telemetry.total_contact_edges = num_edges;
    0
}

/// Solves kinematic contact-chain sheaf displacement propagation.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// Output pointers `out_dx` and `out_dy` must be null or aligned & disjoint from `arena`.
#[no_mangle]
pub unsafe extern "C" fn robosnail_solve_contact_sheaf(
    arena: *mut RoboSnailArena,
    ego_id: u32,
    dx: f32,
    dy: f32,
    out_dx: *mut f32,
    out_dy: *mut f32,
) -> i32 {
    if !is_valid_arena_ptr(arena)
        || !dx.is_finite()
        || !dy.is_finite()
        || !is_valid_opt_out_ptr(out_dx, arena)
        || !is_valid_opt_out_ptr(out_dy, arena)
    {
        return -1;
    }
    let (pdx, pdy) = safe_core::propagate_contact_sheaf_displacement(&mut *arena, ego_id, dx, dy);
    if !out_dx.is_null() {
        *out_dx = pdx;
    }
    if !out_dy.is_null() {
        *out_dy = pdy;
    }
    0
}

/// Copies diagnostics telemetry from the arena.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized [`RoboSnailArena`].
/// `out_telemetry` must be aligned, disjoint from `arena`, and point to writable [`DiagnosticsTelemetry`].
#[no_mangle]
pub unsafe extern "C" fn robosnail_get_diagnostics(
    arena: *const RoboSnailArena,
    out_telemetry: *mut DiagnosticsTelemetry,
) -> i32 {
    if !is_valid_arena_ptr(arena)
        || out_telemetry.is_null()
        || !is_valid_opt_out_ptr(out_telemetry, arena)
    {
        return -1;
    }
    *out_telemetry = (*arena).telemetry;
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::boxed::Box;

    fn alloc_arena(w: u32, h: u32) -> Box<RoboSnailArena> {
        let layout = std::alloc::Layout::new::<RoboSnailArena>();
        unsafe {
            let raw = std::alloc::alloc(layout) as *mut RoboSnailArena;
            assert!(!raw.is_null());
            robosnail_arena_init(raw, w, h);
            Box::from_raw(raw)
        }
    }

    #[test]
    fn test_static_arena_size_and_allocation() {
        let size = size_of::<RoboSnailArena>();
        assert_eq!(size, ARENA_SIZE_BYTES);
        assert!(size <= ARENA_MAX_CEILING_BYTES);
        let arena = alloc_arena(64, 64);
        assert_eq!(arena.width, 64);
        assert_eq!(arena.height, 64);
    }

    #[test]
    fn test_beltrami_cable_glare_kernel9_spike_recovery() {
        let mut arena = alloc_arena(64, 64);
        let w = 64;

        let cy = 32.0f32;
        let cx = 32.0f32;
        for y in 0..64 {
            for x in 0..64 {
                let idx = y * w + x;
                let dy = (y as f32 - cy) / 16.0;
                let dx = (x as f32 - cx) / 16.0;
                let dist_sq = dy * dy + dx * dx;
                let glare_intensity = 0.90 * (-0.5 * dist_sq).exp();
                arena.input_frame[idx] = glare_intensity;
                if glare_intensity > 0.15 {
                    arena.glare_mask[idx] = 1;
                }
            }
        }

        for x in 16..48 {
            let idx = 32 * w + x;
            arena.glare_frame[idx] = 1.0;
            arena.input_frame[idx] = 0.15;
        }

        let (recovery, rejection) = arena.process_beltrami_cable_glare_kernel9();
        assert!(
            recovery >= 0.9999,
            "Expected 1.0000 spike recovery, got {recovery}"
        );
        assert!(
            rejection >= 0.95,
            "Expected high glare rejection, got {rejection}"
        );
    }

    #[test]
    fn test_rank2_so16_cayley_rotor_exact_zero_norm_drift() {
        let mut arena = alloc_arena(16, 16);

        arena.rotor_v_in[0] = 0.6;
        arena.rotor_v_in[1] = 0.8;
        arena.rotor_v_in[2..ROTOR_DIM].fill(0.0);

        let drift = arena.step_rank2_so16_cayley_rotor(0, 1, 0.45);
        assert_eq!(drift, 0.0, "Expected exact 0.0 norm drift, got {drift}");
        assert_eq!(arena.telemetry.max_norm_drift, drift);

        let mut u = [0.0f32; ROTOR_DIM];
        let mut v = [0.0f32; ROTOR_DIM];
        u[0] = 1.0;
        u[1] = 0.5;
        v[0] = 0.5;
        v[1] = 1.0;
        v[2] = 0.25;
        let drift_vec = arena.step_rank2_so16_cayley_rotor_vectors(&u, &v, 0.37);
        assert_eq!(
            drift_vec, 0.0,
            "Expected exact 0.0 vector rotor norm drift, got {drift_vec}"
        );
    }

    #[test]
    fn test_scale_invariant_sheaf_cavity_csp() {
        let mut arena = alloc_arena(64, 64);

        let s_tok = arena.solve_cavity_csp(8.0, 48.0);
        assert!(
            (s_tok - 4.0).abs() < 1e-6,
            "Expected s_tok=4.0, got {s_tok}"
        );

        let s_tok2 = arena.solve_cavity_csp(10.0, 64.0);
        assert!(
            (s_tok2 - 6.0).abs() < 1e-6,
            "Expected s_tok=6.0, got {s_tok2}"
        );
    }

    #[test]
    fn test_kinematic_contact_chain_propagation_and_wall_lock() {
        let mut arena = alloc_arena(64, 64);

        arena.num_nodes = 4;
        arena.nodes[0] = RoboContactNode {
            id: 0,
            color: 14,
            x: 10.0,
            y: 10.0,
            is_fixed: 0,
            ..Default::default()
        };
        arena.nodes[1] = RoboContactNode {
            id: 1,
            color: 11,
            x: 11.0,
            y: 10.0,
            is_fixed: 0,
            ..Default::default()
        };
        arena.nodes[2] = RoboContactNode {
            id: 2,
            color: 8,
            x: 12.0,
            y: 10.0,
            is_fixed: 0,
            ..Default::default()
        };
        arena.nodes[3] = RoboContactNode {
            id: 3,
            color: 5,
            x: 13.0,
            y: 10.0,
            is_fixed: 1,
            ..Default::default()
        };

        arena.num_edges = 2;
        arena.edges[0] = RoboContactEdge {
            u: 0,
            v: 1,
            normal_x: 1.0,
            normal_y: 0.0,
            is_active: 1,
            edge_type: EDGE_UNILATERAL,
            ..Default::default()
        };
        arena.edges[1] = RoboContactEdge {
            u: 1,
            v: 2,
            normal_x: 1.0,
            normal_y: 0.0,
            is_active: 1,
            edge_type: EDGE_UNILATERAL,
            ..Default::default()
        };

        let (dx, dy) = arena.propagate_contact_sheaf_displacement(0, 1.0, 0.0);
        assert_eq!((dx, dy), (1.0, 0.0));
        assert_eq!(arena.nodes[2].x, 13.0);

        arena.num_edges = 3;
        arena.edges[2] = RoboContactEdge {
            u: 2,
            v: 3,
            normal_x: 1.0,
            normal_y: 0.0,
            is_active: 1,
            edge_type: EDGE_UNILATERAL,
            ..Default::default()
        };

        let (locked_dx, locked_dy) = arena.propagate_contact_sheaf_displacement(0, 1.0, 0.0);
        assert_eq!((locked_dx, locked_dy), (0.0, 0.0));
    }

    #[test]
    fn test_c_abi_guards_and_transcendental_ulp() {
        let mut arena = alloc_arena(16, 16);
        let ptr: *mut RoboSnailArena = &mut *arena;

        unsafe {
            assert_eq!(
                robosnail_process_cable_glare(
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                robosnail_cayley_rotor_step(ptr, 16, 0, 0.2, core::ptr::null_mut()),
                -1
            );
            assert_eq!(
                robosnail_cayley_rotor_step(ptr, 0, 1, f32::NAN, core::ptr::null_mut()),
                -1
            );
            assert_eq!(
                robosnail_cavity_csp_solve(ptr, -1.0, 4.0, core::ptr::null_mut()),
                -1
            );
            assert_eq!(
                robosnail_solve_contact_sheaf(
                    ptr,
                    0,
                    f32::INFINITY,
                    0.0,
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(robosnail_get_diagnostics(ptr, core::ptr::null_mut()), -1);
            // Overlapping output pointer rejected
            assert_eq!(
                robosnail_cayley_rotor_step(ptr, 0, 1, 0.2, ptr as *mut f32),
                -1
            );
            // Misaligned output pointer rejected
            let mut unaligned = [0u64; 2];
            let mis_f32 = (unaligned.as_mut_ptr() as *mut u8).add(1) as *mut f32;
            assert_eq!(robosnail_cavity_csp_solve(ptr, 8.0, 48.0, mis_f32), -1);
        }

        // Verify < 1 ULP for fast_sqrt / fast_sqrt_f64 / fast_ln across normal & subnormal range
        // (Miri intentionally adds slight random ULP jitter to std `f32::ln`)
        let ln_ulp_tol: i64 = if cfg!(miri) { 8 } else { 1 };
        for &x in &[
            1e-40f32,
            1e-20f32,
            0.25f32,
            1.0f32,
            2.0f32,
            core::f32::consts::PI,
            1e10f32,
        ] {
            let s_hw = fast_sqrt(x);
            let s_sc = fast_sqrt_scalar_f32(x);
            let s_ref = x.sqrt();
            assert!((s_hw.to_bits() as i64 - s_ref.to_bits() as i64).abs() <= 1);
            assert!((s_sc.to_bits() as i64 - s_ref.to_bits() as i64).abs() <= 1);

            let l_est = fast_ln(x);
            let l_ref = x.ln();
            assert!(
                (l_est.to_bits() as i64 - l_ref.to_bits() as i64).abs() <= ln_ulp_tol,
                "fast_ln({x}) = {l_est}, ref = {l_ref}"
            );
        }
        assert!(fast_ln(-1.0).is_nan());
        assert!(fast_ln(0.0).is_infinite() && fast_ln(0.0).is_sign_negative());
        assert!(fast_sqrt(f32::NAN).is_nan());
    }
}
