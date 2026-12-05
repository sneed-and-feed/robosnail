//! Isolated Quad-SIMD leaf kernels (`AVX2`, `SSE2`, `AArch64 NEON`, `WASM32 SIMD128`,
//! and scalar fallback) for `robosnail_rs`.
//!
//! Every public entry point takes safe Rust values or bounds-validated slices so that
//! [`crate::safe_core`] (`#![forbid(unsafe_code)]`) can invoke hardware-accelerated kernels
//! without any `unsafe` blocks.

use crate::safe_core::beltrami_curl_scalar_range;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[target_feature(enable = "avx2")]
unsafe fn beltrami_curl_rows_avx2(src: &[f32], dst: &mut [f32], w: usize, h: usize) {
    use core::arch::x86_64::*;
    let two = _mm256_set1_ps(2.0);
    let sign_mask = _mm256_set1_ps(f32::from_bits(0x7fff_ffff));
    let ptr = src.as_ptr();

    for y in 1..(h - 1) {
        let out = dst.as_mut_ptr();
        let row_prev = (y - 1) * w;
        let row_cur = y * w;
        let row_next = (y + 1) * w;
        let mut x = 1usize;
        while x + 8 < w {
            let c = _mm256_loadu_ps(ptr.add(row_cur + x));
            let two_c = _mm256_mul_ps(two, c);

            let top = _mm256_loadu_ps(ptr.add(row_prev + x));
            let bot = _mm256_loadu_ps(ptr.add(row_next + x));
            let dyy = _mm256_and_ps(_mm256_sub_ps(_mm256_add_ps(top, bot), two_c), sign_mask);

            let lft = _mm256_loadu_ps(ptr.add(row_cur + x - 1));
            let rgt = _mm256_loadu_ps(ptr.add(row_cur + x + 1));
            let dxx = _mm256_and_ps(_mm256_sub_ps(_mm256_add_ps(lft, rgt), two_c), sign_mask);

            let tl = _mm256_loadu_ps(ptr.add(row_prev + x - 1));
            let br = _mm256_loadu_ps(ptr.add(row_next + x + 1));
            let d1 = _mm256_and_ps(_mm256_sub_ps(_mm256_add_ps(tl, br), two_c), sign_mask);

            let tr = _mm256_loadu_ps(ptr.add(row_prev + x + 1));
            let bl = _mm256_loadu_ps(ptr.add(row_next + x - 1));
            let d2 = _mm256_and_ps(_mm256_sub_ps(_mm256_add_ps(tr, bl), two_c), sign_mask);

            let m = _mm256_max_ps(_mm256_max_ps(dyy, dxx), _mm256_max_ps(d1, d2));
            _mm256_storeu_ps(out.add(row_cur + x), m);
            x += 8;
        }
        if x < w - 1 {
            beltrami_curl_scalar_range(src, dst, w, y, x, w - 1);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
unsafe fn beltrami_curl_rows_sse2(src: &[f32], dst: &mut [f32], w: usize, h: usize) {
    use core::arch::x86_64::*;
    let two = _mm_set1_ps(2.0);
    let sign_mask = _mm_set1_ps(f32::from_bits(0x7fff_ffff));
    let ptr = src.as_ptr();

    for y in 1..(h - 1) {
        let out = dst.as_mut_ptr();
        let row_prev = (y - 1) * w;
        let row_cur = y * w;
        let row_next = (y + 1) * w;
        let mut x = 1usize;
        while x + 4 < w {
            let c = _mm_loadu_ps(ptr.add(row_cur + x));
            let two_c = _mm_mul_ps(two, c);

            let top = _mm_loadu_ps(ptr.add(row_prev + x));
            let bot = _mm_loadu_ps(ptr.add(row_next + x));
            let dyy = _mm_and_ps(_mm_sub_ps(_mm_add_ps(top, bot), two_c), sign_mask);

            let lft = _mm_loadu_ps(ptr.add(row_cur + x - 1));
            let rgt = _mm_loadu_ps(ptr.add(row_cur + x + 1));
            let dxx = _mm_and_ps(_mm_sub_ps(_mm_add_ps(lft, rgt), two_c), sign_mask);

            let tl = _mm_loadu_ps(ptr.add(row_prev + x - 1));
            let br = _mm_loadu_ps(ptr.add(row_next + x + 1));
            let d1 = _mm_and_ps(_mm_sub_ps(_mm_add_ps(tl, br), two_c), sign_mask);

            let tr = _mm_loadu_ps(ptr.add(row_prev + x + 1));
            let bl = _mm_loadu_ps(ptr.add(row_next + x - 1));
            let d2 = _mm_and_ps(_mm_sub_ps(_mm_add_ps(tr, bl), two_c), sign_mask);

            let m = _mm_max_ps(_mm_max_ps(dyy, dxx), _mm_max_ps(d1, d2));
            _mm_storeu_ps(out.add(row_cur + x), m);
            x += 4;
        }
        if x < w - 1 {
            beltrami_curl_scalar_range(src, dst, w, y, x, w - 1);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn beltrami_curl_rows_neon(src: &[f32], dst: &mut [f32], w: usize, h: usize) {
    use core::arch::aarch64::*;
    let two = vdupq_n_f32(2.0);
    let ptr = src.as_ptr();

    for y in 1..(h - 1) {
        let out = dst.as_mut_ptr();
        let row_prev = (y - 1) * w;
        let row_cur = y * w;
        let row_next = (y + 1) * w;
        let mut x = 1usize;
        while x + 4 < w {
            let c = vld1q_f32(ptr.add(row_cur + x));
            let two_c = vmulq_f32(two, c);

            let top = vld1q_f32(ptr.add(row_prev + x));
            let bot = vld1q_f32(ptr.add(row_next + x));
            let dyy = vabsq_f32(vsubq_f32(vaddq_f32(top, bot), two_c));

            let lft = vld1q_f32(ptr.add(row_cur + x - 1));
            let rgt = vld1q_f32(ptr.add(row_cur + x + 1));
            let dxx = vabsq_f32(vsubq_f32(vaddq_f32(lft, rgt), two_c));

            let tl = vld1q_f32(ptr.add(row_prev + x - 1));
            let br = vld1q_f32(ptr.add(row_next + x + 1));
            let d1 = vabsq_f32(vsubq_f32(vaddq_f32(tl, br), two_c));

            let tr = vld1q_f32(ptr.add(row_prev + x + 1));
            let bl = vld1q_f32(ptr.add(row_next + x - 1));
            let d2 = vabsq_f32(vsubq_f32(vaddq_f32(tr, bl), two_c));

            let m = vmaxq_f32(vmaxq_f32(dyy, dxx), vmaxq_f32(d1, d2));
            vst1q_f32(out.add(row_cur + x), m);
            x += 4;
        }
        if x < w - 1 {
            beltrami_curl_scalar_range(src, dst, w, y, x, w - 1);
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
unsafe fn beltrami_curl_rows_wasm128(src: &[f32], dst: &mut [f32], w: usize, h: usize) {
    use core::arch::wasm32::*;
    let two = f32x4_splat(2.0);
    let ptr = src.as_ptr();

    for y in 1..(h - 1) {
        let out = dst.as_mut_ptr();
        let row_prev = (y - 1) * w;
        let row_cur = y * w;
        let row_next = (y + 1) * w;
        let mut x = 1usize;
        while x + 4 < w {
            let c = v128_load(ptr.add(row_cur + x) as *const v128);
            let two_c = f32x4_mul(two, c);

            let top = v128_load(ptr.add(row_prev + x) as *const v128);
            let bot = v128_load(ptr.add(row_next + x) as *const v128);
            let dyy = f32x4_abs(f32x4_sub(f32x4_add(top, bot), two_c));

            let lft = v128_load(ptr.add(row_cur + x - 1) as *const v128);
            let rgt = v128_load(ptr.add(row_cur + x + 1) as *const v128);
            let dxx = f32x4_abs(f32x4_sub(f32x4_add(lft, rgt), two_c));

            let tl = v128_load(ptr.add(row_prev + x - 1) as *const v128);
            let br = v128_load(ptr.add(row_next + x + 1) as *const v128);
            let d1 = f32x4_abs(f32x4_sub(f32x4_add(tl, br), two_c));

            let tr = v128_load(ptr.add(row_prev + x + 1) as *const v128);
            let bl = v128_load(ptr.add(row_next + x - 1) as *const v128);
            let d2 = f32x4_abs(f32x4_sub(f32x4_add(tr, bl), two_c));

            let m = f32x4_max(f32x4_max(dyy, dxx), f32x4_max(d1, d2));
            v128_store(out.add(row_cur + x) as *mut v128, m);
            x += 4;
        }
        if x < w - 1 {
            beltrami_curl_scalar_range(src, dst, w, y, x, w - 1);
        }
    }
}

/// Bounds-validated Quad-SIMD 9-tap Beltrami exterior-curl stencil across all interior rows.
pub fn beltrami_curl_rows_simd(src: &[f32], dst: &mut [f32], w: usize, h: usize) {
    let Some(total) = w.checked_mul(h) else {
        return;
    };
    if w < 3 || h < 3 || src.len() < total || dst.len() < total {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        beltrami_curl_rows_avx2(src, dst, w, h);
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    unsafe {
        beltrami_curl_rows_sse2(src, dst, w, h);
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        beltrami_curl_rows_neon(src, dst, w, h);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        beltrami_curl_rows_wasm128(src, dst, w, h);
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        for y in 1..(h - 1) {
            beltrami_curl_scalar_range(src, dst, w, y, 1, w - 1);
        }
    }
}

/// Hardware-accelerated `f32` square root with scalar fallback (`< 1 ULP`).
#[inline(always)]
pub fn fast_sqrt(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::safe_core::fast_sqrt_scalar_f32(x)
    }
}

/// Hardware-accelerated `f64` square root with scalar fallback (`< 1 ULP`).
#[inline(always)]
pub fn fast_sqrt_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        crate::safe_core::fast_sqrt_scalar_f64(x)
    }
}
