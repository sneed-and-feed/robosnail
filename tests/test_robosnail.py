"""Unit, native-vs-Python parity, and FFI validation tests for RoboSnail."""

from __future__ import annotations

import os
import numpy as np
import pytest

from robosnail.arena import (
    ARENA_SIZE_BYTES,
    CRoboContactEdge,
    CRoboContactNode,
    EDGE_CONTAINER_NESTING,
    EDGE_UNILATERAL,
    RoboSnailArenaBridge,
)


def _make_cable_glare_scene(w: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    input_frame = np.zeros((w, w), dtype=np.float32)
    glare_mask = np.zeros((w, w), dtype=np.uint8)
    true_cable_mask = np.zeros((w, w), dtype=np.float32)

    cy, cx = w * 0.5, w * 0.5
    yy, xx = np.mgrid[0:w, 0:w]
    dist_sq = ((yy - cy) / 16.0) ** 2 + ((xx - cx) / 16.0) ** 2
    glare_val = 0.90 * np.exp(-0.5 * dist_sq)
    input_frame[:, :] = glare_val.astype(np.float32)
    glare_mask[glare_val > 0.15] = 1

    # 2mm thin cable crossing horizontally through glare peak
    mid = w // 2
    true_cable_mask[mid, w // 4 : (3 * w) // 4] = 1.0
    input_frame[mid, w // 4 : (3 * w) // 4] = 0.15
    return input_frame, glare_mask, true_cable_mask


def test_arena_size_alignment_and_native_requirement():
    """Verify RoboSnailArena exact 731,456 B SRAM residency, 64B alignment, and TRIAD_REQUIRE_NATIVE."""
    bridge = RoboSnailArenaBridge(width=64, height=64)
    if os.environ.get("TRIAD_REQUIRE_NATIVE") == "1":
        assert bridge.is_native, "Native robosnail_rs shared library must be active when TRIAD_REQUIRE_NATIVE=1"
    assert bridge.arena_size == ARENA_SIZE_BYTES
    assert bridge.arena_size <= 2_097_152
    assert bridge.alignment_bytes == 64


def test_beltrami_callosal_shell_2mm_cable_glare_parity():
    """Verify BeltramiCallosalShell 1.0000 spike recovery and native-vs-Python parity."""
    native = RoboSnailArenaBridge(width=64, height=64)
    py_ref = RoboSnailArenaBridge(width=64, height=64, force_python=True)
    input_frame, glare_mask, true_cable_mask = _make_cable_glare_scene(64)

    rec_nat, rej_nat = native.process_cable_glare(input_frame, glare_mask, true_cable_mask)
    rec_py, rej_py = py_ref.process_cable_glare(input_frame, glare_mask, true_cable_mask)

    assert rec_nat >= 0.9999, f"Expected 1.0000 spike recovery, got {rec_nat:.4f}"
    assert rej_nat >= 0.95, f"Expected glare rejection >= 0.95, got {rej_nat:.4f}"
    assert abs(rec_nat - rec_py) < 1e-6, f"Native/Python recovery mismatch: {rec_nat} vs {rec_py}"
    assert abs(rej_nat - rej_py) < 1e-6, f"Native/Python rejection mismatch: {rej_nat} vs {rej_py}"


def test_so16_cayley_rotor_exact_zero_norm_drift_and_vectors():
    """Verify Online Rank-2 so(16) Cayley rotor basis-plane and arbitrary-vector steps."""
    native = RoboSnailArenaBridge(width=64, height=64)
    py_ref = RoboSnailArenaBridge(width=64, height=64, force_python=True)

    v_in = np.zeros(16, dtype=np.float32)
    v_in[0] = 0.6
    v_in[1] = 0.8
    native.set_rotor_input(v_in)
    py_ref.set_rotor_input(v_in)

    drift_nat = native.step_cayley_rotor(u_idx=0, v_idx=1, alpha=0.35)
    drift_py = py_ref.step_cayley_rotor(u_idx=0, v_idx=1, alpha=0.35)
    assert abs(drift_nat) < 1e-6
    assert abs(drift_py) < 1e-6

    u = np.zeros(16, dtype=np.float32)
    v = np.zeros(16, dtype=np.float32)
    u[0], u[1] = 1.0, 0.4
    v[0], v[1], v[2] = 0.4, 1.0, 0.3
    drift_vec_nat = native.step_cayley_rotor_vectors(u, v, alpha=0.42)
    drift_vec_py = py_ref.step_cayley_rotor_vectors(u, v, alpha=0.42)
    assert abs(drift_vec_nat) < 1e-6
    assert abs(drift_vec_py) < 1e-6


def test_scale_invariant_sheaf_cavity_csp_parity():
    """Verify Scale-Invariant Sheaf Cavity CSP native-vs-Python parity."""
    native = RoboSnailArenaBridge(width=64, height=64)
    py_ref = RoboSnailArenaBridge(width=64, height=64, force_python=True)

    for outer_side, frame_area, expected in [(8.0, 48.0, 4.0), (10.0, 64.0, 6.0), (5.0, 25.0, 0.0)]:
        s_nat = native.solve_cavity_csp(outer_side=outer_side, frame_area=frame_area)
        s_py = py_ref.solve_cavity_csp(outer_side=outer_side, frame_area=frame_area)
        assert abs(s_nat - expected) < 1e-5
        assert abs(s_nat - s_py) < 1e-5


def test_kinematic_contact_sheaf_push_nesting_wall_lock_parity():
    """Verify contact sheaf push chain, container nesting, wall lock, and studio UP/DOWN controls."""
    native = RoboSnailArenaBridge(width=64, height=64)
    py_ref = RoboSnailArenaBridge(width=64, height=64, force_python=True)

    nodes = [
        CRoboContactNode(id=0, color=14, x=10.0, y=10.0, is_fixed=0, container_id=-1),
        CRoboContactNode(id=1, color=11, x=11.0, y=10.0, is_fixed=0, container_id=-1),
        CRoboContactNode(id=2, color=8, x=12.0, y=10.0, is_fixed=0, container_id=1),
        CRoboContactNode(id=3, color=5, x=13.0, y=10.0, is_fixed=1, container_id=-1),
    ]
    free_edges = [
        CRoboContactEdge(u=0, v=1, normal_x=1.0, normal_y=0.0, is_active=1, edge_type=EDGE_UNILATERAL),
        CRoboContactEdge(u=1, v=2, normal_x=0.0, normal_y=1.0, is_active=1, edge_type=EDGE_CONTAINER_NESTING),
    ]

    native.set_contact_graph(nodes, free_edges)
    py_ref.set_contact_graph(nodes, free_edges)
    assert native.solve_contact_sheaf(0, 1.0, 0.0) == (1.0, 0.0)
    assert py_ref.solve_contact_sheaf(0, 1.0, 0.0) == (1.0, 0.0)

    locked_edges = free_edges + [
        CRoboContactEdge(u=2, v=3, normal_x=1.0, normal_y=0.0, is_active=1, edge_type=EDGE_UNILATERAL),
    ]
    native.set_contact_graph(nodes, locked_edges)
    py_ref.set_contact_graph(nodes, locked_edges)
    assert native.solve_contact_sheaf(0, 1.0, 0.0) == (0.0, 0.0)
    assert py_ref.solve_contact_sheaf(0, 1.0, 0.0) == (0.0, 0.0)

    telem = native.get_diagnostics()
    assert telem.total_contact_nodes == 4
    assert telem.total_contact_edges == 3

    studio_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "studio",
        "robosnail_portable_studio.html",
    )
    with open(studio_path, "r", encoding="utf-8") as f:
        html = f.read()
    assert 'onclick="actuateEgo(0, 1)">▲ UP</button>' in html
    assert 'onclick="actuateEgo(0, -1)">▼ DOWN</button>' in html


def test_strict_validation_rejects_bad_shapes_and_non_finite():
    """Verify strict Python FFI validation for NaN, Inf, and mismatched shapes."""
    bridge = RoboSnailArenaBridge(width=64, height=64)

    bad_frame = np.zeros((16, 16), dtype=np.float32)
    bad_frame[3, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bridge.process_cable_glare(bad_frame)

    with pytest.raises(ValueError, match="shape"):
        bridge.process_cable_glare(np.zeros((16, 16), dtype=np.float32), glare_mask=np.zeros((8, 8), dtype=np.uint8))

    with pytest.raises(ValueError, match="finite"):
        bridge.step_cayley_rotor(0, 1, float("nan"))

    with pytest.raises(ValueError, match="non-negative"):
        bridge.solve_cavity_csp(-2.0, 1.0)

    with pytest.raises(ValueError, match="finite"):
        bridge.solve_contact_sheaf(0, float("inf"), 0.0)
