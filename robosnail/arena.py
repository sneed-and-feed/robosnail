"""64-byte aligned C-ABI ctypes bridge to robosnail_rs (#![no_std] Rust Quad-SIMD arena kernel)."""

from __future__ import annotations

import ctypes
import math
import os
import platform
from pathlib import Path
from typing import Optional, Sequence, Tuple
import numpy as np

GRID_SIZE = 128
ROTOR_DIM = 16
MAX_CONTACT_NODES = 64
MAX_CONTACT_EDGES = 128
ARENA_SIZE_BYTES = 731_456
ARENA_MAX_CEILING_BYTES = 2_097_152

EDGE_UNILATERAL = 0
EDGE_CONTAINER_NESTING = 1
EDGE_PEG_DOCKING = 2


class CRoboContactNode(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("color", ctypes.c_uint32),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("theta", ctypes.c_float),
        ("vx", ctypes.c_float),
        ("vy", ctypes.c_float),
        ("omega", ctypes.c_float),
        ("mass", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("is_fixed", ctypes.c_uint32),
        ("container_id", ctypes.c_int32),
    ]


class CRoboContactEdge(ctypes.Structure):
    _fields_ = [
        ("u", ctypes.c_uint32),
        ("v", ctypes.c_uint32),
        ("normal_x", ctypes.c_float),
        ("normal_y", ctypes.c_float),
        ("contact_distance", ctypes.c_float),
        ("is_active", ctypes.c_uint32),
        ("edge_type", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class CDiagnosticsTelemetry(ctypes.Structure):
    _fields_ = [
        ("cable_spike_recovery_rate", ctypes.c_float),
        ("glare_rejection_rate", ctypes.c_float),
        ("max_norm_drift", ctypes.c_float),
        ("total_contact_nodes", ctypes.c_uint32),
        ("total_contact_edges", ctypes.c_uint32),
        ("cavity_csp_solved_count", ctypes.c_uint32),
        ("kinematic_chain_depth", ctypes.c_uint32),
        ("execution_cycles", ctypes.c_uint32),
    ]


def _find_rust_library() -> Optional[str]:
    """Find compiled robosnail_rs shared library."""
    env_lib = os.environ.get("ROBOSNAIL_LIB")
    if env_lib and os.path.isfile(env_lib):
        return str(Path(env_lib).resolve())

    system = platform.system()
    if system == "Windows":
        lib_name = "robosnail_rs.dll"
    elif system == "Darwin":
        lib_name = "librobosnail_rs.dylib"
    else:
        lib_name = "librobosnail_rs.so"

    current_dir = Path(__file__).resolve().parent
    repo_root = current_dir.parent

    candidate_paths = [
        repo_root / "target" / "release" / lib_name,
        repo_root / "rust" / "robosnail_rs" / "target" / "release" / lib_name,
        current_dir / lib_name,
        repo_root / "target" / "debug" / lib_name,
        repo_root / "rust" / "robosnail_rs" / "target" / "debug" / lib_name,
    ]

    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        tdir = Path(cargo_target)
        candidate_paths.insert(0, tdir / "release" / lib_name)
        candidate_paths.append(tdir / "debug" / lib_name)

    for p in candidate_paths:
        if p.is_file():
            return str(p.resolve())

    return None


def _load_library() -> Tuple[Optional[str], Optional[ctypes.CDLL]]:
    lib_path = _find_rust_library()
    if not lib_path:
        return None, None
    try:
        lib = ctypes.CDLL(lib_path)
        lib.robosnail_arena_size_bytes.argtypes = []
        lib.robosnail_arena_size_bytes.restype = ctypes.c_size_t

        lib.robosnail_arena_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
        lib.robosnail_arena_init.restype = None

        lib.robosnail_load_glare_frame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.robosnail_load_glare_frame.restype = ctypes.c_int32

        lib.robosnail_process_cable_glare.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.robosnail_process_cable_glare.restype = ctypes.c_int32

        lib.robosnail_set_rotor_input.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.robosnail_set_rotor_input.restype = ctypes.c_int32

        lib.robosnail_cayley_rotor_step.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.robosnail_cayley_rotor_step.restype = ctypes.c_int32

        lib.robosnail_cayley_rotor_step_vectors.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.robosnail_cayley_rotor_step_vectors.restype = ctypes.c_int32

        lib.robosnail_cavity_csp_solve.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.robosnail_cavity_csp_solve.restype = ctypes.c_int32

        lib.robosnail_set_contact_graph.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CRoboContactNode),
            ctypes.c_uint32,
            ctypes.POINTER(CRoboContactEdge),
            ctypes.c_uint32,
        ]
        lib.robosnail_set_contact_graph.restype = ctypes.c_int32

        lib.robosnail_solve_contact_sheaf.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.robosnail_solve_contact_sheaf.restype = ctypes.c_int32

        lib.robosnail_get_diagnostics.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(CDiagnosticsTelemetry),
        ]
        lib.robosnail_get_diagnostics.restype = ctypes.c_int32
        return lib_path, lib
    except Exception:
        return None, None


_LIB_PATH, _LIB = _load_library()


def _validate_finite_scalar(name: str, val: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


class RoboSnailArenaBridge:
    """64-byte aligned Python bridge to the allocation-free `#![no_std]` Rust `RoboSnailArena`."""

    def __init__(
        self,
        width: int = 64,
        height: int = 64,
        *,
        force_python: bool = False,
    ) -> None:
        if not (1 <= width <= GRID_SIZE and 1 <= height <= GRID_SIZE):
            raise ValueError(f"width and height must be in [1, {GRID_SIZE}], got ({width}, {height})")

        require_native = os.environ.get("TRIAD_REQUIRE_NATIVE", "0") == "1"
        if require_native and not force_python and _LIB is None:
            raise RuntimeError(
                "TRIAD_REQUIRE_NATIVE=1 is set, but compiled robosnail_rs shared library was not found. "
                "Build it with `cargo build --release --manifest-path rust/robosnail_rs/Cargo.toml`."
            )

        self.width = int(width)
        self.height = int(height)
        self.is_native = (_LIB is not None) and (not force_python)

        # Pure-Python fallback state
        self._py_rotor_v_in = np.zeros(ROTOR_DIM, dtype=np.float32)
        self._py_nodes: list[CRoboContactNode] = []
        self._py_edges: list[CRoboContactEdge] = []
        self._py_telemetry = CDiagnosticsTelemetry()

        if self.is_native and _LIB is not None:
            self.arena_size = int(_LIB.robosnail_arena_size_bytes())
            if self.arena_size != ARENA_SIZE_BYTES or self.arena_size > ARENA_MAX_CEILING_BYTES:
                raise RuntimeError(
                    f"Unexpected RoboSnailArena size {self.arena_size} (expected {ARENA_SIZE_BYTES})"
                )
            # Allocate raw buffer with 64-byte alignment slack
            self._raw_buf = (ctypes.c_uint8 * (self.arena_size + 64))()
            raw_addr = ctypes.addressof(self._raw_buf)
            aligned_addr = (raw_addr + 63) & ~63
            assert aligned_addr % 64 == 0
            self._ptr = ctypes.c_void_p(aligned_addr)
            _LIB.robosnail_arena_init(self._ptr, self.width, self.height)
        else:
            self.arena_size = ARENA_SIZE_BYTES
            self._raw_buf = None
            self._ptr = ctypes.c_void_p(0)

    @property
    def alignment_bytes(self) -> int:
        if self.is_native and self._ptr.value is not None:
            return 64 if (self._ptr.value % 64 == 0) else 0
        return 64

    def set_rotor_input(self, v_in: np.ndarray) -> None:
        """Sets the 16-element finite input state vector for the Rank-2 so(16) Cayley rotor."""
        arr = np.ascontiguousarray(v_in, dtype=np.float32)
        if arr.shape != (ROTOR_DIM,):
            raise ValueError(f"v_in must have shape ({ROTOR_DIM},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("v_in must contain only finite values")
        self._py_rotor_v_in = arr.copy()
        if self.is_native and _LIB is not None:
            rc = _LIB.robosnail_set_rotor_input(
                self._ptr,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"robosnail_set_rotor_input failed with code {rc}")

    def set_contact_graph(
        self,
        nodes: Sequence[CRoboContactNode],
        edges: Sequence[CRoboContactEdge],
    ) -> None:
        """Loads kinematic contact-graph nodes and edges into the arena."""
        if len(nodes) > MAX_CONTACT_NODES:
            raise ValueError(f"Too many contact nodes: {len(nodes)} > {MAX_CONTACT_NODES}")
        if len(edges) > MAX_CONTACT_EDGES:
            raise ValueError(f"Too many contact edges: {len(edges)} > {MAX_CONTACT_EDGES}")

        self._py_nodes = [
            CRoboContactNode(
                id=n.id,
                color=n.color,
                x=n.x,
                y=n.y,
                theta=n.theta,
                vx=n.vx,
                vy=n.vy,
                omega=n.omega,
                mass=n.mass,
                radius=n.radius,
                is_fixed=n.is_fixed,
                container_id=n.container_id,
            )
            for n in nodes
        ]
        self._py_edges = [
            CRoboContactEdge(
                u=e.u,
                v=e.v,
                normal_x=e.normal_x,
                normal_y=e.normal_y,
                contact_distance=e.contact_distance,
                is_active=e.is_active,
                edge_type=e.edge_type,
                _pad=e._pad,
            )
            for e in edges
        ]

        if self.is_native and _LIB is not None:
            n_arr = (CRoboContactNode * max(1, len(nodes)))(*nodes) if nodes else None
            e_arr = (CRoboContactEdge * max(1, len(edges)))(*edges) if edges else None
            rc = _LIB.robosnail_set_contact_graph(
                self._ptr,
                n_arr,
                len(nodes),
                e_arr,
                len(edges),
            )
            if rc != 0:
                raise RuntimeError(f"robosnail_set_contact_graph failed with code {rc}")

    def process_cable_glare(
        self,
        input_frame: np.ndarray,
        glare_mask: Optional[np.ndarray] = None,
        true_cable_mask: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """
        Processes 2D image through BeltramiCallosalShell 9-tap exterior-curl filter.
        Returns `(cable_spike_recovery_rate, glare_rejection_rate)`.
        """
        frame = np.ascontiguousarray(input_frame, dtype=np.float32)
        if frame.ndim != 2:
            raise ValueError(f"input_frame must be 2D, got shape {frame.shape}")
        h, w = frame.shape
        if not (1 <= w <= GRID_SIZE and 1 <= h <= GRID_SIZE):
            raise ValueError(f"input_frame dimensions ({h}, {w}) out of bounds (max {GRID_SIZE}x{GRID_SIZE})")
        if not np.all(np.isfinite(frame)):
            raise ValueError("input_frame must contain only finite values")

        gm_arr: Optional[np.ndarray] = None
        if glare_mask is not None:
            gm_arr = np.ascontiguousarray(glare_mask, dtype=np.uint8)
            if gm_arr.shape != (h, w):
                raise ValueError(f"glare_mask shape {gm_arr.shape} != input_frame shape {(h, w)}")

        cm_arr: Optional[np.ndarray] = None
        if true_cable_mask is not None:
            cm_arr = np.ascontiguousarray(true_cable_mask, dtype=np.float32)
            if cm_arr.shape != (h, w):
                raise ValueError(f"true_cable_mask shape {cm_arr.shape} != input_frame shape {(h, w)}")
            if not np.all(np.isfinite(cm_arr)):
                raise ValueError("true_cable_mask must contain only finite values")

        if self.is_native and _LIB is not None:
            rc_load = _LIB.robosnail_load_glare_frame(
                self._ptr,
                frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                gm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if gm_arr is not None else None,
                cm_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if cm_arr is not None else None,
                w,
                h,
            )
            if rc_load != 0:
                raise RuntimeError(f"robosnail_load_glare_frame failed with code {rc_load}")

            rec_val = ctypes.c_float(0.0)
            rej_val = ctypes.c_float(0.0)
            rc = _LIB.robosnail_process_cable_glare(
                self._ptr,
                ctypes.byref(rec_val),
                ctypes.byref(rej_val),
            )
            if rc != 0:
                raise RuntimeError(f"robosnail_process_cable_glare failed with code {rc}")
            return float(rec_val.value), float(rej_val.value)

        # Pure-Python 9-tap exterior-curl reference matching Rust interior stencil
        if h < 3 or w < 3:
            return 1.0, 1.0
        center = frame[1:-1, 1:-1]
        dyy = np.abs(frame[:-2, 1:-1] + frame[2:, 1:-1] - 2.0 * center)
        dxx = np.abs(frame[1:-1, :-2] + frame[1:-1, 2:] - 2.0 * center)
        d1 = np.abs(frame[:-2, :-2] + frame[2:, 2:] - 2.0 * center)
        d2 = np.abs(frame[:-2, 2:] + frame[2:, :-2] - 2.0 * center)
        curl = np.maximum(np.maximum(dyy, dxx), np.maximum(d1, d2))
        spikes = curl > 0.25

        true_cb = (
            cm_arr[1:-1, 1:-1] > 0.5
            if cm_arr is not None
            else np.zeros_like(spikes, dtype=bool)
        )
        glare = (
            gm_arr[1:-1, 1:-1] != 0
            if gm_arr is not None
            else np.zeros_like(spikes, dtype=bool)
        )

        rec = float(np.sum(spikes & true_cb) / np.sum(true_cb)) if np.any(true_cb) else 1.0
        rej = float(np.sum((~spikes) & glare) / np.sum(glare)) if np.any(glare) else 1.0
        self._py_telemetry.cable_spike_recovery_rate = rec
        self._py_telemetry.glare_rejection_rate = rej
        return rec, rej

    def step_cayley_rotor(self, u_idx: int, v_idx: int, alpha: float) -> float:
        """Executes online Rank-2 so(16) Cayley rotor step and returns exact radial norm drift."""
        if not (0 <= u_idx < ROTOR_DIM and 0 <= v_idx < ROTOR_DIM):
            raise ValueError(f"u_idx and v_idx must be in [0, {ROTOR_DIM - 1}], got ({u_idx}, {v_idx})")
        alpha_f = _validate_finite_scalar("alpha", alpha)

        if self.is_native and _LIB is not None:
            drift = ctypes.c_float(0.0)
            rc = _LIB.robosnail_cayley_rotor_step(
                self._ptr,
                ctypes.c_uint32(u_idx),
                ctypes.c_uint32(v_idx),
                ctypes.c_float(alpha_f),
                ctypes.byref(drift),
            )
            if rc != 0:
                raise RuntimeError(f"robosnail_cayley_rotor_step failed with code {rc}")
            return float(drift.value)

        # Pure-Python reference
        v_in = self._py_rotor_v_in.astype(np.float64)
        v_out = v_in.copy()
        if u_idx != v_idx:
            denom = 1.0 + alpha_f * alpha_f
            c1 = (1.0 - alpha_f * alpha_f) / denom
            c2 = (2.0 * alpha_f) / denom
            v_out[u_idx] = c1 * v_in[u_idx] + c2 * v_in[v_idx]
            v_out[v_idx] = -c2 * v_in[u_idx] + c1 * v_in[v_idx]
        drift_val = float(abs(np.linalg.norm(v_out) - np.linalg.norm(v_in)))
        self._py_telemetry.max_norm_drift = drift_val
        return drift_val

    def step_cayley_rotor_vectors(
        self,
        u_vec: np.ndarray,
        v_vec: np.ndarray,
        alpha: float,
    ) -> float:
        """Executes online Rank-2 so(16) Cayley rotor step from arbitrary vectors u_vec, v_vec."""
        u_arr = np.ascontiguousarray(u_vec, dtype=np.float32)
        v_arr = np.ascontiguousarray(v_vec, dtype=np.float32)
        if u_arr.shape != (ROTOR_DIM,) or v_arr.shape != (ROTOR_DIM,):
            raise ValueError(f"u_vec and v_vec must have shape ({ROTOR_DIM},)")
        if not (np.all(np.isfinite(u_arr)) and np.all(np.isfinite(v_arr))):
            raise ValueError("u_vec and v_vec must contain only finite values")
        alpha_f = _validate_finite_scalar("alpha", alpha)

        if self.is_native and _LIB is not None:
            drift = ctypes.c_float(0.0)
            rc = _LIB.robosnail_cayley_rotor_step_vectors(
                self._ptr,
                u_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_float(alpha_f),
                ctypes.byref(drift),
            )
            if rc != 0:
                raise RuntimeError(f"robosnail_cayley_rotor_step_vectors failed with code {rc}")
            return float(drift.value)

        u64 = u_arr.astype(np.float64)
        v64 = v_arr.astype(np.float64)
        nu = float(np.linalg.norm(u64))
        if nu <= 1e-12:
            return 0.0
        u_hat = u64 / nu
        v_ortho = v64 - float(np.dot(u_hat, v64)) * u_hat
        nv = float(np.linalg.norm(v_ortho))
        if nv <= 1e-12:
            return 0.0
        v_hat = v_ortho / nv
        denom = 1.0 + alpha_f * alpha_f
        d_m1 = (-2.0 * alpha_f * alpha_f) / denom
        off = (2.0 * alpha_f) / denom
        x = self._py_rotor_v_in.astype(np.float64)
        iu = float(np.dot(x, u_hat))
        iv = float(np.dot(x, v_hat))
        y = x + (d_m1 * iu + off * iv) * u_hat + (-off * iu + d_m1 * iv) * v_hat
        drift_val = float(abs(np.linalg.norm(y) - np.linalg.norm(x)))
        self._py_telemetry.max_norm_drift = drift_val
        return drift_val

    def solve_cavity_csp(self, outer_side: float, frame_area: float) -> float:
        """Solves Scale-Invariant Sheaf Cavity CSP: S_tok = sqrt(max(0, S_ref^2 - A_ref))."""
        s_ref = _validate_finite_scalar("outer_side", outer_side)
        a_ref = _validate_finite_scalar("frame_area", frame_area)
        if s_ref < 0.0 or a_ref < 0.0:
            raise ValueError("outer_side and frame_area must be non-negative")

        if self.is_native and _LIB is not None:
            s_tok = ctypes.c_float(0.0)
            rc = _LIB.robosnail_cavity_csp_solve(
                self._ptr,
                ctypes.c_float(s_ref),
                ctypes.c_float(a_ref),
                ctypes.byref(s_tok),
            )
            if rc != 0:
                raise RuntimeError(f"robosnail_cavity_csp_solve failed with code {rc}")
            return float(s_tok.value)

        cavity_area = (s_ref * s_ref) - a_ref
        return float(math.sqrt(max(0.0, cavity_area)))

    def solve_contact_sheaf(self, ego_id: int, dx: float, dy: float) -> Tuple[float, float]:
        """Propagates displacement `(dx, dy)` across the kinematic contact-chain sheaf."""
        if ego_id < 0:
            raise ValueError(f"ego_id must be non-negative, got {ego_id}")
        dx_f = _validate_finite_scalar("dx", dx)
        dy_f = _validate_finite_scalar("dy", dy)

        if self.is_native and _LIB is not None:
            pdx = ctypes.c_float(0.0)
            pdy = ctypes.c_float(0.0)
            rc = _LIB.robosnail_solve_contact_sheaf(
                self._ptr,
                ctypes.c_uint32(ego_id),
                ctypes.c_float(dx_f),
                ctypes.c_float(dy_f),
                ctypes.byref(pdx),
                ctypes.byref(pdy),
            )
            if rc != 0:
                raise RuntimeError(f"robosnail_solve_contact_sheaf failed with code {rc}")
            return float(pdx.value), float(pdy.value)

        # Pure-Python reference matching Rust BFS contact-chain coboundary propagation
        if not self._py_nodes:
            return dx_f, dy_f

        id_to_idx = {n.id: i for i, n in enumerate(self._py_nodes)}
        if ego_id not in id_to_idx:
            return 0.0, 0.0

        visited = {id_to_idx[ego_id]}
        queue = [id_to_idx[ego_id]]
        head = 0
        hit_wall = False

        while head < len(queue):
            cur_idx = queue[head]
            head += 1
            cur_node = self._py_nodes[cur_idx]
            if cur_node.is_fixed != 0:
                hit_wall = True
                break
            for edge in self._py_edges:
                if edge.is_active != 0 and edge.u == cur_node.id:
                    dot = edge.normal_x * dx_f + edge.normal_y * dy_f
                    if dot > 0.0 or edge.edge_type == EDGE_CONTAINER_NESTING:
                        v_idx = id_to_idx.get(edge.v)
                        if v_idx is not None and v_idx not in visited:
                            visited.add(v_idx)
                            queue.append(v_idx)

        if hit_wall:
            for idx in queue:
                self._py_nodes[idx].vx = 0.0
                self._py_nodes[idx].vy = 0.0
            return 0.0, 0.0

        for idx in queue:
            self._py_nodes[idx].vx = dx_f
            self._py_nodes[idx].vy = dy_f
            self._py_nodes[idx].x += dx_f
            self._py_nodes[idx].y += dy_f
        return dx_f, dy_f

    def get_diagnostics(self) -> CDiagnosticsTelemetry:
        """Returns the current 32-byte `DiagnosticsTelemetry` snapshot."""
        if self.is_native and _LIB is not None:
            telem = CDiagnosticsTelemetry()
            rc = _LIB.robosnail_get_diagnostics(self._ptr, ctypes.byref(telem))
            if rc != 0:
                raise RuntimeError(f"robosnail_get_diagnostics failed with code {rc}")
            return telem
        return self._py_telemetry
