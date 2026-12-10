#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mesh_generator.py (v2.0 — High-Precision Industrial CAD Mesh Generator)
High-detail procedural industrial CAD mesh generator (binary STL) using pure NumPy.

Generates realistic multi-part robot arm links with CNC-machined truss pockets,
sculpted octagonal/tapered booms, finned harmonic-drive joint housings with
socket-head cap screws & connector bulkheads, micro-conduit cable dress packs,
ISO-9409 tool flanges, aerospace central X-hub & faceted dual-arm torso monocoque,
KUKA/ABB-class 6-DOF assembly carrier robot, bayonet quick-change couplers,
machined calibration payloads, and T-slot aluminum staging workstation into
`mujoco_sim/topo_assets/meshes/`.

All primary link lengths, joint axes, mounting interfaces, and outer envelopes
are strictly preserved from v1.0 for drop-in compatibility.
"""

import math
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MESH_VERSION = "v2.0"


def get_mesh_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "meshes")


# ============================================================================
# Low-level Vectorized Triangle Mesh Primitives & Transforms
# ============================================================================
def _empty_tris() -> np.ndarray:
    return np.zeros((0, 3, 3), dtype=np.float32)


def combine_meshes(parts: Sequence[np.ndarray]) -> np.ndarray:
    valid = [p for p in parts if p is not None and len(p) > 0]
    if not valid:
        return _empty_tris()
    return np.concatenate(valid, axis=0).astype(np.float32, copy=False)


def translate(tris: np.ndarray, xyz: Sequence[float]) -> np.ndarray:
    if len(tris) == 0:
        return tris
    return tris + np.asarray(xyz, dtype=np.float32).reshape(1, 1, 3)


def scale_mesh(tris: np.ndarray, sxyz: Sequence[float]) -> np.ndarray:
    if len(tris) == 0:
        return tris
    return tris * np.asarray(sxyz, dtype=np.float32).reshape(1, 1, 3)


def rotate_axis(tris: np.ndarray, axis: str, angle_rad: float) -> np.ndarray:
    if len(tris) == 0 or abs(angle_rad) < 1e-12:
        return tris
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    if axis == "x":
        R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    elif axis == "y":
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    else:
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    return np.einsum("ij,nkj->nki", R, tris)


def mirror_axis(tris: np.ndarray, axis_idx: int) -> np.ndarray:
    out = tris.copy()
    out[:, :, axis_idx] *= -1.0
    # Flip winding to preserve outward normals
    out = out[:, [0, 2, 1], :]
    return out


def save_binary_stl(filepath: str, tris: np.ndarray) -> None:
    """Writes (N, 3, 3) float32 triangle array to a standard binary STL file."""
    tris = np.asarray(tris, dtype=np.float32)
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    mask = norms[:, 0] > 1e-12
    tris = tris[mask]
    normals = normals[mask] / norms[mask]
    n = tris.shape[0]

    rec_dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    buf = np.zeros(n, dtype=rec_dtype)
    buf["normal"] = normals
    buf["v0"] = tris[:, 0, :]
    buf["v1"] = tris[:, 1, :]
    buf["v2"] = tris[:, 2, :]
    buf["attr"] = 0

    header = f"RDL Industrial CAD Mesh {MESH_VERSION}".encode("ascii").ljust(80, b"\x00")[:80]
    with open(filepath, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n))
        buf.tofile(f)


# ============================================================================
# Parametric Industrial CAD Solid Builders
# ============================================================================
def revolved_solid(rz_profile: Sequence[Tuple[float, float]], n_seg: int = 44,
                   cap_bottom: bool = True, cap_top: bool = True) -> np.ndarray:
    """
    Revolves a polyline of (radius, z) points around the +Z axis.
    Profile should progress monotonically from bottom to top (z increasing) for outward normals.
    """
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca = np.cos(angles)
    sa = np.sin(angles)
    ca_next = np.roll(ca, -1)
    sa_next = np.roll(sa, -1)

    tris_list = []
    for k in range(len(rz_profile) - 1):
        r0, z0 = rz_profile[k]
        r1, z1 = rz_profile[k + 1]
        if abs(r1 - r0) < 1e-9 and abs(z1 - z0) < 1e-9:
            continue
        p00 = np.stack([r0 * ca, r0 * sa, np.full(n_seg, z0)], axis=-1)
        p10 = np.stack([r0 * ca_next, r0 * sa_next, np.full(n_seg, z0)], axis=-1)
        p01 = np.stack([r1 * ca, r1 * sa, np.full(n_seg, z1)], axis=-1)
        p11 = np.stack([r1 * ca_next, r1 * sa_next, np.full(n_seg, z1)], axis=-1)
        if r0 > 1e-7:
            tris_list.append(np.stack([p00, p10, p11], axis=1))
        if r1 > 1e-7:
            tris_list.append(np.stack([p00, p11, p01], axis=1))

    if cap_bottom and rz_profile[0][0] > 1e-7:
        r0, z0 = rz_profile[0]
        c_pt = np.broadcast_to(np.array([0.0, 0.0, z0]), (n_seg, 3))
        p0 = np.stack([r0 * ca, r0 * sa, np.full(n_seg, z0)], axis=-1)
        p1 = np.stack([r0 * ca_next, r0 * sa_next, np.full(n_seg, z0)], axis=-1)
        tris_list.append(np.stack([c_pt, p1, p0], axis=1))

    if cap_top and rz_profile[-1][0] > 1e-7:
        r1, z1 = rz_profile[-1]
        c_pt = np.broadcast_to(np.array([0.0, 0.0, z1]), (n_seg, 3))
        p0 = np.stack([r1 * ca, r1 * sa, np.full(n_seg, z1)], axis=-1)
        p1 = np.stack([r1 * ca_next, r1 * sa_next, np.full(n_seg, z1)], axis=-1)
        tris_list.append(np.stack([c_pt, p0, p1], axis=1))

    return combine_meshes(tris_list)


def rounded_rect_ring(hx: float, hy: float, r_corner: float, n_corner: int = 5,
                      cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """Returns (M, 2) CCW 2D coordinates of a rounded rectangle centered at (cx, cy)."""
    r = min(r_corner, hx * 0.95, hy * 0.95)
    pts = []
    corners = [
        (hx - r, hy - r, 0.0, 0.5 * math.pi),
        (-hx + r, hy - r, 0.5 * math.pi, math.pi),
        (-hx + r, -hy + r, math.pi, 1.5 * math.pi),
        (hx - r, -hy + r, 1.5 * math.pi, 2.0 * math.pi),
    ]
    for ox, oy, a0, a1 in corners:
        for i in range(n_corner):
            a = a0 + (a1 - a0) * (i / float(max(1, n_corner - 1)))
            pts.append((cx + ox + r * math.cos(a), cy + oy + r * math.sin(a)))
    return np.asarray(pts, dtype=np.float32)


def chamfered_octagon_ring(hx: float, hy: float, cham_frac: float = 0.34,
                           n_per_corner: int = 3, cx: float = 0.0, cy: float = 0.0) -> np.ndarray:
    """
    Returns (M, 2) CCW 2D coordinates of a crisp CNC-machined chamfered-octagon cross-section
    with subtle corner fillets. Produces sharp aerospace specular edges along booms & housings.
    """
    ch_x = hx * cham_frac
    ch_y = hy * cham_frac
    base_verts = [
        (hx, hy - ch_y),
        (hx - ch_x, hy),
        (-hx + ch_x, hy),
        (-hx, hy - ch_y),
        (-hx, -hy + ch_y),
        (-hx + ch_x, -hy),
        (hx - ch_x, -hy),
        (hx, -hy + ch_y),
    ]
    if n_per_corner <= 1:
        return np.asarray([(cx + x, cy + y) for x, y in base_verts], dtype=np.float32)

    pts = []
    m = len(base_verts)
    for idx in range(m):
        p_prev = np.array(base_verts[(idx - 1) % m], dtype=np.float64)
        p_cur = np.array(base_verts[idx], dtype=np.float64)
        p_next = np.array(base_verts[(idx + 1) % m], dtype=np.float64)
        v1 = p_prev - p_cur
        v2 = p_next - p_cur
        l1 = np.linalg.norm(v1)
        l2 = np.linalg.norm(v2)
        d = min(l1, l2) * 0.16
        a = p_cur + (v1 / max(l1, 1e-9)) * d
        b = p_cur + (v2 / max(l2, 1e-9)) * d
        for j in range(n_per_corner):
            t = j / float(n_per_corner - 1)
            # Quadratic Bezier corner fillet
            q = ((1 - t) ** 2) * a + 2 * (1 - t) * t * p_cur + (t ** 2) * b
            pts.append((cx + float(q[0]), cy + float(q[1])))
    return np.asarray(pts, dtype=np.float32)


def loft_rings_z(rings_xy: Sequence[np.ndarray], z_vals: Sequence[float],
                 cap_bottom: bool = True, cap_top: bool = True) -> np.ndarray:
    """Lofts a closed manifold solid through matching-length 2D CCW rings along Z."""
    n_pts = rings_xy[0].shape[0]
    tris_list = []
    for k in range(len(rings_xy) - 1):
        r0 = rings_xy[k]
        r1 = rings_xy[k + 1]
        z0 = z_vals[k]
        z1 = z_vals[k + 1]
        p00 = np.column_stack([r0, np.full(n_pts, z0)])
        p10 = np.roll(p00, -1, axis=0)
        p01 = np.column_stack([r1, np.full(n_pts, z1)])
        p11 = np.roll(p01, -1, axis=0)
        tris_list.append(np.stack([p00, p10, p11], axis=1))
        tris_list.append(np.stack([p00, p11, p01], axis=1))

    if cap_bottom:
        r0 = rings_xy[0]
        z0 = z_vals[0]
        c0 = np.array([float(np.mean(r0[:, 0])), float(np.mean(r0[:, 1])), z0], dtype=np.float32)
        p0 = np.column_stack([r0, np.full(n_pts, z0)])
        p1 = np.roll(p0, -1, axis=0)
        c_arr = np.broadcast_to(c0, (n_pts, 3))
        tris_list.append(np.stack([c_arr, p1, p0], axis=1))

    if cap_top:
        r1 = rings_xy[-1]
        z1 = z_vals[-1]
        c1 = np.array([float(np.mean(r1[:, 0])), float(np.mean(r1[:, 1])), z1], dtype=np.float32)
        p0 = np.column_stack([r1, np.full(n_pts, z1)])
        p1 = np.roll(p0, -1, axis=0)
        c_arr = np.broadcast_to(c1, (n_pts, 3))
        tris_list.append(np.stack([c_arr, p0, p1], axis=1))

    return combine_meshes(tris_list)


def chamfered_box(sx: float, sy: float, sz: float, bevel: float = 0.005,
                  center: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Creates a clean industrial machined block with beveled edges and corners."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    b = min(bevel, hx * 0.35, hy * 0.35, hz * 0.35)
    r_in = rounded_rect_ring(hx - b, hy - b, max(b * 0.7, 1e-4), n_corner=4)
    r_out = rounded_rect_ring(hx, hy, max(b * 1.4, 1e-4), n_corner=4)
    mesh = loft_rings_z([r_in, r_out, r_out, r_in], [-hz, -hz + b, hz - b, hz])
    return translate(mesh, center)


def cylinder_z(radius: float, z0: float, z1: float, bevel: float = 0.002, n_seg: int = 40) -> np.ndarray:
    b = min(bevel, abs(z1 - z0) * 0.25, radius * 0.25)
    if b > 1e-5:
        prof = [
            (radius - b, z0),
            (radius, z0 + b),
            (radius, z1 - b),
            (radius - b, z1),
        ]
    else:
        prof = [(radius, z0), (radius, z1)]
    return revolved_solid(prof, n_seg=n_seg)


def hex_bolt_circle(circle_r: float, n_bolts: int, bolt_r: float, z0: float, z1: float,
                    phase: float = 0.0, with_washer: bool = False) -> np.ndarray:
    """Creates a precision ring of socket-head cap screws (and optional washers) around Z."""
    parts = []
    h = z1 - z0
    if with_washer and h > 1e-4:
        washer_h = h * 0.28
        head_proto = combine_meshes([
            cylinder_z(bolt_r * 1.38, z0, z0 + washer_h, bevel=bolt_r * 0.12, n_seg=12),
            cylinder_z(bolt_r, z0 + washer_h * 0.8, z1, bevel=bolt_r * 0.20, n_seg=6),
        ])
    else:
        head_proto = cylinder_z(bolt_r, z0, z1, bevel=bolt_r * 0.20, n_seg=6)
    for i in range(n_bolts):
        a = phase + 2.0 * math.pi * i / n_bolts
        parts.append(translate(head_proto, (circle_r * math.cos(a), circle_r * math.sin(a), 0.0)))
    return combine_meshes(parts)


def finned_servo_motor_z(radius: float, z0: float, z1: float, n_fins: int = 6,
                         n_seg: int = 36) -> np.ndarray:
    """
    Creates a realistic industrial AC servo motor housing with radial stator cooling fins.
    Supports both z1 > z0 (pointing +Z) and z1 < z0 (pointing -Z) with strictly outward normals.
    """
    L = abs(z1 - z0)
    z_flange = L * 0.12
    z_fin_end = L * 0.78
    prof = [
        (radius * 0.90, 0.0),
        (radius * 1.03, L * 0.03),
        (radius * 1.03, z_flange),
        (radius * 0.92, z_flange + L * 0.02),
    ]
    span = z_fin_end - (z_flange + L * 0.03)
    dz = span / float(max(1, n_fins))
    for k in range(n_fins):
        za = z_flange + L * 0.03 + k * dz
        prof.extend([
            (radius * 0.92, za),
            (radius * 1.01, za + dz * 0.18),
            (radius * 1.01, za + dz * 0.52),
            (radius * 0.92, za + dz * 0.70),
        ])
    # Rear encoder dome
    prof.extend([
        (radius * 0.94, z_fin_end + L * 0.02),
        (radius * 0.94, L * 0.92),
        (radius * 0.80, L * 0.98),
        (radius * 0.62, L),
        (0.0, L + L * 0.005),
    ])
    mesh = revolved_solid(prof, n_seg=n_seg, cap_top=False)
    if z1 < z0:
        mesh = rotate_axis(mesh, "x", math.pi)
    return translate(mesh, (0.0, 0.0, z0))


def iso_tool_flange_z(radius: float, z0: float, z1: float, n_bolts: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds a precision ISO-9409 robotic tool mounting flange along +Z:
      - flange_body: stepped piloting collar, chamfered face, and side M8 tool-I/O port
      - flange_trim: locating dowel pin + socket-head bolt circle + connector ring
    """
    h = z1 - z0
    flange_body = revolved_solid([
        (radius * 0.82, z0),
        (radius * 1.00, z0 + h * 0.20),
        (radius * 1.00, z1 - h * 0.22),
        (radius * 0.94, z1 - h * 0.06),
        (radius * 0.68, z1 - h * 0.06),
        (radius * 0.68, z1),
        (radius * 0.62, z1),
    ], n_seg=44)
    # Side M8 industrial tool-I/O connector boss
    port_boss = translate(
        rotate_axis(cylinder_z(radius * 0.18, 0.0, radius * 0.34, bevel=0.001, n_seg=14), "y", 0.5 * math.pi),
        (radius * 0.76, 0.0, z0 + h * 0.45),
    )
    flange_body = combine_meshes([flange_body, port_boss])

    bolts = hex_bolt_circle(radius * 0.78, n_bolts, radius * 0.085, z1 - h * 0.12, z1 + h * 0.10, with_washer=False)
    dowel = translate(
        cylinder_z(radius * 0.075, z1 - h * 0.08, z1 + h * 0.22, bevel=0.0006, n_seg=12),
        (radius * 0.78, 0.0, 0.0),
    )
    port_cap = translate(
        rotate_axis(cylinder_z(radius * 0.14, radius * 0.30, radius * 0.40, bevel=0.0008, n_seg=14), "y", 0.5 * math.pi),
        (radius * 0.76, 0.0, z0 + h * 0.45),
    )
    return flange_body, combine_meshes([bolts, dowel, port_cap])


def corrugated_tube(path_pts: np.ndarray, r_base: float, r_rib: float,
                    n_ribs: int = 18, n_seg: int = 16) -> np.ndarray:
    """Generates a realistic ribbed industrial cable dress-pack hose along a 3D centerline."""
    diffs = np.diff(path_pts, axis=0)
    seglens = np.linalg.norm(diffs, axis=1)
    cumlen = np.concatenate([[0.0], np.cumsum(seglens)])
    total = cumlen[-1]
    n_samples = n_ribs * 2 + 1
    s_vals = np.linspace(0.0, total, n_samples)

    pts = np.zeros((n_samples, 3), dtype=np.float32)
    for ax in range(3):
        pts[:, ax] = np.interp(s_vals, cumlen, path_pts[:, ax])

    tangents = np.gradient(pts, axis=0)
    tangents /= np.maximum(1e-8, np.linalg.norm(tangents, axis=1, keepdims=True))

    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    rings = []
    prev_n = None
    for i in range(n_samples):
        t = tangents[i]
        ref = np.array([0.0, 1.0, 0.0]) if abs(t[1]) < 0.85 else np.array([0.0, 0.0, 1.0])
        if prev_n is not None:
            n_vec = prev_n - np.dot(prev_n, t) * t
            nl = np.linalg.norm(n_vec)
            n_vec = n_vec / nl if nl > 1e-6 else np.cross(t, ref)
        else:
            n_vec = np.cross(t, ref)
            n_vec /= np.linalg.norm(n_vec)
        b_vec = np.cross(t, n_vec)
        prev_n = n_vec
        rad = r_rib if (i % 2 == 1) else r_base
        ring = pts[i][None, :] + rad * (ca[:, None] * n_vec[None, :] + sa[:, None] * b_vec[None, :])
        rings.append(ring)

    tris_list = []
    for k in range(len(rings) - 1):
        p00 = rings[k]
        p10 = np.roll(p00, -1, axis=0)
        p01 = rings[k + 1]
        p11 = np.roll(p01, -1, axis=0)
        tris_list.append(np.stack([p00, p10, p11], axis=1))
        tris_list.append(np.stack([p00, p11, p01], axis=1))

    return combine_meshes(tris_list)


def t_slot_beam_z(width: float, length: float, z0: float = 0.0) -> np.ndarray:
    """Generates a realistic industrial 40x40-style T-slot aluminum extrusion bar along Z."""
    hw = width * 0.5
    slot_w = width * 0.22
    slot_d = width * 0.14
    # 2D cross-section with shallow recessed T-slot grooves on all 4 faces (CCW)
    s = slot_w * 0.5
    d = hw - slot_d
    ch = width * 0.08
    ring = np.array([
        (hw, s), (hw, hw - ch), (hw - ch, hw), (s, hw),
        (s, d), (-s, d), (-s, hw),
        (-hw + ch, hw), (-hw, hw - ch), (-hw, s),
        (-d, s), (-d, -s), (-hw, -s),
        (-hw, -hw + ch), (-hw + ch, -hw), (-s, -hw),
        (-s, -d), (s, -d), (s, -hw),
        (hw - ch, -hw), (hw, -hw + ch), (hw, -s),
        (d, -s), (d, s),
    ], dtype=np.float32)
    return loft_rings_z([ring, ring], [z0, z0 + length])


def contoured_arm_boom_x(length: float, r_start: float, r_end: float,
                         width_ratio: float = 0.84, has_grip_collar: bool = False,
                         grip_x: Optional[float] = None,
                         with_cable_conduit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds a professional CNC-machined industrial robot arm boom extending along +X from 0 to `length`:
      - Sculpted octagonal-chamfered tapered monocoque shell with flared tangential joint saddles
      - Raised twin-spar perimeter flanges & diagonal truss stiffening ribs on ±Y faces
      - Contrasting dark anodized recessed inspection cover plates with micro-fasteners
      - Optional integrated dorsal micro-conduit cable channel & machined P-clamps
      - Precision flange seal collars with bolt circles at both joint ends
      - Optional knurled/grooved quick-clamp grip collar for the carrier gripper
    Returns (main_shell_mesh, trim_detail_mesh).
    """
    n_st = 13
    xs = np.linspace(0.018, length - 0.018, n_st)
    rings = []
    for x in xs:
        u = float(np.clip(x / max(length, 1e-4), 0.0, 1.0))
        r = r_start * (1.0 - u) + r_end * u
        # Sculpted ergonomic waist taper in middle + smooth cosine flare near joint bosses
        waist = 1.0 - 0.11 * math.sin(math.pi * u)
        end_flare = 0.0
        if u < 0.18:
            end_flare = 0.10 * (0.5 * (1.0 + math.cos(math.pi * u / 0.18)))
        elif u > 0.82:
            end_flare = 0.10 * (0.5 * (1.0 + math.cos(math.pi * (1.0 - u) / 0.18)))
        # Remember: rotate_axis(..., 'y', +pi/2) maps local (x, y, z) -> (z, y, -x),
        # so ring X becomes boom -Z (height), ring Y becomes boom +Y (width)!
        hz = r * (1.00 * waist + end_flare)
        hy = r * width_ratio * (waist + end_flare)
        # Transition smoothly from more rounded near joint collars to crisper chamfered octagon mid-span
        cham = 0.36 - 0.06 * math.sin(math.pi * u)
        rings.append(chamfered_octagon_ring(hz, hy, cham_frac=cham, n_per_corner=2))

    boom_z = loft_rings_z(rings, xs.tolist())
    main_parts = [rotate_axis(boom_z, "y", 0.5 * math.pi)]

    # Mid-span CNC twin-spar flange rails & truss ribs on ±Y faces (strictly inside outer envelope!)
    r_mid = 0.5 * (r_start + r_end)
    span_len = length * 0.52
    x_mid = length * 0.50
    y_face = r_mid * width_ratio * 0.89
    rail_h = r_mid * 0.16
    rail_z = r_mid * 0.44

    # Upper & lower machined edge rails on both ±Y faces
    top_rail = chamfered_box(span_len, 0.006, rail_h, bevel=0.0018)
    for sy in (-1.0, 1.0):
        main_parts.append(translate(top_rail, (x_mid, sy * y_face,  rail_z)))
        main_parts.append(translate(top_rail, (x_mid, sy * y_face, -rail_z)))
        # End stanchions closing the CNC pocket frame
        end_bar = chamfered_box(r_mid * 0.24, 0.006, rail_z * 2.0 + rail_h, bevel=0.0015)
        main_parts.append(translate(end_bar, (x_mid - span_len * 0.48, sy * y_face, 0.0)))
        main_parts.append(translate(end_bar, (x_mid + span_len * 0.48, sy * y_face, 0.0)))

        # Diagonal CNC truss stiffening ribs inside the side pocket (skip center if grip collar present)
        rib_offsets = [-0.26, 0.26] if has_grip_collar else [-0.28, 0.0, 0.28]
        for k_idx, frac in enumerate(rib_offsets):
            rx = x_mid + frac * span_len
            ang = 0.52 if (k_idx % 2 == 0) else -0.52
            diag = chamfered_box(r_mid * 0.14, 0.0055, rail_z * 1.92, bevel=0.0012)
            diag = rotate_axis(diag, "y", ang)
            main_parts.append(translate(diag, (rx, sy * (y_face - 0.0005), 0.0)))

    # Dorsal sculpted spine cap along +Z (within r_mid envelope)
    spine = chamfered_box(span_len * 0.96, r_mid * width_ratio * 0.52, 0.0055, bevel=0.0018)
    main_parts.append(translate(spine, (x_mid, 0.0, r_mid * 0.91)))

    # ---- Trim / Dark Anodized Hardware Details ----
    trim_parts = []

    # 1. Stepped elastomer rotary-seal & flange-bolt rings near start & end of boom
    for sx_pos, rad in [(length * 0.125, r_start * 0.97), (length * 0.875, r_end * 0.97)]:
        ring = revolved_solid([
            (rad * 0.88, -0.008),
            (rad * 1.00, -0.005),
            (rad * 1.00, -0.001),
            (rad * 0.96,  0.000),
            (rad * 1.00,  0.001),
            (rad * 1.00,  0.005),
            (rad * 0.88,  0.008),
        ], n_seg=40)
        trim_parts.append(translate(rotate_axis(ring, "y", 0.5 * math.pi), (sx_pos, 0.0, 0.0)))

    # 2. Recessed dark carbon/anodized inspection hatch plates on ±Y faces (sits slightly inside frame)
    if not has_grip_collar:
        hatch = chamfered_box(span_len * 0.86, 0.003, rail_z * 1.62, bevel=0.001)
        bolt_m = rotate_axis(cylinder_z(r_mid * 0.055, -0.003, 0.003, bevel=0.0005, n_seg=6), "x", -0.5 * math.pi)
        for sy in (-1.0, 1.0):
            trim_parts.append(translate(hatch, (x_mid, sy * (y_face - 0.0015), 0.0)))
            for bx in (x_mid - span_len * 0.38, x_mid + span_len * 0.38):
                for bz in (-rail_z * 0.62, rail_z * 0.62):
                    trim_parts.append(translate(bolt_m, (bx, sy * (y_face + 0.0015), bz)))
    else:
        # Two shorter inspection plates flanking the central grip collar
        sub_l = span_len * 0.24
        hatch_s = chamfered_box(sub_l, 0.003, rail_z * 1.58, bevel=0.001)
        for sy in (-1.0, 1.0):
            trim_parts.append(translate(hatch_s, (x_mid - span_len * 0.34, sy * (y_face - 0.0015), 0.0)))
            trim_parts.append(translate(hatch_s, (x_mid + span_len * 0.34, sy * (y_face - 0.0015), 0.0)))

    # 3. Integrated low-profile ventral cable conduit along -Z (stays inside r_start/r_end envelope!)
    if with_cable_conduit and length >= 0.21:
        z_hose = -r_mid * 0.88
        r_h = max(0.0042, r_mid * 0.14)
        c_pts = np.array([
            [length * 0.16, 0.0, z_hose + 0.003],
            [length * 0.34, 0.0, z_hose],
            [length * 0.50, 0.0, z_hose - 0.001],
            [length * 0.66, 0.0, z_hose],
            [length * 0.84, 0.0, z_hose + 0.003],
        ], dtype=np.float32)
        trim_parts.append(corrugated_tube(c_pts, r_base=r_h * 0.82, r_rib=r_h, n_ribs=12, n_seg=10))
        clamp = chamfered_box(0.011, r_h * 3.0, r_h * 2.2, bevel=0.0015)
        for cx_f in (0.24, 0.76):
            trim_parts.append(translate(clamp, (length * cx_f, 0.0, z_hose + r_h * 0.35)))

    # 4. Dedicated CNC knurled/grooved clamping collar where the carrier gripper grasps
    if has_grip_collar:
        gx = grip_x if grip_x is not None else length * 0.50
        u_g = gx / max(length, 1e-4)
        rg = (r_start * (1.0 - u_g) + r_end * u_g) * 0.95
        prof = [
            (rg * 0.88, -0.032),
            (rg * 1.04, -0.028),
            (rg * 1.04, -0.021),
            (rg * 0.96, -0.018),
            (rg * 1.03, -0.014),
            (rg * 1.03, -0.008),
            (rg * 0.96, -0.005),
            (rg * 1.03, -0.002),
            (rg * 1.03,  0.002),
            (rg * 0.96,  0.005),
            (rg * 1.03,  0.008),
            (rg * 1.03,  0.014),
            (rg * 0.96,  0.018),
            (rg * 1.04,  0.021),
            (rg * 1.04,  0.028),
            (rg * 0.88,  0.032),
        ]
        collar = revolved_solid(prof, n_seg=44)
        trim_parts.append(translate(rotate_axis(collar, "y", 0.5 * math.pi), (gx, 0.0, 0.0)))

    return combine_meshes(main_parts), combine_meshes(trim_parts)


def harmonic_joint_parts(radius: float, half_len: float, cap_side: float = 1.0,
                         axis: str = "y", with_connector: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Creates a precision 3-part harmonic-drive modular actuator joint:
      - housing: CNC-machined barrel with bearing shoulder lip, cooling micro-grooves,
                 recessed torque-sensor ring & side EtherCAT/power connector boss
      - cap:     smooth cosine-filleted anodized end-cap with recessed encoder emblem bezel
      - seal:    dual dark elastomer rotary/gasket rings + 8 socket-head cap screws + connector collar
    Centered at origin along `axis` ('x', 'y', or 'z'), strictly matching v1.0 outer envelope.
    """
    # 1. Precision-machined harmonic housing barrel with stator cooling grooves
    h_prof = [
        (radius * 0.86, -half_len),
        (radius * 0.98, -half_len + 0.004),
        (radius * 0.98, -half_len * 0.72),
        (radius * 0.94, -half_len * 0.66),
        (radius * 1.00, -half_len * 0.56),
        (radius * 1.00, -half_len * 0.28),
        (radius * 0.95, -half_len * 0.22),
        (radius * 1.00, -half_len * 0.16),
        (radius * 1.00,  half_len * 0.16),
        (radius * 0.95,  half_len * 0.22),
        (radius * 1.00,  half_len * 0.28),
        (radius * 1.00,  half_len * 0.70),
        (radius * 0.93,  half_len * 0.76),
        (radius * 0.93,  half_len * 0.88),
    ]
    housing = revolved_solid(h_prof, n_seg=48)

    # 2. Smooth multi-stage filleted anodized motor end-cap with recessed center encoder badge
    c_prof = [
        (radius * 0.94, half_len * 0.86),
        (radius * 0.98, half_len * 0.92),
        (radius * 0.98, half_len * 1.05),
        (radius * 0.94, half_len * 1.13),
        (radius * 0.86, half_len * 1.21),
        (radius * 0.74, half_len * 1.27),
        (radius * 0.54, half_len * 1.30),
        (radius * 0.46, half_len * 1.26),
        (radius * 0.44, half_len * 1.26),
        (0.0,           half_len * 1.27),
    ]
    cap = revolved_solid(c_prof, n_seg=48, cap_top=False)

    # 3. Dual elastomer seals + 8 socket-head cap screws + center encoder cap + side connector boot
    s_cap_ring = revolved_solid([
        (radius * 0.92, half_len * 0.71),
        (radius * 1.015, half_len * 0.75),
        (radius * 1.015, half_len * 0.85),
        (radius * 0.92, half_len * 0.89),
    ], n_seg=48)
    s_base_ring = revolved_solid([
        (radius * 0.91, -half_len * 0.73),
        (radius * 1.01, -half_len * 0.69),
        (radius * 1.01, -half_len * 0.60),
        (radius * 0.91, -half_len * 0.56),
    ], n_seg=48)
    bolts = hex_bolt_circle(radius * 0.72, 8, radius * 0.068, half_len * 1.18, half_len * 1.30, with_washer=True)
    center_emblem = revolved_solid([
        (radius * 0.43, half_len * 1.25),
        (radius * 0.43, half_len * 1.295),
        (radius * 0.36, half_len * 1.31),
        (0.0,           half_len * 1.31),
    ], n_seg=32, cap_top=False)
    seal_parts = [s_cap_ring, s_base_ring, bolts, center_emblem]

    if with_connector:
        # Compact low-profile radial EtherCAT/power connector lug on -X side of barrel
        lug = translate(
            rotate_axis(cylinder_z(radius * 0.16, -radius * 0.96, -radius * 1.04, bevel=0.001, n_seg=14), "y", 0.5 * math.pi),
            (0.0, 0.0, half_len * 0.48),
        )
        seal_parts.append(lug)

    seal = combine_meshes(seal_parts)

    if cap_side < 0:
        housing = rotate_axis(housing, "x", math.pi)
        cap = rotate_axis(cap, "x", math.pi)
        seal = rotate_axis(seal, "x", math.pi)

    if axis == "y":
        housing = rotate_axis(housing, "x", -0.5 * math.pi)
        cap = rotate_axis(cap, "x", -0.5 * math.pi)
        seal = rotate_axis(seal, "x", -0.5 * math.pi)
    elif axis == "x":
        housing = rotate_axis(housing, "y", 0.5 * math.pi)
        cap = rotate_axis(cap, "y", 0.5 * math.pi)
        seal = rotate_axis(seal, "y", 0.5 * math.pi)

    return housing, cap, seal


def sculpted_bridge_y(y0: float, y1: float, r0: float, r1: float) -> np.ndarray:
    """
    Creates a cast-aluminum flared orthogonal bridge along Y (e.g. UR shoulder/elbow/wrist offsets)
    with smooth collar flares and side structural stiffening webs.
    """
    n = 7
    ys = np.linspace(y0, y1, n)
    rings = []
    for k, y in enumerate(ys):
        u = k / float(n - 1)
        r = r0 * (1.0 - u) + r1 * u
        waist = 1.0 - 0.09 * math.sin(math.pi * u)
        flare = 0.08 if (k == 0 or k == n - 1) else 0.0
        rings.append(chamfered_octagon_ring(r * (waist + flare), r * (waist + flare), cham_frac=0.38, n_per_corner=2))
    tube_z = loft_rings_z(rings, ys.tolist())
    # Rotate X by -pi/2 maps +Z -> +Y
    tube_y = rotate_axis(tube_z, "x", -0.5 * math.pi)
    # Side structural gusset ribs along ±X
    ym = 0.5 * (y0 + y1)
    dy = abs(y1 - y0)
    rm = 0.5 * (r0 + r1)
    web = chamfered_box(0.007, dy * 0.64, rm * 0.72, bevel=0.0018)
    return combine_meshes([
        tube_y,
        translate(web, ( rm * 0.90, ym, 0.0)),
        translate(web, (-rm * 0.90, ym, 0.0)),
    ])


# ============================================================================
# 1. Large Heavy-Duty 6-DOF Industrial Assembly Robot Meshes (KUKA/ABB-Class)
# ============================================================================
def build_carrier_robot_meshes() -> Dict[str, np.ndarray]:
    meshes: Dict[str, np.ndarray] = {}

    # 1a. Heavy bolted base plate + 8-rib gusseted cast-iron riser (Z = 0 -> 0.42 m)
    base_plate = revolved_solid([
        (0.285, 0.000),
        (0.285, 0.030),
        (0.270, 0.044),
        (0.218, 0.044),
        (0.208, 0.092),
        (0.184, 0.116),
        (0.174, 0.240),
        (0.170, 0.362),
        (0.192, 0.380),
        (0.192, 0.414),
        (0.178, 0.420),
    ], n_seg=56)
    # 8 stepped radial structural gusset ribs around pedestal
    gussets = []
    for i in range(8):
        a = i * math.pi / 4.0
        g_low = chamfered_box(0.090, 0.022, 0.16, bevel=0.004, center=(0.195, 0.0, 0.12))
        g_hi  = chamfered_box(0.062, 0.018, 0.18, bevel=0.003, center=(0.182, 0.0, 0.25))
        gussets.append(rotate_axis(combine_meshes([g_low, g_hi]), "z", a))
    # Rear industrial power/EtherCAT junction cabinet with beveled bezel
    jbox = chamfered_box(0.130, 0.185, 0.185, bevel=0.009, center=(-0.210, 0.0, 0.165))
    jdoor = chamfered_box(0.014, 0.155, 0.155, bevel=0.004, center=(-0.274, 0.0, 0.165))
    meshes["carrier_base_body"] = combine_meshes([base_plate, jbox, jdoor] + gussets)

    # Dark trim: 12 anchor bolts with washers + serrated slewing bearing ring + 3 cable glands
    base_bolts = hex_bolt_circle(0.250, 12, 0.012, 0.028, 0.052, with_washer=True)
    slew_ring = revolved_solid([
        (0.180, 0.386), (0.200, 0.391), (0.200, 0.400),
        (0.194, 0.403), (0.200, 0.406), (0.200, 0.416), (0.180, 0.422),
    ], n_seg=56)
    glands = [
        translate(rotate_axis(cylinder_z(0.014, -0.285, -0.265, bevel=0.002, n_seg=14), "y", 0.5 * math.pi),
                  (0.0, sy, 0.115))
        for sy in (-0.048, 0.0, 0.048)
    ]
    meshes["carrier_base_trim"] = combine_meshes([base_bolts, slew_ring] + glands)

    # 1b. Rotating Shoulder Turret (origin at J1: Z=0.42, J2 shoulder pivot at (+0.18, 0, +0.26))
    turret_base = revolved_solid([
        (0.175, 0.000), (0.190, 0.018), (0.190, 0.088), (0.174, 0.118)
    ], n_seg=52)
    t_rings = [
        rounded_rect_ring(0.165, 0.140, 0.052, n_corner=5, cx=0.00, cy=0.0),
        rounded_rect_ring(0.185, 0.142, 0.048, n_corner=5, cx=0.05, cy=0.0),
        rounded_rect_ring(0.172, 0.136, 0.044, n_corner=5, cx=0.12, cy=0.0),
        rounded_rect_ring(0.132, 0.126, 0.040, n_corner=5, cx=0.17, cy=0.0),
    ]
    turret_cast = loft_rings_z(t_rings, [0.07, 0.16, 0.25, 0.34])
    cheek_l = chamfered_box(0.215, 0.056, 0.212, bevel=0.014, center=(0.175, 0.115, 0.26))
    cheek_r = chamfered_box(0.215, 0.056, 0.212, bevel=0.014, center=(0.175, -0.115, 0.26))
    # Rear twin-rod counterbalance housing
    counterwt = chamfered_box(0.20, 0.22, 0.18, bevel=0.022, center=(-0.15, 0.0, 0.19))
    cb_cyl = translate(
        rotate_axis(revolved_solid([
            (0.058, -0.250), (0.064, -0.235), (0.064, -0.05), (0.058, -0.04)
        ], n_seg=28), "y", 0.5 * math.pi),
        (0.0, 0.0, 0.24),
    )
    meshes["carrier_turret_body"] = combine_meshes([turret_base, turret_cast, cheek_l, cheek_r, counterwt, cb_cyl])

    # Dark trim: finned J2 AC servo motor on -Y, bolted bearing cap on +Y, rear manifold & cooling louvers
    j2_motor = translate(
        rotate_axis(finned_servo_motor_z(0.088, 0.134, 0.252, n_fins=5, n_seg=40), "x", 0.5 * math.pi),
        (0.18, 0.0, 0.26),
    )
    j2_cap_l = translate(
        rotate_axis(revolved_solid([
            (0.084, 0.132), (0.084, 0.156), (0.072, 0.164), (0.042, 0.164), (0.042, 0.168)
        ], n_seg=40), "x", -0.5 * math.pi),
        (0.18, 0.0, 0.26),
    )
    j2_bolts = translate(
        rotate_axis(hex_bolt_circle(0.064, 8, 0.007, 0.154, 0.168, with_washer=True), "x", -0.5 * math.pi),
        (0.18, 0.0, 0.26),
    )
    rear_plate = chamfered_box(0.024, 0.165, 0.125, bevel=0.004, center=(-0.250, 0.0, 0.19))
    rear_louvers = [
        chamfered_box(0.010, 0.125, 0.010, bevel=0.001, center=(-0.260, 0.0, 0.145 + k * 0.022))
        for k in range(5)
    ]
    meshes["carrier_turret_trim"] = combine_meshes([j2_motor, j2_cap_l, j2_bolts, rear_plate] + rear_louvers)

    # 1c. Heavy Sculpted Open-Truss Upper Arm (extends along +Z from 0.0 to 0.82 m)
    ua_rings = [
        chamfered_octagon_ring(0.114, 0.080, cham_frac=0.34, n_per_corner=2),
        chamfered_octagon_ring(0.110, 0.078, cham_frac=0.34, n_per_corner=2),
        chamfered_octagon_ring(0.096, 0.072, cham_frac=0.36, n_per_corner=2),
        chamfered_octagon_ring(0.085, 0.067, cham_frac=0.36, n_per_corner=2),
        chamfered_octagon_ring(0.080, 0.064, cham_frac=0.36, n_per_corner=2),
        chamfered_octagon_ring(0.092, 0.072, cham_frac=0.34, n_per_corner=2),
    ]
    ua_main = loft_rings_z(ua_rings, [-0.04, 0.10, 0.28, 0.56, 0.72, 0.85])
    sh_boss = rotate_axis(cylinder_z(0.102, -0.085, 0.085, bevel=0.008, n_seg=44), "x", -0.5 * math.pi)
    el_boss = translate(rotate_axis(cylinder_z(0.086, -0.078, 0.078, bevel=0.008, n_seg=44), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    flange_f = chamfered_box(0.028, 0.158, 0.58, bevel=0.005, center=(0.082, 0.0, 0.42))
    flange_b = chamfered_box(0.028, 0.158, 0.58, bevel=0.005, center=(-0.082, 0.0, 0.42))
    # Sculpted diagonal cross-ribs on ±Y side faces (cast aluminum truss look)
    ua_ribs = []
    for sy in (-1.0, 1.0):
        for k in range(3):
            zc = 0.24 + k * 0.18
            ang = 0.48 if (k % 2 == 0) else -0.48
            rb = rotate_axis(chamfered_box(0.125, 0.012, 0.018, bevel=0.0025), "y", ang)
            ua_ribs.append(translate(rb, (0.0, sy * 0.076, zc)))
    meshes["carrier_upper_body"] = combine_meshes([ua_main, sh_boss, el_boss, flange_f, flange_b] + ua_ribs)

    # Dark anodized recessed side pockets, bolted elbow covers & cable saddle brackets
    pocket_l = chamfered_box(0.105, 0.010, 0.49, bevel=0.003, center=(0.0,  0.073, 0.42))
    pocket_r = chamfered_box(0.105, 0.010, 0.49, bevel=0.003, center=(0.0, -0.073, 0.42))
    el_cap_l = translate(rotate_axis(cylinder_z(0.068, 0.074, 0.096, bevel=0.006, n_seg=40), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    el_cap_r = translate(rotate_axis(cylinder_z(0.068, -0.096, -0.074, bevel=0.006, n_seg=40), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    el_bolts_l = translate(rotate_axis(hex_bolt_circle(0.052, 8, 0.0055, 0.092, 0.102), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    el_bolts_r = translate(rotate_axis(hex_bolt_circle(0.052, 8, 0.0055, -0.102, -0.092), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    ua_saddles = [
        chamfered_box(0.022, 0.068, 0.030, bevel=0.003, center=(-0.100, 0.0, z_s))
        for z_s in (0.26, 0.56)
    ]
    meshes["carrier_upper_trim"] = combine_meshes([pocket_l, pocket_r, el_cap_l, el_cap_r, el_bolts_l, el_bolts_r] + ua_saddles)

    # 1d. Elbow Gearbox & Forearm Base (origin at J3; J4 roll axis at (+0.34, 0, +0.10))
    eb_rings_x = [
        chamfered_octagon_ring(0.092, 0.084, cham_frac=0.34, n_per_corner=2, cx=-0.04, cy=0.0),
        chamfered_octagon_ring(0.096, 0.088, cham_frac=0.34, n_per_corner=2, cx=-0.06, cy=0.0),
        chamfered_octagon_ring(0.082, 0.080, cham_frac=0.34, n_per_corner=2, cx=-0.095, cy=0.0),
        chamfered_octagon_ring(0.072, 0.072, cham_frac=0.34, n_per_corner=2, cx=-0.10, cy=0.0),
    ]
    eb_cast = rotate_axis(loft_rings_z(eb_rings_x, [-0.14, 0.06, 0.22, 0.34]), "y", 0.5 * math.pi)
    eb_yoke = rotate_axis(cylinder_z(0.088, -0.095, 0.095, bevel=0.008, n_seg=44), "x", -0.5 * math.pi)
    eb_rib_l = chamfered_box(0.24, 0.012, 0.036, bevel=0.003, center=(0.12,  0.082, 0.085))
    eb_rib_r = chamfered_box(0.24, 0.012, 0.036, bevel=0.003, center=(0.12, -0.082, 0.085))
    meshes["carrier_elbow_body"] = combine_meshes([eb_cast, eb_yoke, eb_rib_l, eb_rib_r])

    # Dark trim: finned rear inline wrist drive motor + finned J3 servo motor + J4 slewing collar
    rear_motor = translate(
        rotate_axis(finned_servo_motor_z(0.072, -0.10, -0.30, n_fins=5, n_seg=36), "y", 0.5 * math.pi),
        (0.0, 0.0, 0.09),
    )
    j3_motor = rotate_axis(finned_servo_motor_z(0.070, 0.088, 0.175, n_fins=4, n_seg=36), "x", -0.5 * math.pi)
    collar_j4 = translate(rotate_axis(revolved_solid([
        (0.066, 0.308), (0.076, 0.316), (0.076, 0.340), (0.066, 0.348)
    ], n_seg=44), "y", 0.5 * math.pi), (0.0, 0.0, 0.10))
    j4_bolts = translate(rotate_axis(hex_bolt_circle(0.064, 8, 0.005, 0.336, 0.348), "y", 0.5 * math.pi), (0.0, 0.0, 0.10))
    meshes["carrier_elbow_trim"] = combine_meshes([rear_motor, j3_motor, collar_j4, j4_bolts])

    # 1e. Forearm Roll Tube (origin at J4; J5 wrist pitch at (+0.44, 0, 0))
    fa_tube = rotate_axis(revolved_solid([
        (0.068, 0.00),
        (0.072, 0.018),
        (0.072, 0.055),
        (0.066, 0.11),
        (0.058, 0.34),
        (0.056, 0.40),
    ], n_seg=48), "y", 0.5 * math.pi)
    # Sculpted clevis ears with machined chamfers at X = 0.38 -> 0.46
    ear_l = chamfered_box(0.112, 0.026, 0.096, bevel=0.007, center=(0.415,  0.056, 0.0))
    ear_r = chamfered_box(0.112, 0.026, 0.096, bevel=0.007, center=(0.415, -0.056, 0.0))
    fa_spine_l = chamfered_box(0.28, 0.010, 0.024, bevel=0.0025, center=(0.20,  0.060, 0.0))
    fa_spine_r = chamfered_box(0.28, 0.010, 0.024, bevel=0.0025, center=(0.20, -0.060, 0.0))
    meshes["carrier_forearm_body"] = combine_meshes([fa_tube, ear_l, ear_r, fa_spine_l, fa_spine_r])

    # High-detail corrugated black cable dress pack + machined saddle clamps + bolted J5 caps
    hose_pts = np.array([
        [0.01, 0.00, 0.092],
        [0.10, 0.00, 0.118],
        [0.22, 0.00, 0.122],
        [0.33, 0.00, 0.104],
        [0.41, 0.00, 0.080],
    ], dtype=np.float32)
    hose = corrugated_tube(hose_pts, r_base=0.021, r_rib=0.026, n_ribs=20, n_seg=16)
    clamp1 = chamfered_box(0.028, 0.068, 0.056, bevel=0.004, center=(0.09, 0.0, 0.090))
    clamp2 = chamfered_box(0.028, 0.068, 0.052, bevel=0.004, center=(0.31, 0.0, 0.082))
    j5_cap_l = translate(rotate_axis(cylinder_z(0.044, 0.065, 0.082, bevel=0.005, n_seg=36), "x", -0.5 * math.pi), (0.44, 0.0, 0.0))
    j5_cap_r = translate(rotate_axis(cylinder_z(0.044, -0.082, -0.065, bevel=0.005, n_seg=36), "x", -0.5 * math.pi), (0.44, 0.0, 0.0))
    j5_bolts_l = translate(rotate_axis(hex_bolt_circle(0.032, 6, 0.004, 0.079, 0.085), "x", -0.5 * math.pi), (0.44, 0.0, 0.0))
    j5_bolts_r = translate(rotate_axis(hex_bolt_circle(0.032, 6, 0.004, -0.085, -0.079), "x", -0.5 * math.pi), (0.44, 0.0, 0.0))
    meshes["carrier_forearm_trim"] = combine_meshes([hose, clamp1, clamp2, j5_cap_l, j5_cap_r, j5_bolts_l, j5_bolts_r])

    # 1f. Compact Wrist Pitch Housing (origin at J5; J6 roll at (+0.14, 0, 0))
    wp_hub = rotate_axis(cylinder_z(0.046, -0.042, 0.042, bevel=0.006, n_seg=40), "x", -0.5 * math.pi)
    wp_neck = rotate_axis(revolved_solid([
        (0.044, 0.02), (0.040, 0.06), (0.042, 0.105), (0.048, 0.122), (0.048, 0.138)
    ], n_seg=40), "y", 0.5 * math.pi)
    wp_bolts = rotate_axis(hex_bolt_circle(0.039, 6, 0.0035, 0.130, 0.139), "y", 0.5 * math.pi)
    meshes["carrier_wrist_body"] = combine_meshes([wp_hub, wp_neck, wp_bolts])

    # 1g. Wrist Tool Flange + Heavy-Duty 2-Finger Parallel Servo Gripper (origin at J6; TCP at (+0.22, 0, 0))
    flange = rotate_axis(revolved_solid([
        (0.052, 0.000), (0.052, 0.018), (0.045, 0.024), (0.045, 0.036)
    ], n_seg=44), "y", 0.5 * math.pi)
    grip_block = chamfered_box(0.084, 0.195, 0.078, bevel=0.008, center=(0.076, 0.0, 0.0))
    # Machined side reinforcement bezels on gripper housing
    g_bezel_t = chamfered_box(0.062, 0.168, 0.008, bevel=0.002, center=(0.076, 0.0,  0.038))
    g_bezel_b = chamfered_box(0.062, 0.168, 0.008, bevel=0.002, center=(0.076, 0.0, -0.038))
    meshes["carrier_gripper_body"] = combine_meshes([flange, grip_block, g_bezel_t, g_bezel_b])

    # Precision ground dual linear guide rails + central dust seal strip
    rail_t = chamfered_box(0.014, 0.184, 0.014, bevel=0.002, center=(0.122, 0.0,  0.024))
    rail_b = chamfered_box(0.014, 0.184, 0.014, bevel=0.002, center=(0.122, 0.0, -0.024))
    seal_c = chamfered_box(0.008, 0.180, 0.010, bevel=0.001, center=(0.119, 0.0,  0.000))
    meshes["carrier_gripper_rails"] = combine_meshes([rail_t, rail_b, seal_c])

    # Left Finger (+Y side): CNC stepped truss-ribbed parallel jaw reaching X=0.118
    f_carriage = chamfered_box(0.024, 0.030, 0.062, bevel=0.003, center=(0.012, 0.016, 0.0))
    f_stem_u = chamfered_box(0.078, 0.017, 0.014, bevel=0.0025, center=(0.054, 0.016,  0.015))
    f_stem_l = chamfered_box(0.078, 0.017, 0.014, bevel=0.0025, center=(0.054, 0.016, -0.015))
    f_web    = chamfered_box(0.066, 0.009, 0.024, bevel=0.0015, center=(0.052, 0.016,  0.000))
    f_diag   = translate(rotate_axis(chamfered_box(0.044, 0.015, 0.009, bevel=0.0015), "y", 0.42), (0.052, 0.016, 0.0))
    f_tip    = chamfered_box(0.048, 0.014, 0.048, bevel=0.003, center=(0.094, 0.011, 0.0))
    finger_l = combine_meshes([f_carriage, f_stem_u, f_stem_l, f_web, f_diag, f_tip])
    meshes["carrier_finger_l"] = finger_l
    meshes["carrier_finger_r"] = mirror_axis(finger_l, 1)

    # High-friction grooved elastomer jaw pads (vertical + horizontal cross-grooves)
    pad_base = chamfered_box(0.052, 0.008, 0.050, bevel=0.0015, center=(0.094, 0.004, 0.0))
    pad_ribs = [
        chamfered_box(0.005, 0.003, 0.046, bevel=0.0005, center=(0.074 + k * 0.008, 0.0005, 0.0))
        for k in range(6)
    ]
    pad_l = combine_meshes([pad_base] + pad_ribs)
    meshes["carrier_pad_l"] = pad_l
    meshes["carrier_pad_r"] = mirror_axis(pad_l, 1)

    return meshes


# ============================================================================
# 2. Shared Hardware: Pedestals, Couplers, Payload, Industrial Staging Table
# ============================================================================
def build_shared_hardware_meshes() -> Dict[str, np.ndarray]:
    meshes: Dict[str, np.ndarray] = {}

    # Target Pedestal Base Plate + 8 anchor bolts with washers
    ped_plate = revolved_solid([
        (0.145, 0.000), (0.145, 0.016), (0.136, 0.024),
        (0.104, 0.024), (0.096, 0.036), (0.088, 0.044),
    ], n_seg=52)
    ped_bolts = hex_bolt_circle(0.122, 8, 0.0075, 0.016, 0.030, with_washer=True)
    meshes["target_pedestal_base"] = combine_meshes([ped_plate, ped_bolts])

    # Short riser (UR: Z = 0.024 -> 0.128) with 4 compact gussets & top flange bolt ring
    short_col = revolved_solid([
        (0.086, 0.024), (0.078, 0.042), (0.076, 0.102), (0.086, 0.114), (0.086, 0.128)
    ], n_seg=48)
    short_ribs = [
        rotate_axis(chamfered_box(0.018, 0.011, 0.056, bevel=0.002, center=(0.080, 0.0, 0.056)), "z", i * 0.5 * math.pi)
        for i in range(4)
    ]
    short_bolts = hex_bolt_circle(0.076, 8, 0.0038, 0.120, 0.128)
    meshes["target_pedestal_short"] = combine_meshes([short_col, short_bolts] + short_ribs)

    # Tall riser (Dual-Branch / X-Shape: Z = 0.024 -> 0.352) with 4 gussets, side cable box & top flange
    tall_col = revolved_solid([
        (0.092, 0.024), (0.084, 0.055), (0.078, 0.180), (0.076, 0.312), (0.090, 0.332), (0.090, 0.352)
    ], n_seg=48)
    tall_ribs = [
        rotate_axis(chamfered_box(0.036, 0.014, 0.125, bevel=0.0025, center=(0.096, 0.0, 0.088)), "z", i * 0.5 * math.pi)
        for i in range(4)
    ]
    ped_jbox = chamfered_box(0.034, 0.064, 0.086, bevel=0.004, center=(-0.088, 0.0, 0.215))
    tall_bolts = hex_bolt_circle(0.080, 8, 0.004, 0.344, 0.352)
    meshes["target_pedestal_tall"] = combine_meshes([tall_col, ped_jbox, tall_bolts] + tall_ribs)

    # Quick-change electro-mechanical docking coupler (bayonet locking ring + pogo-pin core)
    ring_base = revolved_solid([
        (0.036, -0.014),
        (0.045, -0.010),
        (0.045, -0.002),
        (0.043,  0.000),
        (0.045,  0.002),
        (0.045,  0.008),
        (0.040,  0.014),
        (0.035,  0.014),
    ], n_seg=44)
    # 6 radial bayonet cam-lock grip lugs around outer collar (within 0.0465 m)
    cam_lugs = [
        rotate_axis(chamfered_box(0.006, 0.012, 0.014, bevel=0.0012, center=(0.0435, 0.0, 0.0)), "z", i * math.pi / 3.0)
        for i in range(6)
    ]
    meshes["coupler_ring"] = combine_meshes([ring_base] + cam_lugs)

    # Dark inner pogo-pin array + 4 tapered alignment dowel pins
    c_face = revolved_solid([
        (0.035, -0.012), (0.036, -0.008), (0.036, 0.008), (0.033, 0.012)
    ], n_seg=36)
    c_dowels = hex_bolt_circle(0.028, 4, 0.0036, 0.010, 0.020)
    c_pogos  = hex_bolt_circle(0.016, 8, 0.0020, 0.011, 0.016, phase=math.pi / 8.0)
    meshes["coupler_core"] = combine_meshes([c_face, c_dowels, c_pogos])

    # Realistic 5kg Machined Calibration Payload Canister (centered at 0, radius ~0.055 m)
    meshes["payload_canister"] = revolved_solid([
        (0.032, -0.058),
        (0.048, -0.054),
        (0.054, -0.044),
        (0.054, -0.030),
        (0.050, -0.026),
        (0.054, -0.022),
        (0.054, -0.015),
        (0.048, -0.012),
        (0.048,  0.012),
        (0.054,  0.015),
        (0.054,  0.022),
        (0.050,  0.026),
        (0.054,  0.030),
        (0.054,  0.044),
        (0.048,  0.054),
        (0.032,  0.058),
    ], n_seg=48)
    band_main = revolved_solid([
        (0.049, -0.012), (0.055, -0.010), (0.055, -0.003),
        (0.053, -0.001), (0.053,  0.001), (0.055,  0.003),
        (0.055,  0.010), (0.049,  0.012),
    ], n_seg=48)
    band_bolts = hex_bolt_circle(0.028, 6, 0.0032, 0.054, 0.060)
    meshes["payload_band"] = combine_meshes([band_main, band_bolts])

    # Industrial T-Slot Extruded-Aluminum Parts Staging Table (0.64m x 0.44m, top surface Z = 0.46 m)
    tx, ty, th = 0.64, 0.44, 0.46
    leg_len = th - 0.028
    leg_proto = t_slot_beam_z(0.042, leg_len, z0=0.014)
    legs = [
        translate(leg_proto, (sx * (tx * 0.5 - 0.045), sy * (ty * 0.5 - 0.045), 0.0))
        for sx in (-1, 1) for sy in (-1, 1)
    ]
    # T-slot horizontal cross stretchers + corner gusset brackets
    rx_bar = rotate_axis(t_slot_beam_z(0.034, tx - 0.09, z0=-(tx - 0.09) * 0.5), "y", 0.5 * math.pi)
    ry_bar = rotate_axis(t_slot_beam_z(0.034, ty - 0.09, z0=-(ty - 0.09) * 0.5), "x", -0.5 * math.pi)
    rail_x1 = translate(rx_bar, (0.0,  ty * 0.5 - 0.045, 0.14))
    rail_x2 = translate(rx_bar, (0.0, -ty * 0.5 + 0.045, 0.14))
    rail_y1 = translate(ry_bar, ( tx * 0.5 - 0.045, 0.0, 0.14))
    rail_y2 = translate(ry_bar, (-tx * 0.5 + 0.045, 0.0, 0.14))
    # Corner mounting gussets at top & mid joints
    gus_proto = chamfered_box(0.036, 0.028, 0.036, bevel=0.003)
    corner_gussets = [
        translate(gus_proto, (sx * (tx * 0.5 - 0.065), sy * (ty * 0.5 - 0.045), z_g))
        for sx in (-1, 1) for sy in (-1, 1) for z_g in (0.165, th - 0.046)
    ]
    # Leveled vibration-damping machine feet
    foot = revolved_solid([
        (0.036, 0.000), (0.036, 0.010), (0.028, 0.016), (0.014, 0.016), (0.014, 0.024)
    ], n_seg=24)
    feet = [
        translate(foot, (sx * (tx * 0.5 - 0.045), sy * (ty * 0.5 - 0.045), 0.0))
        for sx in (-1, 1) for sy in (-1, 1)
    ]
    meshes["staging_table_frame"] = combine_meshes(legs + feet + corner_gussets + [rail_x1, rail_x2, rail_y1, rail_y2])
    meshes["staging_table_top"] = chamfered_box(tx, ty, 0.028, bevel=0.006, center=(0.0, 0.0, th - 0.014))

    # Precision CNC V-block docking cradle (origin at table top Z=0)
    c_base = chamfered_box(0.18, 0.14, 0.016, bevel=0.003, center=(0.0, 0.0, 0.008))
    st1 = chamfered_box(0.024, 0.11, 0.072, bevel=0.003, center=(-0.058, 0.0, 0.044))
    st2 = chamfered_box(0.024, 0.11, 0.072, bevel=0.003, center=( 0.058, 0.0, 0.044))
    jaw_l = chamfered_box(0.144, 0.016, 0.036, bevel=0.0035, center=(0.0,  0.052, 0.078))
    jaw_r = chamfered_box(0.144, 0.016, 0.036, bevel=0.0035, center=(0.0, -0.052, 0.078))
    c_bolts = combine_meshes([
        translate(cylinder_z(0.0045, 0.014, 0.020, bevel=0.0008, n_seg=6), (sx * 0.076, sy * 0.056, 0.0))
        for sx in (-1, 1) for sy in (-1, 1)
    ])
    meshes["staging_cradle"] = combine_meshes([c_base, st1, st2, jaw_l, jaw_r, c_bolts])

    return meshes


# ============================================================================
# 3. Target Modular Robot Meshes (Scene 0 UR, Scene 1 Dual-Branch, Scene 2 X-Shape)
# ============================================================================
def build_target_robot_meshes() -> Dict[str, np.ndarray]:
    meshes: Dict[str, np.ndarray] = {}

    # ---- Scene 0: UR-Style 6-DOF Arm (Exact UR kinematics preserved) ----
    # J1 Shoulder Pan (Z axis, cap on +Z) + sculpted lateral shoulder bridge (+Y 0.015 -> 0.125)
    j1_h, j1_c, j1_s = harmonic_joint_parts(0.062, 0.060, cap_side=1.0, axis="z")
    sh_bridge = sculpted_bridge_y(0.018, 0.125, 0.050, 0.052)
    sh_flange = rotate_axis(revolved_solid([
        (0.046, 0.112), (0.055, 0.116), (0.055, 0.125), (0.050, 0.125)
    ], n_seg=40), "x", -0.5 * math.pi)
    meshes["ur_l1_housing"] = combine_meshes([j1_h, sh_bridge, sh_flange])
    meshes["ur_l1_cap"] = j1_c
    meshes["ur_l1_seal"] = j1_s

    # J2 Shoulder Lift (Y axis, cap on +Y) + CNC Truss Upper Boom (0.40 m along +X) + Elbow bridge (-0.105 Y)
    j2_h, j2_c, j2_s = harmonic_joint_parts(0.060, 0.055, cap_side=1.0, axis="y")
    u_boom, u_trim = contoured_arm_boom_x(0.40, 0.046, 0.041, width_ratio=0.90, has_grip_collar=False)
    elbow_step = translate(sculpted_bridge_y(-0.105, 0.025, 0.043, 0.045), (0.40, 0.0, 0.0))
    elbow_flange = translate(
        rotate_axis(revolved_solid([
            (0.039, -0.105), (0.046, -0.102), (0.046, -0.092), (0.041, -0.088)
        ], n_seg=36), "x", -0.5 * math.pi),
        (0.40, 0.0, 0.0),
    )
    meshes["ur_l2_housing"] = combine_meshes([j2_h, u_boom, elbow_step, elbow_flange])
    meshes["ur_l2_cap"] = j2_c
    meshes["ur_l2_seal"] = combine_meshes([j2_s, u_trim])

    # J3 Elbow (Y axis, cap on -Y) + CNC Truss Forearm Boom (0.34 m along +X) + Wrist bridge (+0.086 Y)
    j3_h, j3_c, j3_s = harmonic_joint_parts(0.052, 0.048, cap_side=-1.0, axis="y")
    f_boom, f_trim = contoured_arm_boom_x(0.34, 0.039, 0.034, width_ratio=0.90, has_grip_collar=False)
    wrist_step = translate(sculpted_bridge_y(-0.015, 0.086, 0.035, 0.037), (0.34, 0.0, 0.0))
    meshes["ur_l3_housing"] = combine_meshes([j3_h, f_boom, wrist_step])
    meshes["ur_l3_cap"] = j3_c
    meshes["ur_l3_seal"] = combine_meshes([j3_s, f_trim])

    # Dockable 3-DOF UR Orthogonal Wrist: Link 4 (+Y 0.095), Link 5 (-Z 0.095), Link 6 (+Y 0.095)
    l4_barrel = rotate_axis(revolved_solid([
        (0.040, -0.020), (0.039, 0.008), (0.034, 0.024),
        (0.034, 0.072), (0.039, 0.084), (0.040, 0.105),
    ], n_seg=44), "x", -0.5 * math.pi)
    l4_ribs = [
        rotate_axis(chamfered_box(0.005, 0.056, 0.012, bevel=0.0012, center=(0.035, 0.048, 0.0)), "y", i * 0.5 * math.pi)
        for i in range(4)
    ]
    j5_h, j5_c, j5_s = harmonic_joint_parts(0.038, 0.034, cap_side=1.0, axis="z", with_connector=False)
    j5_h = translate(j5_h, (0.0, 0.095, 0.0))
    j5_c = translate(j5_c, (0.0, 0.095, 0.0))
    j5_s = translate(j5_s, (0.0, 0.095, 0.0))
    l4_grip = translate(rotate_axis(revolved_solid([
        (0.034, -0.022), (0.039, -0.019), (0.039, -0.012), (0.036, -0.009),
        (0.039, -0.006), (0.039,  0.006), (0.036,  0.009),
        (0.039,  0.012), (0.039,  0.019), (0.034,  0.022),
    ], n_seg=44), "x", -0.5 * math.pi), (0.0, 0.048, 0.0))
    meshes["ur_l4_housing"] = combine_meshes([l4_barrel, j5_h] + l4_ribs)
    meshes["ur_l4_cap"] = j5_c
    meshes["ur_l4_seal"] = combine_meshes([j5_s, l4_grip])

    # Link 5: along -Z (0 to -0.095) + knuckle at Z=-0.095 along Y
    l5_barrel = revolved_solid([
        (0.035, -0.100), (0.034, -0.080), (0.030, -0.068),
        (0.030, -0.026), (0.034, -0.012), (0.036, 0.022),
    ], n_seg=44)
    l5_collar = revolved_solid([
        (0.030, -0.056), (0.034, -0.053), (0.034, -0.041), (0.030, -0.038)
    ], n_seg=44)
    j6_h, j6_c, j6_s = harmonic_joint_parts(0.035, 0.032, cap_side=-1.0, axis="y", with_connector=False)
    j6_h = translate(j6_h, (0.0, 0.0, -0.095))
    j6_c = translate(j6_c, (0.0, 0.0, -0.095))
    j6_s = translate(j6_s, (0.0, 0.0, -0.095))
    meshes["ur_l5_housing"] = combine_meshes([l5_barrel, j6_h])
    meshes["ur_l5_cap"] = j6_c
    meshes["ur_l5_seal"] = combine_meshes([j6_s, l5_collar])

    # Link 6: along +Y (0 to +0.095) + true ISO-9409 robotic tool flange
    l6_stem = rotate_axis(revolved_solid([
        (0.033, 0.000), (0.031, 0.014), (0.028, 0.064), (0.032, 0.074)
    ], n_seg=44), "x", -0.5 * math.pi)
    l6_flange_b, l6_flange_t = iso_tool_flange_z(0.036, 0.072, 0.094, n_bolts=6)
    l6_flange_b = rotate_axis(l6_flange_b, "x", -0.5 * math.pi)
    l6_flange_t = rotate_axis(l6_flange_t, "x", -0.5 * math.pi)
    meshes["ur_l6_housing"] = combine_meshes([l6_stem, l6_flange_b])
    meshes["ur_l6_trim"] = l6_flange_t

    # ---- Scene 1: Dual-Branch Y-Tree Robot (Exact Y-Tree dimensions preserved) ----
    # Waist yaw harmonic turret
    t0_h, _, t0_s = harmonic_joint_parts(0.072, 0.048, cap_side=1.0, axis="z")
    meshes["torso_yaw_housing"] = t0_h
    meshes["torso_yaw_trim"] = t0_s

    # Faceted aerospace/humanoid dual-arm torso monocoque (X[-0.100,+0.096], Y[-0.152,+0.152], Z[+0.010,+0.310])
    t_rings = [
        chamfered_octagon_ring(0.068, 0.088, cham_frac=0.35, n_per_corner=2),
        chamfered_octagon_ring(0.082, 0.130, cham_frac=0.32, n_per_corner=2),
        chamfered_octagon_ring(0.086, 0.150, cham_frac=0.30, n_per_corner=2),
        chamfered_octagon_ring(0.078, 0.144, cham_frac=0.32, n_per_corner=2),
        chamfered_octagon_ring(0.070, 0.128, cham_frac=0.34, n_per_corner=2),
    ]
    torso_core = loft_rings_z(t_rings, [0.010, 0.100, 0.215, 0.275, 0.310])
    # Sculpted twin-plate chest armor cowl + central sternum bridge
    chest_u = chamfered_box(0.022, 0.185, 0.088, bevel=0.007, center=(0.085, 0.0, 0.228))
    chest_l = chamfered_box(0.018, 0.145, 0.076, bevel=0.006, center=(0.081, 0.0, 0.138))
    # Rear avionics backpack enclosure
    back = chamfered_box(0.028, 0.175, 0.185, bevel=0.007, center=(-0.086, 0.0, 0.172))
    # Side clavicle ribs
    side_ribs = [
        chamfered_box(0.085, 0.012, 0.024, bevel=0.003, center=(0.00, sy * 0.148, z_r))
        for sy in (-1.0, 1.0) for z_r in (0.145, 0.195)
    ]
    meshes["torso_chassis"] = combine_meshes([torso_core, chest_u, chest_l, back] + side_ribs)

    # CNC-milled shoulder yoke bridge spanning Y = -0.215 to +0.215 at Z = 0.24
    yoke_bar = translate(rotate_axis(revolved_solid([
        (0.046, -0.215), (0.046, -0.190), (0.042, -0.150),
        (0.048, -0.115), (0.048,  0.115), (0.042,  0.150),
        (0.046,  0.190), (0.046,  0.215),
    ], n_seg=44), "x", -0.5 * math.pi), (0.0, 0.0, 0.24))
    yoke_gussets = [
        chamfered_box(0.074, 0.062, 0.016, bevel=0.003, center=(0.0, sy * 0.155, 0.24 + sz * 0.036))
        for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ]
    meshes["torso_yoke"] = combine_meshes([yoke_bar] + yoke_gussets)

    # Torso dark trim: 8-fin extruded rear heatsink + dual rear power bulkheads + front optical status bar
    fins = [
        chamfered_box(0.016, 0.132, 0.0075, bevel=0.001, center=(-0.102, 0.0, 0.105 + k * 0.0185))
        for k in range(8)
    ]
    rear_ports = [
        translate(rotate_axis(cylinder_z(0.012, -0.108, -0.094, bevel=0.0015, n_seg=14), "y", 0.5 * math.pi),
                  (0.0, sy * 0.052, 0.088))
        for sy in (-1.0, 1.0)
    ]
    front_visor = chamfered_box(0.008, 0.110, 0.018, bevel=0.002, center=(0.096, 0.0, 0.245))
    chest_bolts = combine_meshes([
        translate(rotate_axis(cylinder_z(0.0038, 0.091, 0.097, bevel=0.0006, n_seg=6), "y", 0.5 * math.pi),
                  (0.0, sy * 0.072, z_b))
        for sy in (-1.0, 1.0) for z_b in (0.195, 0.260)
    ])
    meshes["torso_trim"] = combine_meshes(fins + rear_ports + [front_visor, chest_bolts])

    # Dual-Branch Arm Joints & Contoured Limbs (0.26 m upper, 0.24 m forearm)
    sh_h, sh_c, sh_s = harmonic_joint_parts(0.044, 0.042, cap_side=1.0, axis="y")
    meshes["branch_sh_housing"] = sh_h
    meshes["branch_sh_cap"] = sh_c
    meshes["branch_sh_seal"] = sh_s

    up26_m, up26_t = contoured_arm_boom_x(0.26, 0.038, 0.033, width_ratio=0.86, has_grip_collar=True, grip_x=0.13)
    sh_roll_hub = rotate_axis(revolved_solid([
        (0.038, -0.042), (0.042, -0.036), (0.042, -0.010),
        (0.039, -0.006), (0.042, -0.002), (0.042,  0.036), (0.038, 0.042),
    ], n_seg=44), "y", 0.5 * math.pi)
    sh_roll_bolts = rotate_axis(hex_bolt_circle(0.032, 6, 0.0032, -0.042, -0.037), "y", 0.5 * math.pi)
    meshes["branch_upper_26"] = combine_meshes([sh_roll_hub, up26_m])
    meshes["branch_upper_26_trim"] = combine_meshes([up26_t, sh_roll_bolts])

    el_h, el_c, el_s = harmonic_joint_parts(0.037, 0.036, cap_side=1.0, axis="y")
    fo24_m, fo24_t = contoured_arm_boom_x(0.24, 0.032, 0.026, width_ratio=0.86, has_grip_collar=False)
    ee24_fb, ee24_ft = iso_tool_flange_z(0.031, 0.226, 0.248, n_bolts=6)
    ee24_fb = rotate_axis(ee24_fb, "y", 0.5 * math.pi)
    ee24_ft = rotate_axis(ee24_ft, "y", 0.5 * math.pi)
    meshes["branch_forearm_24"] = combine_meshes([el_h, fo24_m, ee24_fb])
    meshes["branch_forearm_24_cap"] = el_c
    meshes["branch_forearm_24_trim"] = combine_meshes([el_s, fo24_t, ee24_ft])

    # ---- Scene 2: X-Shape 4-Branch Robot (Exact Spherical Hub & 4-Arm dimensions preserved) ----
    # Aerospace machined billet octagonal-chamfered central manifold + lower spherical gimbal shroud
    oct_angles = np.linspace(math.pi / 8.0, 2.0 * math.pi + math.pi / 8.0, 8, endpoint=False)
    oct_r_out = np.column_stack([0.118 * np.cos(oct_angles), 0.118 * np.sin(oct_angles)]).astype(np.float32)
    oct_r_mid = oct_r_out * 0.96
    oct_r_in  = oct_r_out * 0.86
    hub_core = loft_rings_z(
        [oct_r_in, oct_r_out, oct_r_mid, oct_r_out, oct_r_in],
        [-0.052, -0.038, 0.000, 0.038, 0.052],
    )
    # 4 I-beam-ribbed radial docking arms at ±45°, ±135° with circular bolted flange pads
    rad_arms = []
    for deg in (45.0, -135.0, -45.0, 135.0):
        arm_body = chamfered_box(0.112, 0.064, 0.064, bevel=0.008, center=(0.080, 0.0, 0.0))
        arm_flange = translate(
            rotate_axis(revolved_solid([
                (0.034, 0.124), (0.041, 0.128), (0.041, 0.136), (0.036, 0.138)
            ], n_seg=32), "y", 0.5 * math.pi),
            (0.0, 0.0, 0.0),
        )
        arm_rib_t = chamfered_box(0.072, 0.022, 0.010, bevel=0.002, center=(0.086, 0.0,  0.033))
        arm_rib_b = chamfered_box(0.072, 0.022, 0.010, bevel=0.002, center=(0.086, 0.0, -0.033))
        rad_arms.append(rotate_axis(combine_meshes([arm_body, arm_flange, arm_rib_t, arm_rib_b]), "z", math.radians(deg)))
    # Inter-arm stiffening gusset webs on the 4 cardinal sides (0°, 90°, 180°, 270°)
    cardinal_webs = [
        rotate_axis(chamfered_box(0.018, 0.056, 0.052, bevel=0.004, center=(0.110, 0.0, 0.0)), "z", i * 0.5 * math.pi)
        for i in range(4)
    ]
    meshes["xhub_chassis"] = combine_meshes([hub_core] + rad_arms + cardinal_webs)

    # Aerospace instrumentation crown dome + 12-bolt flange ring + central IMU/sensor turret
    hub_top_cap = revolved_solid([
        (0.088, 0.048),
        (0.086, 0.056),
        (0.078, 0.062),
        (0.058, 0.063),
        (0.046, 0.066),
        (0.036, 0.067),
        (0.0,   0.067),
    ], n_seg=48, cap_top=False)
    hub_bolts = hex_bolt_circle(0.074, 12, 0.0048, 0.055, 0.066, with_washer=True)
    hub_bezels = [
        rotate_axis(chamfered_box(0.028, 0.014, 0.006, bevel=0.001, center=(0.056, 0.0, 0.063)), "z", math.radians(deg))
        for deg in (45.0, -135.0, -45.0, 135.0)
    ]
    meshes["xhub_trim"] = combine_meshes([hub_top_cap, hub_bolts] + hub_bezels)

    # X-Branch Limbs (0.24 m upper with grip collar at 0.13 m, 0.22 m forearm with ISO tool tip)
    xup_h, xup_c, xup_s = harmonic_joint_parts(0.039, 0.036, cap_side=1.0, axis="y")
    xup_m, xup_t = contoured_arm_boom_x(0.24, 0.034, 0.029, width_ratio=0.86, has_grip_collar=True, grip_x=0.13)
    meshes["xbranch_upper_24"] = combine_meshes([xup_h, xup_m])
    meshes["xbranch_upper_24_cap"] = xup_c
    meshes["xbranch_upper_24_trim"] = combine_meshes([xup_s, xup_t])

    xfo_h, xfo_c, xfo_s = harmonic_joint_parts(0.033, 0.032, cap_side=1.0, axis="y")
    xfo_m, xfo_t = contoured_arm_boom_x(0.22, 0.028, 0.023, width_ratio=0.86, has_grip_collar=False)
    xee_fb, xee_ft = iso_tool_flange_z(0.028, 0.208, 0.228, n_bolts=6)
    xee_fb = rotate_axis(xee_fb, "y", 0.5 * math.pi)
    xee_ft = rotate_axis(xee_ft, "y", 0.5 * math.pi)
    meshes["xbranch_forearm_22"] = combine_meshes([xfo_h, xfo_m, xee_fb])
    meshes["xbranch_forearm_22_cap"] = xfo_c
    meshes["xbranch_forearm_22_trim"] = combine_meshes([xfo_s, xfo_t, xee_ft])

    return meshes


# ============================================================================
# Public Entry Points: Generate & Cache All Meshes to Disk
# ============================================================================
def ensure_meshes(force_rebuild: bool = False) -> str:
    """
    Ensures all realistic binary STL meshes exist in `mujoco_sim/topo_assets/meshes/`.
    Returns the absolute path to the meshes directory.
    """
    mesh_dir = get_mesh_dir()
    os.makedirs(mesh_dir, exist_ok=True)
    stamp_path = os.path.join(mesh_dir, ".mesh_version")

    if not force_rebuild and os.path.isfile(stamp_path):
        try:
            with open(stamp_path, "r", encoding="utf-8") as f:
                if f.read().strip() == MESH_VERSION:
                    stl_files = [fn for fn in os.listdir(mesh_dir) if fn.endswith(".stl")]
                    if len(stl_files) >= 40:
                        return mesh_dir
        except OSError:
            pass

    all_meshes: Dict[str, np.ndarray] = {}
    all_meshes.update(build_carrier_robot_meshes())
    all_meshes.update(build_shared_hardware_meshes())
    all_meshes.update(build_target_robot_meshes())

    for name, tris in all_meshes.items():
        save_binary_stl(os.path.join(mesh_dir, f"{name}.stl"), tris)

    with open(stamp_path, "w", encoding="utf-8") as f:
        f.write(MESH_VERSION + "\n")

    return mesh_dir


def load_mesh_assets() -> Dict[str, bytes]:
    """
    Loads all generated STL meshes into a filename -> bytes dict suitable for
    `mujoco.MjModel.from_xml_string(xml_str, assets=load_mesh_assets())`.
    """
    mesh_dir = ensure_meshes()
    assets: Dict[str, bytes] = {}
    for fn in os.listdir(mesh_dir):
        if fn.endswith(".stl"):
            with open(os.path.join(mesh_dir, fn), "rb") as f:
                assets[fn] = f.read()
    return assets


if __name__ == "__main__":
    out = ensure_meshes(force_rebuild=True)
    files = sorted(fn for fn in os.listdir(out) if fn.endswith(".stl"))
    total_kb = sum(os.path.getsize(os.path.join(out, fn)) for fn in files) / 1024.0
    print(f"Generated {len(files)} industrial STL meshes ({total_kb:.1f} KB) in {out}")
