#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mesh_generator.py
High-detail procedural industrial CAD mesh generator (binary STL) using pure NumPy.

Generates realistic multi-part robot arm links, harmonic-drive joint housings,
beveled castings, corrugated cable dress packs, parallel servo gripper fingers,
quick-change electro-mechanical couplers, machined calibration payloads, and
the industrial parts staging workstation into `mujoco_sim/topo_assets/meshes/`.
"""

import math
import os
import struct
from typing import Dict, List, Sequence, Tuple

import numpy as np

MESH_VERSION = "v1.0"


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
    n = tris.shape[0]
    v0 = tris[:, 0, :]
    v1 = tris[:, 1, :]
    v2 = tris[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    # Filter degenerate triangles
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
# Parametric CAD Solid Builders
# ============================================================================
def revolved_solid(rz_profile: Sequence[Tuple[float, float]], n_seg: int = 40,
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


def loft_rings_z(rings_xy: Sequence[np.ndarray], z_vals: Sequence[float],
                 cap_bottom: bool = True, cap_top: bool = True) -> np.ndarray:
    """
    Lofts a closed manifold solid through matching-length 2D CCW rings along Z.
    """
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


def cylinder_z(radius: float, z0: float, z1: float, bevel: float = 0.002, n_seg: int = 36) -> np.ndarray:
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
                    phase: float = 0.0) -> np.ndarray:
    """Creates a ring of hex/socket-head cap screws around Z."""
    parts = []
    bolt_proto = cylinder_z(bolt_r, z0, z1, bevel=bolt_r * 0.18, n_seg=6)
    for i in range(n_bolts):
        a = phase + 2.0 * math.pi * i / n_bolts
        parts.append(translate(bolt_proto, (circle_r * math.cos(a), circle_r * math.sin(a), 0.0)))
    return combine_meshes(parts)


def corrugated_tube(path_pts: np.ndarray, r_base: float, r_rib: float,
                    n_ribs: int = 18, n_seg: int = 16) -> np.ndarray:
    """Generates a realistic ribbed industrial cable dress-pack hose along a 3D centerline."""
    # Resample path densely for ribs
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


def contoured_arm_boom_x(length: float, r_start: float, r_end: float,
                         width_ratio: float = 0.82, has_grip_collar: bool = False,
                         grip_x: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds a realistic cast/machined tapered robot arm boom extending along +X from 0 to `length`.
    Returns (main_shell_mesh, trim_collar_mesh).
    """
    n_c = 5
    xs = [
        0.02,
        length * 0.14,
        length * 0.24,
        length * 0.50,
        length * 0.78,
        length * 0.88,
        length - 0.02,
    ]
    rings = []
    for x in xs:
        u = np.clip(x / max(length, 1e-4), 0.0, 1.0)
        r = r_start * (1.0 - u) + r_end * u
        # Subtle waist taper in mid-section like cast industrial robotics arms
        waist = 1.0 - 0.10 * math.sin(math.pi * u)
        hy = r * width_ratio * waist
        hz = r * 1.04 * waist
        # Slightly flared collars near joint bosses
        if u < 0.16 or u > 0.84:
            hy *= 1.08
            hz *= 1.08
        rings.append(rounded_rect_ring(hy, hz, min(hy, hz) * 0.65, n_corner=n_c))

    # Loft along Z then rotate so Z -> +X (rotate Y by +pi/2: (x,y,z)->(z,y,-x))
    boom_z = loft_rings_z(rings, xs)
    main_parts = [rotate_axis(boom_z, "y", 0.5 * math.pi)]

    # Side reinforcement ribs (machined spine plates on ±Y)
    rib_len = length * 0.56
    rib_x = length * 0.50
    rib_h = 0.5 * (r_start + r_end) * 0.42
    rib_y = 0.5 * (r_start + r_end) * width_ratio * 0.90
    rib_plate = chamfered_box(rib_len, 0.006, rib_h, bevel=0.002)
    main_parts.append(translate(rib_plate, (rib_x, rib_y, 0.0)))
    main_parts.append(translate(rib_plate, (rib_x, -rib_y, 0.0)))

    trim_parts = []
    # Dark elastomer seal collars near start and end
    for sx_pos, rad in [(length * 0.13, r_start * 0.98), (length * 0.87, r_end * 0.98)]:
        ring = revolved_solid([
            (rad * 0.88, -0.007),
            (rad * 1.01, -0.004),
            (rad * 1.01,  0.004),
            (rad * 0.88,  0.007),
        ], n_seg=32)
        trim_parts.append(translate(rotate_axis(ring, "y", 0.5 * math.pi), (sx_pos, 0.0, 0.0)))

    # Dedicated knurled/grooved grip collar where the large carrier gripper clamps
    if has_grip_collar:
        gx = grip_x if grip_x is not None else length * 0.50
        u_g = gx / max(length, 1e-4)
        rg = (r_start * (1.0 - u_g) + r_end * u_g) * 0.96
        prof = [
            (rg * 0.88, -0.032),
            (rg * 1.06, -0.028),
            (rg * 1.06, -0.018),
            (rg * 0.98, -0.014),
            (rg * 1.05, -0.008),
            (rg * 1.05,  0.008),
            (rg * 0.98,  0.014),
            (rg * 1.06,  0.018),
            (rg * 1.06,  0.028),
            (rg * 0.88,  0.032),
        ]
        collar = revolved_solid(prof, n_seg=36)
        trim_parts.append(translate(rotate_axis(collar, "y", 0.5 * math.pi), (gx, 0.0, 0.0)))

    return combine_meshes(main_parts), combine_meshes(trim_parts)


def harmonic_joint_parts(radius: float, half_len: float, cap_side: float = 1.0,
                         axis: str = "y") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Creates a realistic 3-part harmonic-drive actuator joint:
      - housing: brushed machined aluminum barrel with chamfered flanges
      - cap: domed anodized motor end-cap with recessed bolt circle
      - seal: dark elastomer o-ring collar & bolts
    Centered at origin along `axis` ('x', 'y', or 'z').
    """
    # Build along Z, then orient to requested axis
    h_prof = [
        (radius * 0.88, -half_len),
        (radius * 1.00, -half_len + 0.006),
        (radius * 1.00,  half_len * 0.72),
        (radius * 0.94,  half_len * 0.78),
        (radius * 0.94,  half_len * 0.88),
    ]
    housing = revolved_solid(h_prof, n_seg=40)

    c_prof = [
        (radius * 0.95, half_len * 0.86),
        (radius * 0.98, half_len * 0.94),
        (radius * 0.98, half_len * 1.08),
        (radius * 0.84, half_len * 1.24),
        (radius * 0.56, half_len * 1.30),
        (0.0,           half_len * 1.31),
    ]
    cap = revolved_solid(c_prof, n_seg=40, cap_top=False)

    s_prof = [
        (radius * 0.93, half_len * 0.72),
        (radius * 1.02, half_len * 0.76),
        (radius * 1.02, half_len * 0.86),
        (radius * 0.93, half_len * 0.89),
    ]
    seal_ring = revolved_solid(s_prof, n_seg=40)
    bolts = hex_bolt_circle(radius * 0.72, 6, radius * 0.075, half_len * 1.20, half_len * 1.30)
    seal = combine_meshes([seal_ring, bolts])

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


# ============================================================================
# 1. Large Heavy-Duty 6-DOF Industrial Assembly Robot Meshes (KUKA/ABB-Class)
# ============================================================================
def build_carrier_robot_meshes() -> Dict[str, np.ndarray]:
    meshes: Dict[str, np.ndarray] = {}

    # 1a. Heavy bolted base plate + gusseted cast-iron riser (Z = 0 -> 0.42 m)
    base_plate = revolved_solid([
        (0.285, 0.000),
        (0.285, 0.032),
        (0.265, 0.044),
        (0.215, 0.044),
        (0.205, 0.095),
        (0.180, 0.115),
        (0.172, 0.365),
        (0.192, 0.382),
        (0.192, 0.415),
        (0.176, 0.420),
    ], n_seg=48)
    # 6 radial structural gusset ribs around pedestal
    gussets = []
    for i in range(6):
        a = i * math.pi / 3.0
        g = chamfered_box(0.085, 0.024, 0.24, bevel=0.004, center=(0.195, 0.0, 0.16))
        gussets.append(rotate_axis(g, "z", a))
    # Rear junction / power cabinet box on base
    jbox = chamfered_box(0.13, 0.18, 0.18, bevel=0.008, center=(-0.21, 0.0, 0.16))
    meshes["carrier_base_body"] = combine_meshes([base_plate, jbox] + gussets)

    # Dark trim: anchor bolts + slewing bearing ring
    base_bolts = hex_bolt_circle(0.250, 12, 0.012, 0.030, 0.052)
    slew_ring = revolved_solid([
        (0.182, 0.388), (0.200, 0.394), (0.200, 0.416), (0.182, 0.422)
    ], n_seg=48)
    meshes["carrier_base_trim"] = combine_meshes([base_bolts, slew_ring])

    # 1b. Rotating Shoulder Turret (origin at J1: Z=0.42, J2 shoulder pivot at (+0.18, 0, +0.26))
    # Sculpted industrial turret with offset twin cheeks + rear counterbalance servo cylinder
    turret_base = revolved_solid([
        (0.175, 0.00), (0.190, 0.02), (0.190, 0.095), (0.168, 0.125)
    ], n_seg=44)
    # Tapered forward-swept main casting connecting (0,0,0.08) to shoulder (+0.18, 0, 0.26)
    t_rings = [
        rounded_rect_ring(0.165, 0.140, 0.055, n_corner=5, cx=0.00, cy=0.0),
        rounded_rect_ring(0.185, 0.142, 0.050, n_corner=5, cx=0.05, cy=0.0),
        rounded_rect_ring(0.170, 0.135, 0.045, n_corner=5, cx=0.12, cy=0.0),
        rounded_rect_ring(0.130, 0.125, 0.042, n_corner=5, cx=0.17, cy=0.0),
    ]
    turret_cast = loft_rings_z(t_rings, [0.07, 0.16, 0.25, 0.34])
    # Shoulder clevis side cheeks at (+0.18, ±0.115, 0.26)
    cheek_l = chamfered_box(0.21, 0.055, 0.21, bevel=0.014, center=(0.175, 0.115, 0.26))
    cheek_r = chamfered_box(0.21, 0.055, 0.21, bevel=0.014, center=(0.175, -0.115, 0.26))
    # Rear counterbalance / pneumatic balancing cylinder
    counterwt = chamfered_box(0.20, 0.22, 0.18, bevel=0.022, center=(-0.15, 0.0, 0.19))
    meshes["carrier_turret_body"] = combine_meshes([turret_base, turret_cast, cheek_l, cheek_r, counterwt])

    # Dark trim on turret: J2 drive motor housing on right side + cooling fins + J1 seal
    j2_motor = rotate_axis(revolved_solid([
        (0.088, 0.135), (0.092, 0.145), (0.092, 0.235), (0.078, 0.250), (0.0, 0.252)
    ], n_seg=36, cap_top=False), "x", 0.5 * math.pi)
    j2_motor = translate(j2_motor, (0.18, 0.0, 0.26))
    j2_cap_l = translate(rotate_axis(cylinder_z(0.082, 0.130, 0.162, bevel=0.008, n_seg=36), "x", -0.5 * math.pi), (0.18, 0.0, 0.26))
    j2_bolts = translate(rotate_axis(hex_bolt_circle(0.062, 8, 0.007, 0.158, 0.168), "x", -0.5 * math.pi), (0.18, 0.0, 0.26))
    rear_plate = chamfered_box(0.025, 0.16, 0.12, bevel=0.004, center=(-0.25, 0.0, 0.19))
    meshes["carrier_turret_trim"] = combine_meshes([j2_motor, j2_cap_l, j2_bolts, rear_plate])

    # 1c. Heavy Sculpted Upper Arm (extends along +Z from 0.0 to 0.82 m)
    ua_rings = [
        rounded_rect_ring(0.115, 0.082, 0.036, n_corner=5),
        rounded_rect_ring(0.112, 0.080, 0.034, n_corner=5),
        rounded_rect_ring(0.098, 0.074, 0.030, n_corner=5),
        rounded_rect_ring(0.086, 0.068, 0.026, n_corner=5),
        rounded_rect_ring(0.080, 0.065, 0.025, n_corner=5),
        rounded_rect_ring(0.092, 0.072, 0.028, n_corner=5),
    ]
    ua_main = loft_rings_z(ua_rings, [-0.04, 0.10, 0.28, 0.56, 0.72, 0.85])
    # Sculpted top & bottom joint boss hubs (along Y)
    sh_boss = rotate_axis(cylinder_z(0.102, -0.085, 0.085, bevel=0.008, n_seg=40), "x", -0.5 * math.pi)
    el_boss = translate(rotate_axis(cylinder_z(0.086, -0.078, 0.078, bevel=0.008, n_seg=40), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    # External I-beam twin side flanges (industrial cast look)
    flange_f = chamfered_box(0.028, 0.158, 0.58, bevel=0.005, center=(0.082, 0.0, 0.42))
    flange_b = chamfered_box(0.028, 0.158, 0.58, bevel=0.005, center=(-0.082, 0.0, 0.42))
    meshes["carrier_upper_body"] = combine_meshes([ua_main, sh_boss, el_boss, flange_f, flange_b])

    # Dark anodized recessed side pockets & joint covers on upper arm
    pocket_l = chamfered_box(0.105, 0.012, 0.48, bevel=0.004, center=(0.0, 0.075, 0.42))
    pocket_r = chamfered_box(0.105, 0.012, 0.48, bevel=0.004, center=(0.0, -0.075, 0.42))
    el_cap_l = translate(rotate_axis(cylinder_z(0.068, 0.074, 0.096, bevel=0.006, n_seg=36), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    el_cap_r = translate(rotate_axis(cylinder_z(0.068, -0.096, -0.074, bevel=0.006, n_seg=36), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    el_bolts = translate(rotate_axis(hex_bolt_circle(0.052, 6, 0.006, 0.092, 0.102), "x", -0.5 * math.pi), (0.0, 0.0, 0.82))
    meshes["carrier_upper_trim"] = combine_meshes([pocket_l, pocket_r, el_cap_l, el_cap_r, el_bolts])

    # 1d. Elbow Gearbox & Forearm Base (origin at J3; J4 roll axis at (+0.34, 0, +0.10))
    # Rear counterbalance motor + cast offset elbow gearbox
    eb_rings = [
        rounded_rect_ring(0.088, 0.082, 0.030, n_corner=5, cx=0.00, cy=0.00),
        rounded_rect_ring(0.090, 0.084, 0.030, n_corner=5, cx=0.00, cy=0.04),
        rounded_rect_ring(0.082, 0.080, 0.028, n_corner=5, cx=0.00, cy=0.09),
        rounded_rect_ring(0.072, 0.072, 0.026, n_corner=5, cx=0.00, cy=0.10),
    ]
    # Note: loft along Z then rotate Y +pi/2 maps (x, y, z) -> (z, y, -x), so cy -> y, cx -> -z!
    eb_rings_x = [
        rounded_rect_ring(0.092, 0.084, 0.030, n_corner=5, cx=-0.04, cy=0.0),
        rounded_rect_ring(0.096, 0.088, 0.032, n_corner=5, cx=-0.06, cy=0.0),
        rounded_rect_ring(0.082, 0.080, 0.030, n_corner=5, cx=-0.095, cy=0.0),
        rounded_rect_ring(0.072, 0.072, 0.030, n_corner=5, cx=-0.10, cy=0.0),
    ]
    eb_cast = rotate_axis(loft_rings_z(eb_rings_x, [-0.14, 0.06, 0.22, 0.34]), "y", 0.5 * math.pi)
    eb_yoke = rotate_axis(cylinder_z(0.088, -0.095, 0.095, bevel=0.008, n_seg=36), "x", -0.5 * math.pi)
    meshes["carrier_elbow_body"] = combine_meshes([eb_cast, eb_yoke])

    # Dark trim: rear inline servo motors (J4/J5/J6 rear drive pack) + cable saddle
    rear_motor = translate(rotate_axis(revolved_solid([
        (0.068, -0.30), (0.074, -0.28), (0.074, -0.13), (0.082, -0.12), (0.082, -0.10)
    ], n_seg=32), "y", 0.5 * math.pi), (0.0, 0.0, 0.09))
    j3_motor = rotate_axis(cylinder_z(0.072, 0.088, 0.175, bevel=0.008, n_seg=32), "x", -0.5 * math.pi)
    collar_j4 = translate(rotate_axis(revolved_solid([
        (0.066, 0.31), (0.076, 0.32), (0.076, 0.342), (0.066, 0.348)
    ], n_seg=36), "y", 0.5 * math.pi), (0.0, 0.0, 0.10))
    meshes["carrier_elbow_trim"] = combine_meshes([rear_motor, j3_motor, collar_j4])

    # 1e. Forearm Roll Tube (origin at J4; J5 wrist pitch at (+0.44, 0, 0))
    fa_tube = rotate_axis(revolved_solid([
        (0.068, 0.00),
        (0.072, 0.02),
        (0.068, 0.12),
        (0.058, 0.34),
        (0.056, 0.40),
    ], n_seg=40), "y", 0.5 * math.pi)
    # Wrist pitch clevis ears at X = 0.38 -> 0.46
    ear_l = chamfered_box(0.11, 0.026, 0.095, bevel=0.007, center=(0.415, 0.056, 0.0))
    ear_r = chamfered_box(0.11, 0.026, 0.095, bevel=0.007, center=(0.415, -0.056, 0.0))
    meshes["carrier_forearm_body"] = combine_meshes([fa_tube, ear_l, ear_r])

    # Corrugated black industrial cable dress pack arcing gracefully along top of forearm!
    hose_pts = np.array([
        [0.01, 0.00, 0.092],
        [0.10, 0.00, 0.118],
        [0.22, 0.00, 0.122],
        [0.33, 0.00, 0.104],
        [0.41, 0.00, 0.080],
    ], dtype=np.float32)
    hose = corrugated_tube(hose_pts, r_base=0.021, r_rib=0.026, n_ribs=16, n_seg=14)
    clamp1 = chamfered_box(0.026, 0.065, 0.055, bevel=0.004, center=(0.09, 0.0, 0.090))
    clamp2 = chamfered_box(0.026, 0.065, 0.050, bevel=0.004, center=(0.31, 0.0, 0.082))
    j5_cap_l = translate(rotate_axis(cylinder_z(0.044, 0.065, 0.082, bevel=0.004, n_seg=30), "x", -0.5 * math.pi), (0.44, 0.0, 0.0))
    j5_cap_r = translate(rotate_axis(cylinder_z(0.044, -0.082, -0.065, bevel=0.004, n_seg=30), "x", -0.5 * math.pi), (0.44, 0.0, 0.0))
    meshes["carrier_forearm_trim"] = combine_meshes([hose, clamp1, clamp2, j5_cap_l, j5_cap_r])

    # 1f. Compact Wrist Pitch Housing (origin at J5; J6 roll at (+0.14, 0, 0))
    wp_hub = rotate_axis(cylinder_z(0.046, -0.042, 0.042, bevel=0.005, n_seg=32), "x", -0.5 * math.pi)
    wp_neck = rotate_axis(revolved_solid([
        (0.044, 0.02), (0.042, 0.10), (0.048, 0.125), (0.048, 0.138)
    ], n_seg=32), "y", 0.5 * math.pi)
    meshes["carrier_wrist_body"] = combine_meshes([wp_hub, wp_neck])

    # 1g. Wrist Tool Flange + Heavy-Duty 2-Finger Parallel Servo Gripper (origin at J6; TCP at (+0.22, 0, 0))
    flange = rotate_axis(revolved_solid([
        (0.052, 0.000), (0.052, 0.018), (0.046, 0.024), (0.046, 0.036)
    ], n_seg=36), "y", 0.5 * math.pi)
    # Servo gripper main actuator block (X = 0.034 -> 0.118, Y = ±0.095, Z = ±0.042)
    grip_block = chamfered_box(0.084, 0.195, 0.078, bevel=0.007, center=(0.076, 0.0, 0.0))
    # Linear guide rails on front face
    rail_t = chamfered_box(0.014, 0.184, 0.014, bevel=0.002, center=(0.122, 0.0, 0.024))
    rail_b = chamfered_box(0.014, 0.184, 0.014, bevel=0.002, center=(0.122, 0.0, -0.024))
    meshes["carrier_gripper_body"] = combine_meshes([flange, grip_block])
    meshes["carrier_gripper_rails"] = combine_meshes([rail_t, rail_b])

    # Left Finger (+Y side): origin at finger slider (X=0.126, Y=0 in finger body frame; TCP at X=0.220 -> dx=0.094)
    # Finger carriage block + stepped CNC alloy arm reaching forward to X=0.115
    f_carriage = chamfered_box(0.024, 0.030, 0.062, bevel=0.003, center=(0.012, 0.016, 0.0))
    f_stem = chamfered_box(0.078, 0.018, 0.042, bevel=0.003, center=(0.054, 0.016, 0.0))
    f_tip = chamfered_box(0.048, 0.014, 0.048, bevel=0.003, center=(0.094, 0.011, 0.0))
    finger_l = combine_meshes([f_carriage, f_stem, f_tip])
    meshes["carrier_finger_l"] = finger_l
    meshes["carrier_finger_r"] = mirror_axis(finger_l, 1)

    # High-friction grooved dark rubber grip pads on inner jaw faces (facing Y=0)
    pad_base = chamfered_box(0.052, 0.008, 0.050, bevel=0.0015, center=(0.094, 0.004, 0.0))
    pad_ribs = [
        chamfered_box(0.006, 0.003, 0.046, bevel=0.0005, center=(0.076 + k * 0.009, 0.0005, 0.0))
        for k in range(5)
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

    # Target Pedestal Base Plate + 8 bolts
    ped_plate = revolved_solid([
        (0.145, 0.000), (0.145, 0.018), (0.132, 0.026), (0.096, 0.026), (0.088, 0.044)
    ], n_seg=44)
    ped_bolts = hex_bolt_circle(0.120, 8, 0.008, 0.016, 0.030)
    meshes["target_pedestal_base"] = combine_meshes([ped_plate, ped_bolts])

    # Short riser (UR: Z = 0.026 -> 0.125)
    meshes["target_pedestal_short"] = revolved_solid([
        (0.086, 0.024), (0.078, 0.045), (0.076, 0.105), (0.086, 0.118), (0.086, 0.128)
    ], n_seg=44)

    # Tall riser (Dual-Branch / X-Shape: Z = 0.026 -> 0.35)
    tall_col = revolved_solid([
        (0.092, 0.024), (0.084, 0.055), (0.078, 0.315), (0.090, 0.335), (0.090, 0.352)
    ], n_seg=44)
    tall_ribs = [
        rotate_axis(chamfered_box(0.036, 0.014, 0.12, bevel=0.002, center=(0.098, 0.0, 0.085)), "z", i * 0.5 * math.pi)
        for i in range(4)
    ]
    meshes["target_pedestal_tall"] = combine_meshes([tall_col] + tall_ribs)

    # Quick-change electro-mechanical docking coupler (along Z, height ~0.028 m)
    # Female socket ring (cyan anodized locking collar + alignment chamfers)
    meshes["coupler_ring"] = revolved_solid([
        (0.036, -0.014),
        (0.046, -0.010),
        (0.046,  0.006),
        (0.041,  0.014),
        (0.035,  0.014),
    ], n_seg=36)
    # Dark inner pogo-pin face & alignment pins
    c_face = cylinder_z(0.036, -0.012, 0.012, bevel=0.002, n_seg=32)
    c_pins = hex_bolt_circle(0.028, 4, 0.0035, 0.010, 0.020)
    meshes["coupler_core"] = combine_meshes([c_face, c_pins])

    # Realistic 5kg Machined Calibration Payload Canister (centered at 0, radius ~0.055 m)
    meshes["payload_canister"] = revolved_solid([
        (0.036, -0.058),
        (0.054, -0.048),
        (0.054, -0.018),
        (0.048, -0.012),
        (0.048,  0.012),
        (0.054,  0.018),
        (0.054,  0.048),
        (0.036,  0.058),
    ], n_seg=40)
    meshes["payload_band"] = revolved_solid([
        (0.049, -0.012), (0.055, -0.010), (0.055, 0.010), (0.049, 0.012)
    ], n_seg=40)

    # Industrial Extruded-Aluminum Parts Staging Table (0.64m x 0.44m, top surface at Z = 0.46 m)
    tx, ty, th = 0.64, 0.44, 0.46
    leg = chamfered_box(0.042, 0.042, th - 0.026, bevel=0.004)
    legs = [
        translate(leg, (sx * (tx * 0.5 - 0.045), sy * (ty * 0.5 - 0.045), (th - 0.026) * 0.5))
        for sx in (-1, 1) for sy in (-1, 1)
    ]
    # Cross stretchers
    rail_x1 = chamfered_box(tx - 0.08, 0.034, 0.034, bevel=0.003, center=(0.0,  ty * 0.5 - 0.045, 0.14))
    rail_x2 = chamfered_box(tx - 0.08, 0.034, 0.034, bevel=0.003, center=(0.0, -ty * 0.5 + 0.045, 0.14))
    rail_y1 = chamfered_box(0.034, ty - 0.08, 0.034, bevel=0.003, center=( tx * 0.5 - 0.045, 0.0, 0.14))
    rail_y2 = chamfered_box(0.034, ty - 0.08, 0.034, bevel=0.003, center=(-tx * 0.5 + 0.045, 0.0, 0.14))
    foot = cylinder_z(0.036, 0.0, 0.014, bevel=0.002, n_seg=20)
    feet = [
        translate(foot, (sx * (tx * 0.5 - 0.045), sy * (ty * 0.5 - 0.045), 0.0))
        for sx in (-1, 1) for sy in (-1, 1)
    ]
    meshes["staging_table_frame"] = combine_meshes(legs + feet + [rail_x1, rail_x2, rail_y1, rail_y2])
    meshes["staging_table_top"] = chamfered_box(tx, ty, 0.028, bevel=0.005, center=(0.0, 0.0, th - 0.014))

    # CNC V-block docking cradle mounted on top of staging table (origin at table top surface Z=0)
    c_base = chamfered_box(0.18, 0.14, 0.016, bevel=0.003, center=(0.0, 0.0, 0.008))
    # Two raised V-block stanchions at X = ±0.06
    st1 = chamfered_box(0.024, 0.11, 0.072, bevel=0.003, center=(-0.058, 0.0, 0.044))
    st2 = chamfered_box(0.024, 0.11, 0.072, bevel=0.003, center=( 0.058, 0.0, 0.044))
    # Side guide jaws forming cradle slot
    jaw_l = chamfered_box(0.14, 0.016, 0.036, bevel=0.003, center=(0.0,  0.052, 0.078))
    jaw_r = chamfered_box(0.14, 0.016, 0.036, bevel=0.003, center=(0.0, -0.052, 0.078))
    meshes["staging_cradle"] = combine_meshes([c_base, st1, st2, jaw_l, jaw_r])

    return meshes


# ============================================================================
# 3. Target Modular Robot Meshes (Scene 0 UR, Scene 1 Dual-Branch, Scene 2 X-Shape)
# ============================================================================
def build_target_robot_meshes() -> Dict[str, np.ndarray]:
    meshes: Dict[str, np.ndarray] = {}

    # ---- Scene 0: UR-Style 6-DOF Arm ----
    # J1 Shoulder Pan (Z axis, cap on +Z)
    j1_h, j1_c, j1_s = harmonic_joint_parts(0.062, 0.060, cap_side=1.0, axis="z")
    # Lateral shoulder bridge along +Y (0.02 -> 0.125)
    sh_bridge = rotate_axis(revolved_solid([
        (0.052, 0.015), (0.050, 0.065), (0.054, 0.125)
    ], n_seg=36), "x", -0.5 * math.pi)
    meshes["ur_l1_housing"] = combine_meshes([j1_h, sh_bridge])
    meshes["ur_l1_cap"] = j1_c
    meshes["ur_l1_seal"] = j1_s

    # J2 Shoulder Lift (Y axis, cap on +Y) + Upper Boom (0.40 m along +X) + Elbow step (-0.11 m along Y)
    j2_h, j2_c, j2_s = harmonic_joint_parts(0.060, 0.055, cap_side=1.0, axis="y")
    u_boom, u_trim = contoured_arm_boom_x(0.40, 0.046, 0.041, width_ratio=0.92, has_grip_collar=False)
    elbow_step = translate(
        rotate_axis(revolved_solid([
            (0.044, -0.105), (0.042, -0.05), (0.046, 0.025)
        ], n_seg=36), "x", -0.5 * math.pi),
        (0.40, 0.0, 0.0),
    )
    meshes["ur_l2_housing"] = combine_meshes([j2_h, u_boom, elbow_step])
    meshes["ur_l2_cap"] = j2_c
    meshes["ur_l2_seal"] = combine_meshes([j2_s, u_trim])

    # J3 Elbow (Y axis, cap on -Y) + Forearm Boom (0.34 m along +X) + Wrist step (+0.085 m along Y)
    j3_h, j3_c, j3_s = harmonic_joint_parts(0.052, 0.048, cap_side=-1.0, axis="y")
    f_boom, f_trim = contoured_arm_boom_x(0.34, 0.039, 0.034, width_ratio=0.92, has_grip_collar=False)
    wrist_step = translate(
        rotate_axis(revolved_solid([
            (0.036, -0.015), (0.034, 0.040), (0.038, 0.086)
        ], n_seg=34), "x", -0.5 * math.pi),
        (0.34, 0.0, 0.0),
    )
    meshes["ur_l3_housing"] = combine_meshes([j3_h, f_boom, wrist_step])
    meshes["ur_l3_cap"] = j3_c
    meshes["ur_l3_seal"] = combine_meshes([j3_s, f_trim])

    # Dockable 3-DOF UR Orthogonal Wrist (Link 4 along +Y 0.095, Link 5 along -Z 0.095, Link 6 along +Y 0.095)
    # Link 4: machined barrel along +Y with dedicated central rubberized grip collar at Y = 0.048
    l4_barrel = rotate_axis(revolved_solid([
        (0.040, -0.020), (0.038, 0.012), (0.035, 0.030), (0.035, 0.066), (0.040, 0.082), (0.040, 0.105)
    ], n_seg=36), "x", -0.5 * math.pi)
    # Knuckle at Y=0.095 along Z
    j5_h, j5_c, j5_s = harmonic_joint_parts(0.038, 0.034, cap_side=1.0, axis="z")
    j5_h = translate(j5_h, (0.0, 0.095, 0.0))
    j5_c = translate(j5_c, (0.0, 0.095, 0.0))
    j5_s = translate(j5_s, (0.0, 0.095, 0.0))
    # Grip collar around Link 4 at Y = 0.048
    l4_grip = translate(rotate_axis(revolved_solid([
        (0.035, -0.022), (0.039, -0.018), (0.039, -0.008), (0.036, -0.005),
        (0.039,  0.005), (0.039,  0.018), (0.035,  0.022),
    ], n_seg=36), "x", -0.5 * math.pi), (0.0, 0.048, 0.0))
    meshes["ur_l4_housing"] = combine_meshes([l4_barrel, j5_h])
    meshes["ur_l4_cap"] = j5_c
    meshes["ur_l4_seal"] = combine_meshes([j5_s, l4_grip])

    # Link 5: along -Z (0 to -0.095) + knuckle at Z=-0.095 along Y
    l5_barrel = revolved_solid([
        (0.035, -0.100), (0.033, -0.080), (0.032, -0.020), (0.036, 0.022)
    ], n_seg=34)
    j6_h, j6_c, j6_s = harmonic_joint_parts(0.035, 0.032, cap_side=-1.0, axis="y")
    j6_h = translate(j6_h, (0.0, 0.0, -0.095))
    j6_c = translate(j6_c, (0.0, 0.0, -0.095))
    j6_s = translate(j6_s, (0.0, 0.0, -0.095))
    meshes["ur_l5_housing"] = combine_meshes([l5_barrel, j6_h])
    meshes["ur_l5_cap"] = j6_c
    meshes["ur_l5_seal"] = j6_s

    # Link 6: along +Y (0 to +0.095) + precision ISO-9409 tool flange
    l6_body = rotate_axis(revolved_solid([
        (0.033, 0.000), (0.031, 0.015), (0.029, 0.070), (0.036, 0.082), (0.036, 0.094)
    ], n_seg=36), "x", -0.5 * math.pi)
    l6_bolts = rotate_axis(hex_bolt_circle(0.026, 6, 0.003, 0.092, 0.098), "x", -0.5 * math.pi)
    meshes["ur_l6_housing"] = l6_body
    meshes["ur_l6_trim"] = l6_bolts

    # ---- Scene 1: Dual-Branch Y-Tree Robot ----
    # Waist yaw turret
    t0_h, _, t0_s = harmonic_joint_parts(0.072, 0.048, cap_side=1.0, axis="z")
    meshes["torso_yaw_housing"] = t0_h
    meshes["torso_yaw_trim"] = t0_s

    # Sculpted beveled industrial dual-arm torso chassis (Z = 0.0 -> 0.30, Y = ±0.135)
    t_rings = [
        rounded_rect_ring(0.070, 0.090, 0.024, n_corner=5),
        rounded_rect_ring(0.084, 0.132, 0.030, n_corner=5),
        rounded_rect_ring(0.088, 0.152, 0.032, n_corner=5),
        rounded_rect_ring(0.076, 0.138, 0.028, n_corner=5),
    ]
    torso_core = loft_rings_z(t_rings, [0.01, 0.11, 0.24, 0.31])
    # Chest & back beveled armor plates
    chest = chamfered_box(0.024, 0.19, 0.17, bevel=0.006, center=(0.084, 0.0, 0.18))
    back = chamfered_box(0.028, 0.18, 0.18, bevel=0.006, center=(-0.086, 0.0, 0.17))
    meshes["torso_chassis"] = combine_meshes([torso_core, chest, back])

    # Machined shoulder yoke spanning Y = -0.215 to +0.215 at Z = 0.24
    yoke = translate(rotate_axis(revolved_solid([
        (0.046, -0.215), (0.044, -0.14), (0.048, -0.10), (0.048, 0.10), (0.044, 0.14), (0.046, 0.215)
    ], n_seg=36), "x", -0.5 * math.pi), (0.0, 0.0, 0.24))
    # Rear cooling heatsink fins on torso back
    fins = [chamfered_box(0.016, 0.13, 0.010, bevel=0.001, center=(-0.102, 0.0, 0.11 + k * 0.024)) for k in range(6)]
    meshes["torso_yoke"] = yoke
    meshes["torso_trim"] = combine_meshes(fins)

    # Dual-Branch Arm Joints & Contoured Limbs (0.26 m upper, 0.24 m forearm)
    sh_h, sh_c, sh_s = harmonic_joint_parts(0.044, 0.042, cap_side=1.0, axis="y")
    meshes["branch_sh_housing"] = sh_h
    meshes["branch_sh_cap"] = sh_c
    meshes["branch_sh_seal"] = sh_s

    up26_m, up26_t = contoured_arm_boom_x(0.26, 0.038, 0.033, width_ratio=0.86, has_grip_collar=True, grip_x=0.13)
    sh_ball = rotate_axis(cylinder_z(0.042, -0.042, 0.042, bevel=0.008, n_seg=32), "y", 0.5 * math.pi)
    meshes["branch_upper_26"] = combine_meshes([sh_ball, up26_m])
    meshes["branch_upper_26_trim"] = up26_t

    el_h, el_c, el_s = harmonic_joint_parts(0.037, 0.036, cap_side=1.0, axis="y")
    fo24_m, fo24_t = contoured_arm_boom_x(0.24, 0.032, 0.026, width_ratio=0.86, has_grip_collar=False)
    ee24_flange = translate(rotate_axis(revolved_solid([
        (0.026, -0.014), (0.032, -0.008), (0.032, 0.006), (0.024, 0.012)
    ], n_seg=30), "y", 0.5 * math.pi), (0.24, 0.0, 0.0))
    meshes["branch_forearm_24"] = combine_meshes([el_h, fo24_m, ee24_flange])
    meshes["branch_forearm_24_cap"] = el_c
    meshes["branch_forearm_24_trim"] = combine_meshes([el_s, fo24_t])

    # ---- Scene 2: X-Shape 4-Branch Robot ----
    # Octagonal machined central X-Hub with 4 radial sockets at ±45°, ±135° (radius 0.14 m)
    oct_angles = np.linspace(math.pi / 8.0, 2.0 * math.pi + math.pi / 8.0, 8, endpoint=False)
    oct_r_out = np.column_stack([0.118 * np.cos(oct_angles), 0.118 * np.sin(oct_angles)]).astype(np.float32)
    oct_r_in = oct_r_out * 0.90
    hub_core = loft_rings_z([oct_r_in, oct_r_out, oct_r_out, oct_r_in], [-0.052, -0.040, 0.040, 0.052])
    # 4 radial structural mounting arms reaching to r = 0.132 m
    rad_arms = []
    for deg in (45.0, -135.0, -45.0, 135.0):
        arm = chamfered_box(0.115, 0.068, 0.068, bevel=0.008, center=(0.082, 0.0, 0.0))
        rad_arms.append(rotate_axis(arm, "z", math.radians(deg)))
    meshes["xhub_chassis"] = combine_meshes([hub_core] + rad_arms)

    hub_top_cap = revolved_solid([
        (0.088, 0.050), (0.082, 0.062), (0.064, 0.066), (0.0, 0.066)
    ], n_seg=36, cap_top=False)
    hub_bolts = hex_bolt_circle(0.074, 8, 0.0055, 0.056, 0.066)
    meshes["xhub_trim"] = combine_meshes([hub_top_cap, hub_bolts])

    # X-Branch Limbs (0.24 m upper with grip collar at 0.13 m, 0.22 m forearm)
    xup_h, xup_c, xup_s = harmonic_joint_parts(0.039, 0.036, cap_side=1.0, axis="y")
    xup_m, xup_t = contoured_arm_boom_x(0.24, 0.034, 0.029, width_ratio=0.86, has_grip_collar=True, grip_x=0.13)
    meshes["xbranch_upper_24"] = combine_meshes([xup_h, xup_m])
    meshes["xbranch_upper_24_cap"] = xup_c
    meshes["xbranch_upper_24_trim"] = combine_meshes([xup_s, xup_t])

    xfo_h, xfo_c, xfo_s = harmonic_joint_parts(0.033, 0.032, cap_side=1.0, axis="y")
    xfo_m, xfo_t = contoured_arm_boom_x(0.22, 0.028, 0.023, width_ratio=0.86, has_grip_collar=False)
    xee_flange = translate(rotate_axis(revolved_solid([
        (0.024, -0.012), (0.029, -0.006), (0.029, 0.006), (0.022, 0.012)
    ], n_seg=28), "y", 0.5 * math.pi), (0.22, 0.0, 0.0))
    meshes["xbranch_forearm_22"] = combine_meshes([xfo_h, xfo_m, xee_flange])
    meshes["xbranch_forearm_22_cap"] = xfo_c
    meshes["xbranch_forearm_22_trim"] = combine_meshes([xfo_s, xfo_t])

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
