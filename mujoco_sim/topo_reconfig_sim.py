#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
topo_reconfig_sim.py (v7 — Local MuJoCo Full Modeling & Control + Remote RDL RNEA/CRBA/ABA Benchmark)

Architecture:
  - Local MuJoCo (1 kHz Physics & Closed-Loop Control Thread):
      * Owns complete physical modeling (native nested kinematic tree + optional 3-DOF
        docking coupler compliance) and complete closed-loop computed-torque control
        (SO(3) orientation law for spherical base + PD+FF for revolute joints via
        `mujoco.mj_inverse`).
      * Runs smoothly and independently regardless of remote RDL connection state or RTT.
  - Remote C++ RDL Server (Asynchronous Background Benchmark Thread):
      * Receives exact synchronized MuJoCo snapshots `(q, qd, qdd_mj, tau_mj, gravity)`
        plus topology metadata (`scene_id`, `installed_module_mask`, `topology_flags`, etc.).
      * Runs ONLY the three pure rigid-body dynamics algorithms:
          1. RNEA : tau_rnea = M(q)*qdd + C(q,qd)*qd + g(q) + D*qd
          2. CRBA : M(q) (active_dof x active_dof)
          3. ABA  : qdd_aba = M(q)^{-1} * (tau - D*qd - C(q,qd)*qd - g(q))
      * Compares all 3 algorithm outputs against the EXACT same MuJoCo snapshot ground truth:
          - RNEA error : ||tau_RDL - tau_MJ||_2 (Nm)
          - CRBA error : ||M_RDL   - M_MJ||_F   (kg*m^2)
          - ABA  error : ||qdd_RDL - qdd_MJ||_2 (rad/s^2)
      * Tracks per-algorithm Avg / Median / P99 / WCET microsecond timing statistics.

Usage:
  pip install mujoco numpy PyQt5 PyOpenGL
  python3 topo_reconfig_sim.py --transport udp --host 127.0.0.1 --port 5600 --scene 2 --flex realistic
  python3 topo_reconfig_sim.py --transport tcp --host <remote_ip> --port 5600 --scene 2 --flex rigid
"""

import sys
import os
import time
import json
import math
import struct
import socket
import ctypes
import threading
import argparse
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import mujoco

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from topo_assets import (
    SCENE_UR_SERIAL,
    SCENE_DUAL_BRANCH,
    SCENE_X_QUAD_BRANCH,
    SCENE_DISPLAY_NAMES,
    FLEX_PRESETS,
    FLEX_DISPLAY_NAMES,
    load_mesh_assets,
    build_scene_xml,
    get_scene_assembly_spec,
    CarrierAssemblyController,
)

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QPushButton, QLabel, QLineEdit, QComboBox, QCheckBox,
        QGroupBox, QOpenGLWidget, QFileDialog, QMessageBox, QSizePolicy, QSplitter, QSlider
    )
    from PyQt5.QtCore import QTimer, Qt, QPointF, QRectF
    from PyQt5.QtGui import QSurfaceFormat, QPainter, QColor, QPen, QBrush, QFont, QPainterPath
    QT_BINDING = "PyQt5"
except ImportError:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QPushButton, QLabel, QLineEdit, QComboBox, QCheckBox,
        QGroupBox, QFileDialog, QMessageBox, QSizePolicy, QSplitter, QSlider
    )
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    from PySide6.QtCore import QTimer, Qt, QPointF, QRectF
    from PySide6.QtGui import QSurfaceFormat, QPainter, QColor, QPen, QBrush, QFont, QPainterPath
    QT_BINDING = "PySide6"

from OpenGL.GL import glClearColor, glClear, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT


sys.setswitchinterval(0.0005)
if sys.platform == "win32":
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass


# ============================================================================
# 1. Binary Protocol Constants (Strictly Matching v7 topo_protocol.hpp)
# ============================================================================
MAGIC_SIM_TO_RDL = 0x52444C54  # "RDLT"
MAGIC_RDL_TO_SIM = 0x544C4452  # "TLDR"
MAX_NQ = 12
MAX_NV = 11

SIM_TO_RDL_FMT = "<IQdIIIIdd3d12d11d11d11d"   # 436 bytes
RDL_TO_SIM_FMT = "<IQIIIIIII11d11d121d13d"    # 1288 bytes
SIM_TO_RDL_SIZE = struct.calcsize(SIM_TO_RDL_FMT)
RDL_TO_SIM_SIZE = struct.calcsize(RDL_TO_SIM_FMT)

TOPO_FLAG_DOCKED_MODULE    = (1 << 0)
TOPO_FLAG_LOCK_FAULT_JOINT = (1 << 1)
TOPO_FLAG_PAYLOAD_ATTACHED = (1 << 2)
TOPO_FLAG_RECONFIG_ENABLED = (1 << 3)
TOPO_FLAG_SPACE_0G_MODE    = (1 << 4)


def _fmt_err(val: float) -> str:
    if val == 0.0:
        return "0.00e+00"
    if val < 1e-2:
        return f"{val:.2e}"
    return f"{val:.4f}"


def _fmt_us(val: float) -> str:
    if val < 10.0:
        return f"{val:.2f}"
    return f"{val:.1f}"


def _nice_ceil(val: float, min_val: float = 0.5) -> float:
    """Rounds val up to a clean 1 / 1.5 / 2 / 2.5 / 4 / 5 / 8 / 10 * 10^k axis bound."""
    v = max(float(val), float(min_val))
    exp = math.floor(math.log10(v))
    base = 10.0 ** exp
    norm = v / base
    for step in (1.0, 1.5, 2.0, 2.5, 4.0, 5.0, 8.0, 10.0):
        if norm <= step + 1e-9:
            return step * base
    return 10.0 * base


def _fmt_axis_val(val: float, signed: bool = False) -> str:
    """Formats numeric axis tick values concisely and cleanly (supports down to 1e-18)."""
    if abs(val) < 1e-20:
        return "0"
    av = abs(val)
    sign = "+" if (signed and val > 0) else ("-" if val < 0 else "")
    if av >= 100.0:
        return f"{sign}{av:.0f}"
    if av >= 10.0:
        return f"{sign}{av:.0f}" if abs(av - round(av)) < 1e-6 else f"{sign}{av:.1f}"
    if av >= 1.0:
        return f"{sign}{av:.0f}" if abs(av - round(av)) < 1e-6 else f"{sign}{av:.1f}"
    if av >= 0.01:
        return f"{sign}{av:.2f}".rstrip("0").rstrip(".")
    exp = math.floor(math.log10(av))
    mant = av / (10.0 ** exp)
    if abs(mant - round(mant)) < 1e-6:
        return f"{sign}{int(round(mant))}e{exp}"
    return f"{sign}{mant:.1f}e{exp}"


def _stats_summary(samples: deque) -> Tuple[float, float, float, float]:
    """Returns (avg, median, p99, max) in us."""
    if not samples:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.asarray(samples, dtype=np.float64)
    return (
        float(np.mean(arr)),
        float(np.median(arr)),
        float(np.percentile(arr, 99)),
        float(np.max(arr)),
    )


# ============================================================================
# 2. SO(3) Rotation, Quaternion & Smooth C2 Trajectory Math Helpers
# ============================================================================
def min_jerk(s: float) -> Tuple[float, float, float]:
    s = float(np.clip(s, 0.0, 1.0))
    s2 = s * s
    s3 = s2 * s
    s4 = s3 * s
    s5 = s4 * s
    return (
        10.0 * s3 - 15.0 * s4 + 6.0 * s5,
        30.0 * s2 - 60.0 * s3 + 30.0 * s4,
        60.0 * s - 180.0 * s2 + 120.0 * s3,
    )


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    n = float(np.linalg.norm(q))
    return (q / n) if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def log_so3(R: np.ndarray) -> np.ndarray:
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    cos_th = float(np.clip(0.5 * (tr - 1.0), -1.0, 1.0))
    th = math.acos(cos_th)
    v = np.array([0.5 * (R[2, 1] - R[1, 2]), 0.5 * (R[0, 2] - R[2, 0]), 0.5 * (R[1, 0] - R[0, 1])], dtype=np.float64)
    if th < 1e-5:
        return v
    st = math.sin(th)
    return v * (th / st) if abs(st) > 1e-8 else v


def quat_angle_deg(q: np.ndarray) -> float:
    w = abs(float(q[0]))
    v = float(math.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]))
    return math.degrees(2.0 * math.atan2(v, max(w, 1e-12)))


def mat_to_euler_zyx(R: np.ndarray) -> np.ndarray:
    st = float(np.clip(-R[2, 0], -1.0, 1.0))
    th = math.asin(st)
    phi = math.atan2(float(R[2, 1]), float(R[2, 2]))
    psi = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return np.array([phi, th, psi], dtype=np.float64)


def euler_zyx_to_quat_vel_acc(
    eta: np.ndarray, eta_d: np.ndarray, eta_dd: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    phi, th, psi = float(eta[0]), float(eta[1]), float(eta[2])
    dphi, dth, _ = float(eta_d[0]), float(eta_d[1]), float(eta_d[2])

    R = rot_z(psi) @ rot_y(th) @ rot_x(phi)
    q = mat_to_quat(R)

    sp, cp = math.sin(phi), math.cos(phi)
    st, ct = math.sin(th), math.cos(th)
    E = np.array([
        [1.0,  0.0, -st],
        [0.0,   cp,  sp * ct],
        [0.0,  -sp,  cp * ct],
    ], dtype=np.float64)
    dE = np.array([
        [0.0,  0.0,         -ct * dth],
        [0.0, -sp * dphi,    cp * ct * dphi - sp * st * dth],
        [0.0, -cp * dphi,   -sp * ct * dphi - cp * st * dth],
    ], dtype=np.float64)
    omega = E @ eta_d
    alpha = E @ eta_dd + dE @ eta_d
    return q, omega, alpha


# ============================================================================
# 3. Dual-Mode Raw UDP (Local/LAN) & Raw TCP (Remote) Transport Client
# ============================================================================
class RdlTransportClient:
    """Supports both Raw UDP (local/LAN) and Raw TCP (remote, TCP_NODELAY)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.transport = "udp"
        self.host = "127.0.0.1"
        self.port = 5600
        self.sock: Optional[socket.socket] = None
        self.connected = False
        self.last_rtt_ms = 0.0
        self.last_error = ""

    def connect(self, transport: str, host: str, port: int) -> Tuple[bool, str]:
        self.disconnect()
        self.transport = transport.lower()
        self.host = host.strip()
        self.port = int(port)

        with self.lock:
            try:
                if self.transport == "tcp":
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    s.settimeout(1.5)
                    s.connect((self.host, self.port))
                    s.settimeout(0.15)
                    self.sock = s
                    self.connected = True
                    self.last_error = ""
                    return True, f"TCP connected to {self.host}:{self.port}"
                else:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    s.settimeout(0.03)
                    self.sock = s
                    self.connected = True
                    self.last_error = ""
                    return True, f"UDP ready for {self.host}:{self.port}"
            except Exception as exc:
                self.sock = None
                self.connected = False
                self.last_error = str(exc)
                return False, f"Connect failed: {exc}"

    def disconnect(self):
        with self.lock:
            self._close_sock_unlocked()

    def _close_sock_unlocked(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None
        self.connected = False

    def _drain_udp_unlocked(self):
        """Non-blockingly flushes any stale delayed UDP replies before sending a new request."""
        if self.sock is None or self.transport != "udp":
            return
        prev_timeout = self.sock.gettimeout()
        try:
            self.sock.setblocking(False)
            for _ in range(32):
                try:
                    self.sock.recvfrom(4096)
                except (BlockingIOError, socket.timeout, OSError):
                    break
        finally:
            self.sock.settimeout(prev_timeout if prev_timeout is not None else 0.05)

    def _recv_exact_tcp_unlocked(self, n_bytes: int, deadline: float) -> bytes:
        """Reads exactly n_bytes from TCP stream before deadline; raises ConnectionError on stall/EOF."""
        chunks = []
        rem = n_bytes
        while rem > 0:
            rem_t = deadline - time.perf_counter()
            if rem_t <= 0.0:
                raise ConnectionError("TCP reply deadline exceeded (resetting stream to prevent desync)")
            self.sock.settimeout(min(0.15, rem_t))
            try:
                chunk = self.sock.recv(rem)
            except socket.timeout:
                continue
            if not chunk:
                raise ConnectionError("Remote TCP peer closed connection")
            chunks.append(chunk)
            rem -= len(chunk)
        return b"".join(chunks)

    def exchange(self, tx_bytes: bytes, expected_seq: Optional[int] = None) -> Optional[dict]:
        with self.lock:
            if not self.connected or self.sock is None:
                return None

            t0 = time.perf_counter()
            try:
                if self.transport == "tcp":
                    # Generous 500 ms deadline so remote LAN/WiFi/rebuild jitter never falsely drops frames.
                    # If any stale reply is still in the TCP stream (ack_seq < expected_seq), consume and
                    # discard it cleanly; if framing breaks or deadline expires, close socket so auto-reconnect
                    # restores a clean synchronized TCP stream instead of getting permanently off-by-1.
                    deadline = t0 + 0.50
                    self.sock.settimeout(0.50)
                    self.sock.sendall(tx_bytes)
                    vals = None
                    for _ in range(8):
                        raw = self._recv_exact_tcp_unlocked(RDL_TO_SIM_SIZE, deadline)
                        cand = struct.unpack(RDL_TO_SIM_FMT, raw)
                        if cand[0] != MAGIC_RDL_TO_SIM:
                            raise ConnectionError("TCP framing magic mismatch (resetting stream)")
                        if expected_seq is None or cand[1] == expected_seq:
                            vals = cand
                            break
                        if cand[1] > expected_seq:
                            raise ConnectionError(f"TCP sequence overrun ({cand[1]} > {expected_seq})")
                        # cand[1] < expected_seq: older delayed reply on stream; read next aligned frame
                    if vals is None:
                        raise ConnectionError("TCP failed to resynchronize ack_seq")
                else:
                    # Flush any stale datagrams from prior timeouts/scene switches, then match expected_seq
                    self._drain_udp_unlocked()
                    self.sock.sendto(tx_bytes, (self.host, self.port))
                    deadline = t0 + 0.12
                    vals = None
                    while True:
                        rem_t = deadline - time.perf_counter()
                        if rem_t <= 0.0:
                            return None
                        self.sock.settimeout(min(0.05, rem_t))
                        raw, _ = self.sock.recvfrom(4096)
                        if len(raw) != RDL_TO_SIM_SIZE:
                            continue
                        cand = struct.unpack(RDL_TO_SIM_FMT, raw)
                        if cand[0] != MAGIC_RDL_TO_SIM:
                            continue
                        if expected_seq is None or cand[1] == expected_seq:
                            vals = cand
                            break
                    if vals is None:
                        return None

                self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0

                return {
                    "ack_seq": vals[1],
                    "applied_scene_id": vals[2],
                    "active_dof": vals[3],
                    "applied_epoch": vals[4],
                    "applied_flags": vals[5],
                    "applied_module_mask": vals[6],
                    "rt_drop_count": vals[7],
                    "rt_heap_allocs": vals[8],
                    "tau_rnea": np.array(vals[9:20], dtype=np.float64),
                    "qdd_aba":  np.array(vals[20:31], dtype=np.float64),
                    "M":        np.array(vals[31:152], dtype=np.float64).reshape(MAX_NV, MAX_NV),
                    "t_rnea_us":      vals[152],
                    "t_rnea_avg_us":  vals[153],
                    "t_rnea_wcet_us": vals[154],
                    "t_crba_us":      vals[155],
                    "t_crba_avg_us":  vals[156],
                    "t_crba_wcet_us": vals[157],
                    "t_aba_us":       vals[158],
                    "t_aba_avg_us":   vals[159],
                    "t_aba_wcet_us":  vals[160],
                    "t_total_us":     vals[161],
                    "t_rebuild_us":   vals[162],
                    "t_rt_jitter_us": vals[163],
                    "t_rt_jitter_max_us": vals[164],
                }
            except socket.timeout:
                if self.transport == "tcp":
                    self.last_error = "TCP recv timeout (resetting stream)"
                    self._close_sock_unlocked()
                return None
            except Exception as exc:
                self.last_error = str(exc)
                if self.transport == "tcp":
                    self._close_sock_unlocked()
                return None


# ============================================================================
# 4. 0->11 DOF Topology Tree + CRBA M(q) Heatmap & 3-Algo Benchmark Oscilloscope
# ============================================================================
class TopologyAndMatrixWidget(QWidget):
    """Floating translucent HUD card drawing the live 0->11 DOF RDL Kinematic Tree & CRBA M(q).
    Scales all nodes, fonts, edges, and M(q) heatmap cells proportionally when resized.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAutoFillBackground(False)
        self.setMinimumSize(360, 185)
        self.scene_id = SCENE_UR_SERIAL
        self.active_dof = 0
        self.installed_mask = 0x000
        self.applied_mask = 0x000
        self.lock_fault = False
        self.payload_on = False
        self.reconfig_on = True
        self.M = np.zeros((MAX_NV, MAX_NV), dtype=np.float64)

    def update_state(self, scene_id: int, active_dof: int, installed_mask: int, applied_mask: int,
                     lock_fault: bool, payload_on: bool, reconfig_on: bool, M: np.ndarray):
        self.scene_id = scene_id
        self.active_dof = max(0, min(MAX_NV, int(active_dof)))
        self.installed_mask = int(installed_mask)
        self.applied_mask = int(applied_mask)
        self.lock_fault = lock_fault
        self.payload_on = payload_on
        self.reconfig_on = reconfig_on
        self.M = M
        self.update()

    def _is_inst(self, m_idx: int) -> bool:
        return bool(self.installed_mask & (1 << m_idx))

    def _is_modeled(self, m_idx: int) -> bool:
        return bool(self.applied_mask & (1 << m_idx))

    def _node_color(self, m_idx: int, is_fault_mod: bool = False, is_ball: bool = False) -> QColor:
        if not self._is_inst(m_idx):
            return QColor(245, 158, 11, 125)
        if is_fault_mod and self.lock_fault and self.reconfig_on:
            return QColor(148, 163, 184)
        if self._is_modeled(m_idx):
            if is_ball:
                return QColor(124, 58, 237)
            return QColor(16, 185, 129) if m_idx >= 3 else QColor(14, 165, 233)
        return QColor(239, 68, 68)

    def _draw_node_graph(self, p: QPainter, split_x: int, h: int, hdr_h: int, scale: float):
        col_base = QColor(71, 85, 105)

        if self.scene_id == SCENE_UR_SERIAL:
            title = "拓扑结构"
            i = [self._is_inst(k) for k in range(6)]
            nodes = [
                ("Base", 0.08, 0.54, col_base, False),
                ("J1",   0.21, 0.44 if i[0] else 0.72, self._node_color(0), False),
                ("J2",   0.34, 0.44 if i[1] else 0.72, self._node_color(1), False),
                ("J3",   0.47, 0.44 if i[2] else 0.72, self._node_color(2, True), i[2] and self.lock_fault and self.reconfig_on),
                ("J4",   0.61, 0.44 if i[3] else 0.72, self._node_color(3), False),
                ("J5",   0.76, 0.44 if i[4] else 0.72, self._node_color(4), False),
                ("J6",   0.91, 0.44 if i[5] else 0.72, self._node_color(5), False),
            ]
            edges = [(k, k + 1, i[k], self._node_color(k)) for k in range(6)]
            pay_anchor = 6 if i[5] else (3 if i[2] else -1)

        elif self.scene_id == SCENE_DUAL_BRANCH:
            title = "拓扑结构"
            i = [self._is_inst(k) for k in range(8)]
            nodes = [
                ("B",  0.08, 0.54, col_base, False),
                ("T1", 0.20, 0.54, self._node_color(0), False),
                ("T2", 0.33, 0.54, self._node_color(1), False),
                ("L1", 0.51, 0.25, self._node_color(2), False),
                ("L2", 0.70, 0.25, self._node_color(3), False),
                ("L3", 0.89, 0.25, self._node_color(4, True), i[4] and self.lock_fault and self.reconfig_on),
                ("R1", 0.51, 0.79, self._node_color(5), False),
                ("R2", 0.70, 0.79, self._node_color(6), False),
                ("R3", 0.89, 0.79, self._node_color(7), False),
            ]
            edges = [
                (0, 1, i[0], self._node_color(0)),
                (1, 2, i[1], self._node_color(1)),
                (2, 3, i[2], self._node_color(2)), (3, 4, i[3], self._node_color(3)), (4, 5, i[4], self._node_color(4)),
                (2, 6, i[5], self._node_color(5)), (6, 7, i[6], self._node_color(6)), (7, 8, i[7], self._node_color(7)),
            ]
            pay_anchor = 8 if i[7] else (5 if i[4] else -1)

        else:
            title = "拓扑结构"
            i = [self._is_inst(k) for k in range(9)]
            hub_col = self._node_color(0, False, True) if i[0] else col_base
            hub_lbl = "SO3" if i[0] else "Base"
            nodes = [
                (hub_lbl, 0.50, 0.52, hub_col, False),
                ("A1",    0.34, 0.35, self._node_color(1), False),
                ("A2",    0.17, 0.19, self._node_color(2, True), i[2] and self.lock_fault and self.reconfig_on),
                ("B1",    0.66, 0.70, self._node_color(3), False),
                ("B2",    0.83, 0.85, self._node_color(4), False),
                ("C1",    0.66, 0.35, self._node_color(5), False),
                ("C2",    0.83, 0.19, self._node_color(6), False),
                ("D1",    0.34, 0.70, self._node_color(7), False),
                ("D2",    0.17, 0.85, self._node_color(8), False),
            ]
            edges = [
                (0, 1, i[1], self._node_color(1)), (1, 2, i[2], self._node_color(2)),
                (0, 3, i[3], self._node_color(3)), (3, 4, i[4], self._node_color(4)),
                (0, 5, i[5], self._node_color(5)), (5, 6, i[6], self._node_color(6)),
                (0, 7, i[7], self._node_color(7)), (7, 8, i[8], self._node_color(8)),
            ]
            pay_anchor = 6 if i[6] else (2 if i[2] else -1)

        title_pt = int(round(max(9, min(14, 9.5 * min(1.45, scale)))))
        p.setPen(QColor(15, 23, 42))
        p.setFont(QFont("Sans", title_pt, QFont.Bold))
        p.drawText(QRectF(12.0, 1.0, split_x - 20.0, hdr_h), Qt.AlignLeft | Qt.AlignVCenter, title)

        r_base = max(12.0, min(25.0, 13.5 * scale))
        r_joint = max(10.0, min(21.0, 11.5 * scale))
        pad_x = max(16.0, r_base + 6.0)
        pad_top = hdr_h + max(10.0, r_joint * 0.7)
        pad_bot = max(18.0, r_joint + 8.0)
        avail_w = max(40.0, split_x - 2.0 * pad_x)
        avail_h = max(40.0, h - pad_top - pad_bot)

        pts = [QPointF(pad_x + nx * avail_w, pad_top + ny * avail_h) for _, nx, ny, _, _ in nodes]

        edge_w = max(2.2, min(4.2, 2.7 * scale))
        for u, v, is_solid, col in edges:
            if not is_solid:
                p.setPen(QPen(QColor(203, 213, 225), max(1.4, edge_w * 0.6), Qt.DotLine))
            else:
                p.setPen(QPen(col, edge_w))
            p.drawLine(pts[u], pts[v])

        if self.payload_on and pay_anchor >= 0:
            anc = pts[pay_anchor]
            r_pay = max(9.0, min(16.0, 9.5 * scale))
            dy_mag = r_joint + r_pay + 5.0
            dy = dy_mag if anc.y() < (pad_top + avail_h * 0.65) else -dy_mag
            pay_pt = QPointF(anc.x(), anc.y() + dy)
            pay_col = QColor(220, 38, 38) if self.reconfig_on else QColor(239, 68, 68, 130)
            p.setPen(QPen(pay_col, max(1.8, 2.2 * scale)))
            p.drawLine(anc, pay_pt)
            p.setBrush(QBrush(pay_col))
            p.drawEllipse(pay_pt, r_pay, r_pay)
            p.setPen(QColor(255, 255, 255))
            pay_pt_sz = int(round(max(6, min(10, 6.5 * scale))))
            p.setFont(QFont("Sans", pay_pt_sz, QFont.Bold))
            p.drawText(QRectF(pay_pt.x() - r_pay * 1.4, pay_pt.y() - r_pay, r_pay * 2.8, r_pay * 2.0), Qt.AlignCenter, "5kg")

        lbl_pt = int(round(max(7, min(12, 7.5 * scale))))
        lock_pt = int(round(max(6, min(10, 6.5 * scale))))
        for (lbl, _, _, col, is_locked), pt in zip(nodes, pts):
            p.setPen(QPen(QColor(30, 41, 59), max(1.2, 1.4 * scale)))
            p.setBrush(QBrush(col))
            r = r_base if lbl in ("SO3", "Base") else r_joint
            p.drawEllipse(pt, r, r)
            p.setPen(QColor(255, 255, 255))
            p.setFont(QFont("Sans", lbl_pt, QFont.Bold))
            p.drawText(QRectF(pt.x() - r * 1.5, pt.y() - r, r * 3.0, r * 2.0), Qt.AlignCenter, lbl)
            if is_locked:
                p.setPen(QColor(180, 83, 9))
                p.setFont(QFont("Sans", lock_pt, QFont.Bold))
                p.drawText(QRectF(pt.x() - 22.0, pt.y() - r - 14.0, 44.0, 13.0), Qt.AlignCenter, "LOCK")

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()

        scale = max(0.85, min(2.0, min(w / 560.0, h / 265.0)))
        hdr_h = int(round(max(24.0, min(34.0, 25.0 * min(1.35, scale)))))

        # Frosted-glass rounded HUD card over the 3D MuJoCo viewport
        card_rect = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
        card_path = QPainterPath()
        card_path.addRoundedRect(card_rect, 10.0, 10.0)
        p.fillPath(card_path, QColor(248, 250, 252, 236))

        # Subtle header band
        p.save()
        p.setClipPath(card_path)
        p.fillRect(QRectF(1.0, 1.0, w - 2.0, float(hdr_h)), QColor(226, 232, 240, 185))
        p.setPen(QPen(QColor(203, 213, 225, 210), 1.0))
        p.drawLine(QPointF(1.0, float(hdr_h + 1)), QPointF(w - 1.0, float(hdr_h + 1)))
        p.restore()

        p.setPen(QPen(QColor(148, 163, 184, 220), 1.5))
        p.drawPath(card_path)

        # Bottom-left diagonal resize grip indicator (drag corner or left/bottom edge to resize HUD)
        p.save()
        p.setPen(QPen(QColor(100, 116, 139, 200), 1.6))
        for offset in (6.0, 10.5, 15.0):
            p.drawLine(QPointF(4.0, h - 4.0 - offset), QPointF(4.0 + offset, h - 4.0))
        p.restore()

        split_x = int(w * 0.48)
        self._draw_node_graph(p, split_x, h, hdr_h, scale)

        p.setPen(QPen(QColor(203, 213, 225, 215), 1.0))
        p.drawLine(split_x, 8, split_x, h - 8)

        n = self.active_dof
        title_pt = int(round(max(9, min(14, 9.5 * min(1.45, scale)))))
        p.setPen(QColor(15, 23, 42))
        p.setFont(QFont("Sans", title_pt, QFont.Bold))
        stale_tag = "" if self.reconfig_on else " [FROZEN]"
        p.drawText(
            QRectF(split_x + 12.0, 1.0, w - split_x - 20.0, float(hdr_h)),
            Qt.AlignLeft | Qt.AlignVCenter,
            f"惯量矩阵: {n}x{n}{stale_tag}",
        )

        if n == 0:
            p.setPen(QColor(100, 116, 139))
            p.setFont(QFont("Sans", max(9, title_pt - 1)))
            p.drawText(QRectF(split_x + 12, hdr_h + 8, w - split_x - 24, h - hdr_h - 16),
                       Qt.AlignCenter, "Empty Base Pedestal (0-DOF)\nInstalling First Joint...")
            return

        grid_size = min(w - split_x - 24, h - hdr_h - 18)
        gx0 = split_x + 12 + max(0, (w - split_x - 24 - grid_size) // 2)
        gy0 = hdr_h + 9 + max(0, (h - hdr_h - 18 - grid_size) // 2)
        cell = grid_size / float(n)

        sub_M = self.M[:n, :n]
        vmax = max(0.05, float(np.max(np.abs(sub_M))))

        font_pt = max(6, min(14, int(round(cell * 0.32))))
        font_pt = 6 #min(font_pt, 12)  # Cap font size to avoid overflow in small cells
        p.setFont(QFont("Monospace", font_pt, QFont.Bold if cell >= 26 else QFont.Normal))

        for r in range(n):
            for c in range(n):
                val = float(sub_M[r, c])
                if abs(val) < 1e-6:
                    color = QColor(245, 247, 250)
                    ratio = 0.0
                else:
                    ratio = min(1.0, abs(val) / vmax)
                    if val > 0:
                        color = QColor(int(232 - 205 * ratio), int(244 - 115 * ratio), int(255 - 45 * ratio))
                    else:
                        color = QColor(int(255 - 25 * ratio), int(232 - 155 * ratio), int(232 - 155 * ratio))

                rect = QRectF(gx0 + c * cell, gy0 + r * cell, cell - 1, cell - 1)
                p.fillRect(rect, color)
                p.setPen(QColor(226, 232, 240))
                p.drawRect(rect)
                if cell >= 14:
                    p.setPen(QColor(15, 23, 42) if ratio < 0.62 else QColor(255, 255, 255))
                    if abs(val) < 1e-5:
                        txt = "0"
                    elif cell >= 30:
                        txt = f"{val:.2f}"
                    elif cell >= 19:
                        txt = f"{val:.1f}"
                    else:
                        txt = f"{val:.1f}" if abs(val) < 10.0 else f"{val:.0f}"
                    p.drawText(rect, Qt.AlignCenter, txt)


class VerificationWaveformWidget(QWidget):
    """
    3-Panel Remote RDL vs Local MuJoCo Benchmark Oscilloscope
    (Pure White Background, Stroke-Only Curves, Prominent X/Y Coordinate Axes):
      1. RNEA / CRBA / ABA Comparison Error Curves (Left Y: Err, Right Y: dM, X: t(s))
      2. Local MuJoCo Real-Time Active Joint Torques tau_i(t) (Left Y: Nm, X: t(s))
      3. Remote RDL Per-Algorithm Compute Timings: T_RNEA, T_CRBA, T_ABA (Left Y: us, X: t(s))
    """

    TORQUE_COLORS = [
        QColor(37, 99, 235),    # 0: Blue
        QColor(220, 38, 38),    # 1: Red
        QColor(22, 163, 74),    # 2: Green
        QColor(217, 119, 6),    # 3: Amber
        QColor(147, 51, 234),   # 4: Purple
        QColor(8, 145, 178),    # 5: Cyan
        QColor(219, 39, 119),   # 6: Pink
        QColor(101, 163, 13),   # 7: Lime
        QColor(234, 88, 12),    # 8: Orange
        QColor(79, 70, 229),    # 9: Indigo
        QColor(13, 148, 136),   # 10: Teal
    ]

    AXIS_COLOR = QColor(15, 23, 42)          # High-contrast deep slate/black for X & Y axes
    RIGHT_AXIS_COLOR = QColor(126, 34, 206)  # High-contrast purple for CRBA secondary Y-axis
    GRID_COLOR = QColor(203, 213, 225)       # Crisp dashed reference gridlines

    def __init__(self, max_pts: int = 320, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(240)
        self.max_pts = max_pts
        self._dt_default = 0.033
        self.time_hist = deque(
            np.linspace(-(max_pts - 1) * self._dt_default, 0.0, max_pts).tolist(),
            maxlen=max_pts,
        )
        self.err_rnea_hist = deque([0.0] * max_pts, maxlen=max_pts)
        self.err_crba_hist = deque([0.0] * max_pts, maxlen=max_pts)
        self.err_aba_hist  = deque([0.0] * max_pts, maxlen=max_pts)
        self.t_rnea_hist   = deque([0.0] * max_pts, maxlen=max_pts)
        self.t_crba_hist   = deque([0.0] * max_pts, maxlen=max_pts)
        self.t_aba_hist    = deque([0.0] * max_pts, maxlen=max_pts)
        self.event_markers = deque([0] * max_pts, maxlen=max_pts)
        self.tau_hists = [deque([0.0] * max_pts, maxlen=max_pts) for _ in range(MAX_NV)]
        self.active_v_indices: List[int] = []
        self.dof_labels: List[str] = [f"J{i+1}" for i in range(MAX_NV)]
        self.cur_flex_deg = 0.0

    def set_dof_labels(self, labels: List[str]):
        self.dof_labels = list(labels)

    def push_sample(self, err_rnea: float, err_crba: float, err_aba: float,
                    t_rnea_us: float, t_crba_us: float, t_aba_us: float,
                    flex_deg: float, tau_mj: np.ndarray, active_v_indices: List[int],
                    is_topo_event: bool, sim_time: Optional[float] = None):
        if sim_time is not None:
            self.time_hist.append(float(sim_time))
        else:
            self.time_hist.append(float(self.time_hist[-1]) + self._dt_default)
        self.err_rnea_hist.append(float(err_rnea))
        self.err_crba_hist.append(float(err_crba))
        self.err_aba_hist.append(float(err_aba))
        self.t_rnea_hist.append(float(t_rnea_us))
        self.t_crba_hist.append(float(t_crba_us))
        self.t_aba_hist.append(float(t_aba_us))
        self.cur_flex_deg = float(flex_deg)
        self.event_markers.append(1 if is_topo_event else 0)
        self.active_v_indices = list(active_v_indices)
        for v_i in range(MAX_NV):
            val = float(tau_mj[v_i]) if v_i < len(tau_mj) else 0.0
            self.tau_hists[v_i].append(val)
        self.update()

    def clear(self):
        self.time_hist.clear()
        self.time_hist.extend(
            np.linspace(-(self.max_pts - 1) * self._dt_default, 0.0, self.max_pts).tolist()
        )
        for dq in (self.err_rnea_hist, self.err_crba_hist, self.err_aba_hist,
                   self.t_rnea_hist, self.t_crba_hist, self.t_aba_hist, self.event_markers):
            dq.clear()
            dq.extend([0] * self.max_pts)
        for dq in self.tau_hists:
            dq.clear()
            dq.extend([0.0] * self.max_pts)
        self.active_v_indices = []
        self.cur_flex_deg = 0.0
        self.update()

    def _draw_event_markers(self, p: QPainter, plot: QRectF, n: int):
        p.save()
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(245, 158, 11, 165), 1.2, Qt.DashLine))
        for idx, mk in enumerate(self.event_markers):
            if mk:
                x = plot.left() + (idx / float(n - 1)) * plot.width()
                p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
        p.restore()

    @staticmethod
    def _draw_arrow_up(p: QPainter, tip: QPointF, color: QColor, size: float = 5.0):
        p.save()
        path = QPainterPath()
        path.moveTo(tip)
        path.lineTo(tip.x() - size * 0.58, tip.y() + size * 1.45)
        path.lineTo(tip.x() + size * 0.58, tip.y() + size * 1.45)
        path.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(color))
        p.drawPath(path)
        p.restore()

    @staticmethod
    def _draw_arrow_right(p: QPainter, tip: QPointF, color: QColor, size: float = 5.0):
        p.save()
        path = QPainterPath()
        path.moveTo(tip)
        path.lineTo(tip.x() - size * 1.45, tip.y() - size * 0.58)
        path.lineTo(tip.x() - size * 1.45, tip.y() + size * 0.58)
        path.closeSubpath()
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(color))
        p.drawPath(path)
        p.restore()

    @staticmethod
    def _draw_rotated_label(p: QPainter, cx: float, cy: float, text: str, color: QColor, angle: float = -90.0):
        p.save()
        p.translate(cx, cy)
        p.rotate(angle)
        p.setPen(color)
        p.setFont(QFont("Sans", 7, QFont.Bold))
        p.drawText(QRectF(-34.0, -7.0, 68.0, 14.0), Qt.AlignCenter, text)
        p.restore()

    def _draw_axes_and_grid(
        self,
        p: QPainter,
        rect: QRectF,
        plot: QRectF,
        y_ticks: List[Tuple[float, str]],
        y_unit: str,
        x_unit: str = "t(s)",
        right_y_ticks: Optional[List[Tuple[float, str]]] = None,
        right_y_unit: str = "",
        zero_frac: Optional[float] = None,
    ):
        """
        Draws prominent high-contrast X & Y coordinate axes on a pure white plot
        with filled arrowheads, outward tick marks, dashed reference gridlines,
        rotated Y-axis unit labels, and bold numeric tick labels.
        """
        p.save()
        p.setBrush(Qt.NoBrush)

        # 1. Horizontal & vertical dashed gridlines inside plot area
        p.setPen(QPen(self.GRID_COLOR, 1.0, Qt.DashLine))
        for frac, _ in y_ticks:
            if 0.0 < frac < 1.0:
                gy = plot.bottom() - frac * plot.height()
                p.drawLine(QPointF(plot.left(), gy), QPointF(plot.right(), gy))
        p.drawLine(QPointF(plot.left(), plot.top()), QPointF(plot.right(), plot.top()))

        n_x_ticks = 5
        for k in range(1, n_x_ticks):
            fx = k / float(n_x_ticks - 1)
            gx = plot.left() + fx * plot.width()
            p.drawLine(QPointF(gx, plot.top()), QPointF(gx, plot.bottom()))

        # Emphasized y=0 horizontal baseline (for signed torque panel)
        if zero_frac is not None and 0.0 < zero_frac < 1.0:
            zy = plot.bottom() - zero_frac * plot.height()
            p.setPen(QPen(QColor(71, 85, 105), 1.4, Qt.DashLine))
            p.drawLine(QPointF(plot.left(), zy), QPointF(plot.right(), zy))

        # 2. Prominent solid Left Y-axis & Bottom X-axis with arrowheads
        p.setPen(QPen(self.AXIS_COLOR, 2.0))
        y_top_ext = max(rect.top() + 18.0, plot.top() - 5.0)
        p.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.left(), y_top_ext))
        self._draw_arrow_up(p, QPointF(plot.left(), y_top_ext - 2.0), self.AXIS_COLOR, size=4.6)

        if right_y_ticks:
            p.setPen(QPen(self.AXIS_COLOR, 2.0))
            p.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))
        else:
            x_right_ext = min(rect.right() - 28.0, plot.right() + 10.0)
            p.setPen(QPen(self.AXIS_COLOR, 2.0))
            p.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(x_right_ext, plot.bottom()))
            self._draw_arrow_right(p, QPointF(x_right_ext + 2.0, plot.bottom()), self.AXIS_COLOR, size=4.6)

        # 3. Left Y-axis ticks, bold tick numbers & rotated Y-axis unit label
        tick_pen = QPen(self.AXIS_COLOR, 1.6)
        p.setFont(QFont("Monospace", 7, QFont.Bold))
        lbl_x0 = rect.left() + 15.0
        lbl_w = max(24.0, plot.left() - lbl_x0 - 7.0)
        for frac, lbl in y_ticks:
            ty = plot.bottom() - frac * plot.height()
            p.setPen(tick_pen)
            p.drawLine(QPointF(plot.left() - 5.0, ty), QPointF(plot.left(), ty))
            p.setPen(self.AXIS_COLOR)
            p.drawText(
                QRectF(lbl_x0, ty - 6.5, lbl_w, 13.0),
                Qt.AlignRight | Qt.AlignVCenter,
                lbl,
            )

        if y_unit:
            self._draw_rotated_label(
                p, rect.left() + 9.0, 0.5 * (plot.top() + plot.bottom()),
                y_unit, self.AXIS_COLOR, angle=-90.0,
            )

        # 4. Optional Right Y-axis (purple, for CRBA ||dM||_F on Panel 1)
        if right_y_ticks:
            p.setPen(QPen(self.RIGHT_AXIS_COLOR, 1.9))
            p.drawLine(QPointF(plot.right(), plot.bottom()), QPointF(plot.right(), y_top_ext))
            self._draw_arrow_up(p, QPointF(plot.right(), y_top_ext - 2.0), self.RIGHT_AXIS_COLOR, size=4.4)

            p.setFont(QFont("Monospace", 7, QFont.Bold))
            r_lbl_w = max(22.0, rect.right() - plot.right() - 18.0)
            for frac, lbl in right_y_ticks:
                ty = plot.bottom() - frac * plot.height()
                p.setPen(QPen(self.RIGHT_AXIS_COLOR, 1.5))
                p.drawLine(QPointF(plot.right(), ty), QPointF(plot.right() + 4.5, ty))
                p.setPen(self.RIGHT_AXIS_COLOR)
                y_off = -10.5 if frac <= 0.01 else -6.5
                p.drawText(
                    QRectF(plot.right() + 6.5, ty + y_off, r_lbl_w, 12.0),
                    Qt.AlignLeft | Qt.AlignVCenter,
                    lbl,
                )
            if right_y_unit:
                self._draw_rotated_label(
                    p, rect.right() - 8.0, 0.5 * (plot.top() + plot.bottom()),
                    right_y_unit, self.RIGHT_AXIS_COLOR, angle=90.0,
                )

        # 5. Bottom X-axis ticks & bold simulation time labels
        t_left = float(self.time_hist[0]) if self.time_hist else -10.0
        t_right = float(self.time_hist[-1]) if self.time_hist else 0.0
        if t_right <= t_left + 1e-4:
            t_left = t_right - (self.max_pts - 1) * self._dt_default

        p.setFont(QFont("Monospace", 7, QFont.Bold))
        for k in range(n_x_ticks):
            fx = k / float(n_x_ticks - 1)
            tx = plot.left() + fx * plot.width()
            p.setPen(tick_pen)
            p.drawLine(QPointF(tx, plot.bottom()), QPointF(tx, plot.bottom() + 4.5))

            t_val = t_left + fx * (t_right - t_left)
            t_str = f"{t_val:.1f}" if abs(t_val) < 100.0 else f"{t_val:.0f}"
            p.setPen(self.AXIS_COLOR)
            if k == 0:
                align = Qt.AlignLeft | Qt.AlignVCenter
                lx0, lw = tx - 2.0, 44.0
            elif k == n_x_ticks - 1:
                align = Qt.AlignRight | Qt.AlignVCenter
                lx0, lw = tx - 42.0, 44.0
            else:
                align = Qt.AlignHCenter | Qt.AlignVCenter
                lx0, lw = tx - 24.0, 48.0
            p.drawText(QRectF(lx0, plot.bottom() + 4.5, lw, 13.0), align, t_str)

        # X-axis unit label
        p.setPen(self.AXIS_COLOR)
        p.setFont(QFont("Sans", 7, QFont.Bold))
        if right_y_ticks:
            p.drawText(
                QRectF(plot.right() + 4.0, plot.bottom() + 4.0, rect.right() - plot.right() - 6.0, 13.0),
                Qt.AlignRight | Qt.AlignVCenter,
                x_unit,
            )
        else:
            p.drawText(
                QRectF(plot.right() + 14.0, plot.bottom() - 6.5, rect.right() - plot.right() - 16.0, 13.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                x_unit,
            )
        p.restore()

    def _draw_multi_positive_panel(
        self,
        p: QPainter,
        rect: QRectF,
        title: str,
        curves: List[Tuple[deque, QColor, str, float]],
        y_unit: str,
        left_scale_max: float,
        log_exp_bounds: Optional[Tuple[int, int]] = None,
    ):
        p.save()
        p.fillRect(rect, QColor(255, 255, 255))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(186, 198, 214), 1.1))
        p.drawRect(rect)

        p.setFont(QFont("Sans", 9, QFont.Bold))
        p.setPen(QColor(15, 23, 42))
        p.drawText(int(rect.left() + 8), int(rect.top() + 14), title)

        # Inline legend on top-right
        p.setFont(QFont("Monospace", 8, QFont.Bold))
        rx = rect.right() - 8
        for _, col, lbl, _ in reversed(curves):
            tw = len(lbl) * 7 + 12
            rx -= tw
            p.setPen(col)
            p.drawText(int(rx), int(rect.top() + 14), lbl)

        left_m = 64.0
        right_m = 44.0
        top_m = 25.0
        bot_m = 19.0
        plot = QRectF(rect.left() + left_m, rect.top() + top_m,
                      rect.width() - left_m - right_m, rect.height() - top_m - bot_m)
        if not curves or len(curves[0][0]) < 2 or plot.height() <= 10 or plot.width() <= 20:
            p.restore()
            return

        if log_exp_bounds is not None:
            exp_min, exp_max = log_exp_bounds
            span = max(2, exp_max - exp_min)
            if plot.height() >= 76.0 and span == 4:
                y_ticks = [
                    (k / 4.0, f"1e{exp_min + k}") for k in range(5)
                ]
            else:
                exp_mid = (exp_min + exp_max) // 2
                y_ticks = [
                    (0.0, f"1e{exp_min}"),
                    (0.5, f"1e{exp_mid}"),
                    (1.0, f"1e{exp_max}"),
                ]
        elif plot.height() >= 76.0:
            y_ticks = [
                (0.0,  "0"),
                (0.25, _fmt_axis_val(0.25 * left_scale_max)),
                (0.5,  _fmt_axis_val(0.50 * left_scale_max)),
                (0.75, _fmt_axis_val(0.75 * left_scale_max)),
                (1.0,  _fmt_axis_val(left_scale_max)),
            ]
        else:
            y_ticks = [
                (0.0, "0"),
                (0.5, _fmt_axis_val(0.5 * left_scale_max)),
                (1.0, _fmt_axis_val(left_scale_max)),
            ]

        self._draw_axes_and_grid(
            p, rect, plot,
            y_ticks=y_ticks,
            y_unit=y_unit,
            x_unit="t(s)",
        )

        n = len(curves[0][0])
        self._draw_event_markers(p, plot, n)

        # Strictly stroke-only paths (Qt.NoBrush -> zero enclosed-area shading!)
        p.setBrush(Qt.NoBrush)
        for data, col, _, scale_max in curves:
            path = QPainterPath()
            if log_exp_bounds is not None:
                exp_min, exp_max = log_exp_bounds
                denom = float(max(1, exp_max - exp_min))
                for i, val in enumerate(data):
                    x = plot.left() + (i / float(n - 1)) * plot.width()
                    fv = float(val)
                    if fv <= 0.0:
                        frac = 0.0
                    else:
                        lv = math.log10(fv)
                        frac = max(0.0, min(1.0, (lv - exp_min) / denom))
                    y = plot.bottom() - frac * plot.height()
                    if i == 0:
                        path.moveTo(x, y)
                    else:
                        path.lineTo(x, y)
            else:
                s_max = max(1e-18, scale_max)
                for i, val in enumerate(data):
                    x = plot.left() + (i / float(n - 1)) * plot.width()
                    clamped = max(0.0, min(s_max, float(val)))
                    y = plot.bottom() - (clamped / s_max) * plot.height()
                    if i == 0:
                        path.moveTo(x, y)
                    else:
                        path.lineTo(x, y)
            p.setPen(QPen(col, 1.8))
            p.drawPath(path)
        p.restore()

    def _draw_torque_panel(self, p: QPainter, rect: QRectF):
        p.save()
        p.fillRect(rect, QColor(255, 255, 255))
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(186, 198, 214), 1.1))
        p.drawRect(rect)

        active = [v for v in self.active_v_indices if 0 <= v < MAX_NV]
        peak_abs = 5.0
        for v in active:
            dq = self.tau_hists[v]
            if dq:
                peak_abs = max(peak_abs, max(abs(min(dq)), abs(max(dq))))
        y_lim = _nice_ceil(peak_abs * 1.15, min_val=10.0)

        p.setFont(QFont("Sans", 9, QFont.Bold))
        p.setPen(QColor(15, 23, 42))
        p.drawText(int(rect.left() + 8), int(rect.top() + 14),
                   f"Joint Torques from RDL (Nm) | Flex:{self.cur_flex_deg:.2f}deg]")

        legend_y = int(rect.top() + 26)
        p.setFont(QFont("Monospace", 7, QFont.Bold))
        avail_w = max(100.0, rect.width() - 14.0)
        step_x = min(62.0, avail_w / max(1, len(active)))
        lx = rect.left() + 8
        for v in active:
            col = self.TORQUE_COLORS[v % len(self.TORQUE_COLORS)]
            lbl = self.dof_labels[v] if v < len(self.dof_labels) else f"J{v+1}"
            val_now = self.tau_hists[v][-1]
            entry = f"{lbl}:{val_now:+.1f}"
            p.setPen(col)
            if lx + 40 > rect.right() - 4:
                break
            p.drawText(int(lx), legend_y, entry)
            lx += step_x

        left_m = 64.0
        right_m = 44.0
        top_m = 36.0
        bot_m = 19.0
        plot = QRectF(rect.left() + left_m, rect.top() + top_m,
                      rect.width() - left_m - right_m, rect.height() - top_m - bot_m)
        if plot.height() <= 10 or plot.width() <= 20:
            p.restore()
            return

        if plot.height() >= 72.0:
            y_ticks = [
                (0.0,  _fmt_axis_val(-y_lim, signed=True)),
                (0.25, _fmt_axis_val(-0.5 * y_lim, signed=True)),
                (0.5,  "0"),
                (0.75, _fmt_axis_val(0.5 * y_lim, signed=True)),
                (1.0,  _fmt_axis_val(y_lim, signed=True)),
            ]
        else:
            y_ticks = [
                (0.0, _fmt_axis_val(-y_lim, signed=True)),
                (0.5, "0"),
                (1.0, _fmt_axis_val(y_lim, signed=True)),
            ]

        self._draw_axes_and_grid(
            p, rect, plot,
            y_ticks=y_ticks,
            y_unit="Nm",
            x_unit="t(s)",
            zero_frac=0.5,
        )

        mid_y = plot.top() + plot.height() * 0.5
        n = self.max_pts
        self._draw_event_markers(p, plot, n)

        if not active:
            p.setPen(QColor(100, 116, 139))
            p.setFont(QFont("Sans", 8, QFont.Bold))
            p.drawText(plot, Qt.AlignCenter, "Waiting for first joint installation (0-DOF)...")
            p.restore()
            return

        # Strictly stroke-only paths (Qt.NoBrush -> zero enclosed-area shading!)
        p.setBrush(Qt.NoBrush)
        for v in active:
            dq = self.tau_hists[v]
            col = self.TORQUE_COLORS[v % len(self.TORQUE_COLORS)]
            path = QPainterPath()
            for i, val in enumerate(dq):
                x = plot.left() + (i / float(n - 1)) * plot.width()
                clamped = max(-y_lim, min(y_lim, float(val)))
                y = mid_y - (clamped / y_lim) * (plot.height() * 0.5)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setPen(QPen(col, 1.75))
            p.drawPath(path)
        p.restore()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(255, 255, 255))

        gap = 6
        h_top = int((h - 2 * gap) * 0.30)
        h_mid = int((h - 2 * gap) * 0.40)
        h_bot = h - 2 * gap - h_top - h_mid

        # Panel 1: RNEA / CRBA / ABA Error Curves (single left Y-axis, no right Y-axis)
        # - Rigid / ultra-small error regime (0 < peak < 1e-4): adaptive Log10 axis reveals 1e-17..1e-13 waves clearly.
        # - Compliant / Reconfig-OFF regime (peak >= 1e-4): standard linear auto-scaled axis.
        peak_err = max(max(self.err_rnea_hist), max(self.err_crba_hist), max(self.err_aba_hist))
        if 0.0 < peak_err < 1e-4:
            exp_max = int(math.ceil(math.log10(peak_err * 1.5)))
            min_pos = peak_err
            for dq in (self.err_rnea_hist, self.err_crba_hist, self.err_aba_hist):
                for v in dq:
                    if 1e-20 < v < min_pos:
                        min_pos = v
            raw_min = max(-18, int(math.floor(math.log10(min_pos * 0.5))))
            span = max(2, min(6, exp_max - raw_min))
            if span % 2 != 0:
                span += 1
            exp_min = exp_max - span
            if exp_min < -18:
                exp_min = -18
                if (exp_max - exp_min) % 2 != 0:
                    exp_max += 1
            err_log_bounds = (exp_min, exp_max)
            s_err_max = 10.0 ** exp_max
            err_title = "RDL vs MJ Errors (Log)"
            err_y_unit = "Err(log)"
        else:
            err_log_bounds = None
            s_err_max = _nice_ceil(peak_err * 1.18, min_val=0.5) if peak_err > 0.0 else 1.0
            if 0.0 < peak_err < 0.5:
                s_err_max = _nice_ceil(peak_err * 1.18, min_val=1e-4)
            err_title = "RDL vs MJ Errors"
            err_y_unit = "Err"

        self._draw_multi_positive_panel(
            p, QRectF(2, 2, w - 4, h_top - 2),
            err_title,
            [
                (self.err_rnea_hist, QColor(220, 38, 38),   "RNEA", s_err_max),
                (self.err_crba_hist, QColor(147, 51, 234),  "CRBA", s_err_max),
                (self.err_aba_hist,  QColor(37, 99, 235),   "ABA",  s_err_max),
            ],
            y_unit=err_y_unit,
            left_scale_max=s_err_max,
            log_exp_bounds=err_log_bounds,
        )

        # Panel 2: Local MuJoCo Joint Torques
        self._draw_torque_panel(p, QRectF(2, h_top + gap, w - 4, h_mid))

        # Panel 3: Remote RDL Compute Timing (us)
        tr = self.t_rnea_hist[-1]
        tc = self.t_crba_hist[-1]
        ta = self.t_aba_hist[-1]
        t_ymax = _nice_ceil(
            max(max(self.t_rnea_hist), max(self.t_crba_hist), max(self.t_aba_hist)) * 1.25 + 1.0,
            min_val=10.0,
        )

        self._draw_multi_positive_panel(
            p, QRectF(2, h_top + h_mid + 2 * gap, w - 4, h_bot - 1),
            "Remote RDL Time (us)",
            [
                (self.t_rnea_hist, QColor(37, 99, 235),  f"RNEA ", t_ymax),
                (self.t_crba_hist, QColor(217, 119, 6),  f"CRBA ", t_ymax),
                (self.t_aba_hist,  QColor(16, 185, 129), f"ABA ",  t_ymax),
            ],
            y_unit="us",
            left_scale_max=t_ymax,
        )


# ============================================================================
# 5. MuJoCo 3D OpenGL Viewport (Thread-Safe Model Hot-Swap)
# ============================================================================
class MuJoCoViewport(QOpenGLWidget):
    def __init__(self, sim_lock: threading.Lock, overlay_fn, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setSwapInterval(0)
        self.setFormat(fmt)

        self.sim_lock = sim_lock
        self.overlay_fn = overlay_fn
        self.model = None
        self.data = None

        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.scn = None
        self.ctx = None
        self._need_reinit = False
        self.last_x = 0.0
        self.last_y = 0.0

        self.hud_widget: Optional[QWidget] = None
        self.hud_scale: float = 1.25  # Larger default HUD (125% -> ~740x355 on 1060x988 viewport)
        self.hud_custom_size: Optional[Tuple[int, int]] = None
        self._hud_resize_mode: Optional[str] = None
        self._hud_resize_start_xy: Tuple[float, float] = (0.0, 0.0)
        self._hud_resize_start_wh: Tuple[int, int] = (0, 0)
        self.on_hud_resized = None
        self.setMouseTracking(True)

        mujoco.mjv_defaultCamera(self.cam)
        mujoco.mjv_defaultOption(self.opt)
        mujoco.mjv_defaultPerturb(self.pert)
        self.set_preset_camera(SCENE_UR_SERIAL)

    def attach_top_right_hud(self, widget: QWidget):
        """Pins a translucent HUD widget to the top-right corner of the 3D viewport."""
        self.hud_widget = widget
        widget.setParent(self)
        widget.show()
        widget.raise_()
        self._layout_hud()

    def set_hud_scale(self, scale: float):
        """Sets proportional HUD scale factor (0.70 .. 1.80) and resets custom drag override."""
        self.hud_scale = float(np.clip(scale, 0.70, 1.85))
        self.hud_custom_size = None
        self._layout_hud()
        self.update()

    def _layout_hud(self):
        if self.hud_widget is None:
            return
        vw, vh = self.width(), self.height()
        if vw < 100 or vh < 100:
            return
        margin = 12
        max_w = max(360, vw - 2 * margin)
        max_h = max(185, vh - 2 * margin)
        if self.hud_custom_size is not None:
            hud_w = max(360, min(max_w, int(self.hud_custom_size[0])))
            hud_h = max(185, min(max_h, int(self.hud_custom_size[1])))
        else:
            base_w = max(460, min(640, int(vw * 0.56)))
            base_h = max(220, min(295, int(vh * 0.30)))
            hud_w = max(360, min(max_w, int(round(base_w * self.hud_scale))))
            hud_h = max(185, min(max_h, int(round(base_h * self.hud_scale))))
        self.hud_widget.setGeometry(vw - hud_w - margin, margin, hud_w, hud_h)
        self.hud_widget.raise_()
        if self.on_hud_resized is not None:
            self.on_hud_resized(hud_w, hud_h)

    def _hud_hit_test(self, x: float, y: float) -> Optional[str]:
        """Returns 'bl' (bottom-left grip), 'l' (left border), 'b' (bottom border), or None."""
        if self.hud_widget is None or not self.hud_widget.isVisible():
            return None
        r = self.hud_widget.geometry()
        near_l = abs(x - r.left()) <= 10.0
        near_b = abs(y - r.bottom()) <= 10.0
        if abs(x - r.left()) <= 20.0 and abs(y - r.bottom()) <= 20.0:
            return "bl"
        if near_l and (r.top() <= y <= r.bottom()):
            return "l"
        if near_b and (r.left() <= x <= r.right()):
            return "b"
        return None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_hud()

    def set_preset_camera(self, scene_id: int):
        self.cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        if scene_id == SCENE_DUAL_BRANCH:
            self.cam.distance = 3.55
            self.cam.azimuth = 128.0
            self.cam.elevation = -23.0
            self.cam.lookat[:] = [-0.22, -0.34, 0.56]
        elif scene_id == SCENE_X_QUAD_BRANCH:
            self.cam.distance = 3.65
            self.cam.azimuth = 126.0
            self.cam.elevation = -26.0
            self.cam.lookat[:] = [-0.24, -0.36, 0.54]
        else:
            self.cam.distance = 3.45
            self.cam.azimuth = 124.0
            self.cam.elevation = -22.0
            self.cam.lookat[:] = [-0.20, -0.32, 0.56]

    def bind_model(self, model: mujoco.MjModel, data: mujoco.MjData, request_repaint: bool = True):
        self.model = model
        self.data = data
        self._need_reinit = True
        if request_repaint:
            self.update()

    def _rebuild_gl(self):
        if self.model is not None:
            self.scn = mujoco.MjvScene(self.model, maxgeom=2500)
            self.ctx = mujoco.MjrContext(self.model, int(mujoco.mjtFontScale.mjFONTSCALE_150))
            self._need_reinit = False

    def initializeGL(self):
        glClearColor(0.92, 0.94, 0.97, 1.0)
        with self.sim_lock:
            self._rebuild_gl()

    def paintGL(self):
        glClearColor(0.92, 0.94, 0.97, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        with self.sim_lock:
            if self.model is None or self.data is None:
                return
            if self._need_reinit or self.scn is None or self.ctx is None:
                self._rebuild_gl()
            mujoco.mjv_updateScene(
                self.model, self.data, self.opt, self.pert,
                self.cam, int(mujoco.mjtCatBit.mjCAT_ALL), self.scn
            )
            if self.overlay_fn is not None:
                self.overlay_fn(self.scn)

        dpr = self.devicePixelRatio()
        rect = mujoco.MjrRect(0, 0, max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr)))
        mujoco.mjr_render(rect, self.scn, self.ctx)

    def mousePressEvent(self, event):
        x, y = float(event.pos().x()), float(event.pos().y())
        self.last_x = x
        self.last_y = y
        if event.button() == Qt.LeftButton:
            hit = self._hud_hit_test(x, y)
            if hit is not None and self.hud_widget is not None:
                self._hud_resize_mode = hit
                self._hud_resize_start_xy = (x, y)
                self._hud_resize_start_wh = (self.hud_widget.width(), self.hud_widget.height())
                return

    def mouseMoveEvent(self, event):
        x, y = float(event.pos().x()), float(event.pos().y())
        btns = event.buttons()

        if self._hud_resize_mode is not None and bool(btns & Qt.LeftButton):
            dx = x - self._hud_resize_start_xy[0]
            dy = y - self._hud_resize_start_xy[1]
            new_w, new_h = self._hud_resize_start_wh
            if self._hud_resize_mode in ("bl", "l"):
                new_w = int(round(new_w - dx))
            if self._hud_resize_mode in ("bl", "b"):
                new_h = int(round(new_h + dy))
            self.hud_custom_size = (new_w, new_h)
            self._layout_hud()
            self.last_x, self.last_y = x, y
            return

        if not btns:
            hit = self._hud_hit_test(x, y)
            if hit == "bl":
                self.setCursor(Qt.SizeBDiagCursor)
            elif hit == "l":
                self.setCursor(Qt.SizeHorCursor)
            elif hit == "b":
                self.setCursor(Qt.SizeVerCursor)
            else:
                self.setCursor(Qt.ArrowCursor)
            self.last_x, self.last_y = x, y
            return

        dx = x - self.last_x
        dy = y - self.last_y
        self.last_x = x
        self.last_y = y
        if bool(btns & Qt.LeftButton):
            self.cam.azimuth = (self.cam.azimuth - dx * 0.4) % 360.0
            self.cam.elevation = float(np.clip(self.cam.elevation - dy * 0.4, -89.0, 89.0))
        elif bool(btns & Qt.RightButton):
            az = math.radians(self.cam.azimuth)
            el = math.radians(self.cam.elevation)
            right = np.array([math.sin(az), -math.cos(az), 0.0])
            fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            up = np.cross(right, fwd)
            self.cam.lookat[:] += (-dx * right + dy * up) * (self.cam.distance * 0.0018)
        self.update()

    def mouseReleaseEvent(self, event):
        if self._hud_resize_mode is not None:
            self._hud_resize_mode = None
            self.setCursor(Qt.ArrowCursor)
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        self.cam.distance = float(max(0.35, self.cam.distance * (0.9 ** steps)))
        self.update()


# ============================================================================
# 6. Main Showcase Application (Local MuJoCo Control + Remote RDL RNEA/CRBA/ABA)
# ============================================================================
class TopologyShowcaseWindow(QMainWindow):
    STEP_RAMP_UP = 0.75
    STEP_WAVE_DUR = 2.00
    STEP_RAMP_DOWN = 0.75
    STEP_TOTAL_DUR = STEP_RAMP_UP + STEP_WAVE_DUR + STEP_RAMP_DOWN
    FULL_SINE_RAMP = 1.20
    SETTLE_DUR = 0.75

    def __init__(self, init_transport="udp", init_host="127.0.0.1", init_port=5600,
                 init_scene=2, init_flex="realistic"):
        super().__init__()
        self.setWindowTitle(
            f"变拓扑机器人动力学实时重构与验证"
        )
        self.resize(1760, 1000)

        self.sim_lock = threading.Lock()
        self.bench_lock = threading.Lock()
        self.transport_client = RdlTransportClient()
        self.mesh_assets = load_mesh_assets()

        self.scene_id = int(init_scene) if init_scene in (0, 1, 2) else SCENE_UR_SERIAL
        valid_flex_keys = [p[0] for p in FLEX_PRESETS]
        self.flex_preset = init_flex if init_flex in valid_flex_keys else "realistic"

        self.docked_mods: List[bool] = []
        self.lock_fault = False
        self.locked_joint_angle = 0.0
        self.payload_on = False
        self.payload_mass = 5.0
        self.reconfig_on = True
        self.space_mode = False
        self.auto_cycle = True
        self.show_skeleton_overlay = False
        self.topology_epoch = 1
        self.pending_event_marker = False
        self.seq_counter = 0

        self.run_state = "CARRIER_INSTALL"
        self.step_test_time = 0.0
        self.full_sine_time = 0.0
        self.settle_time = 0.0
        self.eta_hold_ref = np.zeros(MAX_NV, dtype=np.float64)
        self.eta_step_start = np.zeros(MAX_NV, dtype=np.float64)
        self.eta_settle_start = np.zeros(MAX_NV, dtype=np.float64)

        self.model = None
        self.data = None
        self._ctrl_data = None
        self._id_data = None
        self.meta: Dict = {}
        self.carrier: Optional[CarrierAssemblyController] = None

        # Shared atomic snapshot handed from local 1 kHz MuJoCo thread -> async RDL benchmark thread
        self._latest_snapshot: Optional[Dict] = None
        self._snapshot_seq = 0
        self.cur_tau_mj = np.zeros(MAX_NV, dtype=np.float64)
        self.cur_track_err_rad = 0.0
        self.cur_flex_deflect_deg = 0.0
        self.max_track_err = 0.0
        self.max_flex_deflect_deg = 0.0
        self.phase_text = "Empty Base (0-DOF) - Starting Assembly..."

        # Remote RDL RNEA / CRBA / ABA comparison & timing statistics
        self.link_alive = False
        self.latest_rdl = {
            "applied_scene_id": self.scene_id,
            "active_dof": 0, "applied_epoch": 0,
            "applied_flags": TOPO_FLAG_RECONFIG_ENABLED,
            "applied_module_mask": 0x000,
            "rt_drop_count": 0, "rt_heap_allocs": 0,
            "tau_rnea": np.zeros(MAX_NV), "qdd_aba": np.zeros(MAX_NV),
            "M": np.zeros((MAX_NV, MAX_NV)),
            "t_rnea_us": 0.0, "t_rnea_avg_us": 0.0, "t_rnea_wcet_us": 0.0,
            "t_crba_us": 0.0, "t_crba_avg_us": 0.0, "t_crba_wcet_us": 0.0,
            "t_aba_us":  0.0, "t_aba_avg_us":  0.0, "t_aba_wcet_us":  0.0,
            "t_total_us": 0.0, "t_rebuild_us": 0.0,
            "t_rt_jitter_us": 0.0, "t_rt_jitter_max_us": 0.0,
        }
        self.cur_err_rnea = 0.0
        self.cur_err_crba = 0.0
        self.cur_err_aba  = 0.0
        self.peak_err_rnea = 0.0
        self.peak_err_crba = 0.0
        self.peak_err_aba  = 0.0
        self.rnea_t_samples = deque(maxlen=2000)
        self.crba_t_samples = deque(maxlen=2000)
        self.aba_t_samples  = deque(maxlen=2000)
        self.bench_count = 0
        self.bench_reset_gen = 0
        self._last_tcp_reconnect_wall = 0.0

        # Per-stage progressive verification & timing log
        self.stage_results: List[Dict] = []
        self._stage_peak_rnea = 0.0
        self._stage_peak_crba = 0.0
        self._stage_peak_aba  = 0.0
        self._stage_peak_flex = 0.0
        self._stage_peak_track = 0.0
        self._stage_rnea_ts: List[float] = []
        self._stage_crba_ts: List[float] = []
        self._stage_aba_ts: List[float] = []
        self._stage_rebuild_us = 0.0

        self._last_btn_state = None
        self._last_console_print_wall = 0.0
        self._running = True

        self._init_ui(init_transport, init_host, init_port)
        self.load_scene(self.scene_id)
        self.on_connect_clicked()

        self.sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
        self.bench_thread = threading.Thread(target=self._rdl_bench_loop, daemon=True)
        self.sim_thread.start()
        self.bench_thread.start()

        self.gui_timer = QTimer(self)
        self.gui_timer.timeout.connect(self._refresh_gui)
        self.gui_timer.start(33)

    # ------------------------------------------------------------------
    # Scene Metadata & Dynamic Native-Tree Hot-Swap
    # ------------------------------------------------------------------
    def _build_scene_metadata_unlocked(self, model: mujoco.MjModel, scene_id: int) -> Dict:
        specs = get_scene_assembly_spec(scene_id)
        n_mods = len(specs)

        if scene_id == SCENE_UR_SERIAL:
            fault_mod = 2
            dof_labels = ["J1", "J2", "J3", "J4", "J5", "J6"]
            link_bodies = ["link1", "link2", "link3", "link4", "link5", "link6"]
            # Collocated torque-space PD gains (Nm/rad, Nms/rad) — strictly passive & chatter-free under compliance
            mod_kp = [140.0, 180.0, 120.0,  45.0,  35.0,  25.0]
            mod_kd = [ 20.0,  26.0,  18.0,   6.5,   5.0,   3.5]
            eta_dock = np.array([0.00, -math.pi / 3.0, math.pi / 3.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0], dtype=np.float64)
            sine_spec = {
                "bias":  np.array([0.00,  0.00,  0.05,  0.00,  0.00,  0.00, 0, 0, 0, 0, 0], dtype=np.float64),
                "amp":   np.array([0.38,  0.24,  0.30,  0.48,  0.50,  0.65, 0, 0, 0, 0, 0], dtype=np.float64),
                "freq":  np.array([0.28,  0.32,  0.36,  0.40,  0.44,  0.48, 0, 0, 0, 0, 0], dtype=np.float64),
                "phase": np.array([0.00,  0.40,  0.80,  1.20,  1.60,  2.00, 0, 0, 0, 0, 0], dtype=np.float64),
            }
            overlay_edges = [(0, 1, 1), (1, 2, 2), (2, 3, 3), (3, 4, 4), (4, 5, 5)]
            ee_geom_specs = [("ee_tip_0", 5, 5)]

        elif scene_id == SCENE_DUAL_BRANCH:
            fault_mod = 4
            dof_labels = ["T1", "T2", "L1", "L2", "L3", "R1", "R2", "R3"]
            link_bodies = ["torso_yaw_body", "torso_pitch_body", "l_shoulder", "l_upper",
                           "l_forearm", "r_shoulder", "r_upper", "r_forearm"]
            # Collocated torque-space PD gains (Nm/rad, Nms/rad) — strictly passive & chatter-free under compliance
            mod_kp = [160.0, 200.0,  95.0,  90.0,  65.0,  95.0,  90.0,  65.0]
            mod_kd = [ 22.0,  28.0,  14.0,  13.0,   9.5,  14.0,  13.0,   9.5]
            eta_dock = np.array([0.00, 0.00, -0.35, 0.20, 0.55, 0.0, 0.0, 0.0, 0, 0, 0], dtype=np.float64)
            sine_spec = {
                "bias":  np.array([0.00,  0.02, -0.14,  0.08,  0.08, -0.40, -0.20,  0.50, 0, 0, 0], dtype=np.float64),
                "amp":   np.array([0.34,  0.12,  0.22,  0.18,  0.24,  0.20,  0.18,  0.24, 0, 0, 0], dtype=np.float64),
                "freq":  np.array([0.26,  0.30,  0.34,  0.38,  0.42,  0.34,  0.38,  0.42, 0, 0, 0], dtype=np.float64),
                "phase": np.array([0.00,  0.50,  0.00,  0.70,  1.20,  1.57,  2.20,  2.80, 0, 0, 0], dtype=np.float64),
            }
            overlay_edges = [
                (0, 1, 1),
                (1, 2, 2), (2, 3, 3), (3, 4, 4),
                (1, 5, 5), (5, 6, 6), (6, 7, 7),
            ]
            ee_geom_specs = [("ee_tip_0", 4, 4), ("ee_tip_1", 7, 7)]

        else:  # SCENE_X_QUAD_BRANCH: Spherical Ball Base (Bx, By, Bz) + 8 Limb Joints
            fault_mod = 2
            dof_labels = ["Bx", "By", "Bz", "A1", "A2", "B1", "B2", "C1", "C2", "D1", "D2"]
            link_bodies = ["hub_body", "armA_l1", "armA_l2", "armB_l1", "armB_l2",
                           "armC_l1", "armC_l2", "armD_l1", "armD_l2"]
            # Collocated torque-space PD gains (Nm/rad, Nms/rad) — strictly passive & chatter-free under compliance
            mod_kp = [190.0,  95.0,  65.0,  95.0,  65.0,  95.0,  65.0,  95.0,  65.0]
            mod_kd = [ 26.0,  14.0,   9.5,  14.0,   9.5,  14.0,   9.5,  14.0,   9.5]
            eta_dock = np.array([0.00, 0.00, 0.00, -0.35, 0.55, -0.35, 0.55, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            sine_spec = {
                "bias":  np.array([0.00,  0.00,  0.00, -0.10,  0.10, -0.10,  0.10, -0.40,  0.55, -0.40,  0.55], dtype=np.float64),
                "amp":   np.array([0.16,  0.16,  0.30,  0.20,  0.24,  0.20,  0.24,  0.20,  0.24,  0.20,  0.24], dtype=np.float64),
                "freq":  np.array([0.28,  0.32,  0.24,  0.34,  0.40,  0.36,  0.42,  0.34,  0.40,  0.36,  0.42], dtype=np.float64),
                "phase": np.array([0.00,  1.20,  0.50,  0.00,  0.60,  1.57,  2.10,  0.80,  1.40,  2.40,  3.00], dtype=np.float64),
            }
            overlay_edges = [
                (0, 1, 1), (1, 2, 2),
                (0, 3, 3), (3, 4, 4),
                (0, 5, 5), (5, 6, 6),
                (0, 7, 7), (7, 8, 8),
            ]
            ee_geom_specs = [("ee_tip_0", 2, 2), ("ee_tip_1", 4, 4), ("ee_tip_2", 6, 6), ("ee_tip_3", 8, 8)]

        mod_q_start, mod_q_len = [], []
        mod_v_start, mod_v_len = [], []
        mj_jnt_ids, mj_qpos_adrs, mj_dof_adrs, mj_link_body_ids = [], [], [], []
        mj_flex_jnt_ids, mj_flex_qpos_adrs, mj_flex_dof_adrs = [], [], []

        q_cur_i, v_cur_i = 0, 0
        for k, sp in enumerate(specs):
            ql = 4 if sp["is_ball"] else 1
            vl = 3 if sp["is_ball"] else 1
            mod_q_start.append(q_cur_i)
            mod_q_len.append(ql)
            mod_v_start.append(v_cur_i)
            mod_v_len.append(vl)
            q_cur_i += ql
            v_cur_i += vl

            jid = int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_JOINT), f"j{k}"))
            mj_jnt_ids.append(jid)
            if jid >= 0:
                mj_qpos_adrs.append(int(model.jnt_qposadr[jid]))
                mj_dof_adrs.append(int(model.jnt_dofadr[jid]))
            else:
                mj_qpos_adrs.append(-1)
                mj_dof_adrs.append(-1)

            fjid = int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_JOINT), f"flex_{k}"))
            mj_flex_jnt_ids.append(fjid)
            if fjid >= 0:
                mj_flex_qpos_adrs.append(int(model.jnt_qposadr[fjid]))
                mj_flex_dof_adrs.append(int(model.jnt_dofadr[fjid]))
            else:
                mj_flex_qpos_adrs.append(-1)
                mj_flex_dof_adrs.append(-1)

            bid = int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_BODY), link_bodies[k]))
            mj_link_body_ids.append(bid)

        ee_geoms = []
        for g_name, m_idx, req_m in ee_geom_specs:
            gid = int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_GEOM), g_name))
            ee_geoms.append((gid, m_idx, req_m))

        return {
            "specs": specs,
            "n_mods": n_mods,
            "total_nq": q_cur_i,
            "total_nv": v_cur_i,
            "has_ball_base": bool(specs[0]["is_ball"]),
            "fault_mod": fault_mod,
            "dof_labels": dof_labels,
            "mod_kp": mod_kp,
            "mod_kd": mod_kd,
            "mod_q_start": mod_q_start,
            "mod_q_len": mod_q_len,
            "mod_v_start": mod_v_start,
            "mod_v_len": mod_v_len,
            "mj_jnt_ids": mj_jnt_ids,
            "mj_qpos_adrs": mj_qpos_adrs,
            "mj_dof_adrs": mj_dof_adrs,
            "mj_flex_jnt_ids": mj_flex_jnt_ids,
            "mj_flex_qpos_adrs": mj_flex_qpos_adrs,
            "mj_flex_dof_adrs": mj_flex_dof_adrs,
            "mj_link_body_ids": mj_link_body_ids,
            "eta_dock": eta_dock,
            "sine_spec": sine_spec,
            "overlay_edges": overlay_edges,
            "ee_geoms": ee_geoms,
        }

    def _rebuild_native_model_unlocked(
        self,
        preserve_state: bool = True,
        just_unlocked_mod: int = -1,
        from_gui_thread: bool = False,
    ) -> mujoco.MjData:
        saved_q: Dict[int, np.ndarray] = {}
        saved_v: Dict[int, np.ndarray] = {}
        saved_fq: Dict[int, np.ndarray] = {}
        saved_fv: Dict[int, np.ndarray] = {}
        old_time = 0.0

        if preserve_state and self.model is not None and self.data is not None and self.meta:
            old_time = float(self.data.time)
            for i in range(self.meta["n_mods"]):
                qa = self.meta["mj_qpos_adrs"][i]
                da = self.meta["mj_dof_adrs"][i]
                if qa >= 0 and da >= 0:
                    ql = self.meta["mod_q_len"][i]
                    vl = self.meta["mod_v_len"][i]
                    saved_q[i] = self.data.qpos[qa:qa + ql].copy()
                    saved_v[i] = self.data.qvel[da:da + vl].copy()

                fqa = self.meta["mj_flex_qpos_adrs"][i]
                fda = self.meta["mj_flex_dof_adrs"][i]
                if fqa >= 0 and fda >= 0:
                    saved_fq[i] = self.data.qpos[fqa:fqa + 4].copy()
                    saved_fv[i] = self.data.qvel[fda:fda + 3].copy()

        grav_z = 0.0 if self.space_mode else -9.81
        inst_mask = self._current_installed_mask_unlocked() if self.docked_mods else 0
        xml_str = build_scene_xml(
            self.scene_id,
            gravity_z=grav_z,
            installed_mask=inst_mask,
            lock_fault=self.lock_fault,
            locked_angle=self.locked_joint_angle,
            payload_on=self.payload_on,
            payload_mass=self.payload_mass,
            flex_preset=self.flex_preset,
        )
        new_model = mujoco.MjModel.from_xml_string(xml_str, assets=self.mesh_assets)
        new_data = mujoco.MjData(new_model)
        new_ctrl_data = mujoco.MjData(new_model)
        new_id_data = mujoco.MjData(new_model)
        new_meta = self._build_scene_metadata_unlocked(new_model, self.scene_id)

        if preserve_state:
            new_data.time = old_time
            for i in range(new_meta["n_mods"]):
                qa = new_meta["mj_qpos_adrs"][i]
                da = new_meta["mj_dof_adrs"][i]
                if qa >= 0 and da >= 0:
                    ql = new_meta["mod_q_len"][i]
                    vl = new_meta["mod_v_len"][i]
                    if i in saved_q:
                        new_data.qpos[qa:qa + ql] = saved_q[i]
                        new_data.qvel[da:da + vl] = saved_v[i]
                    elif i == just_unlocked_mod:
                        new_data.qpos[qa] = float(self.locked_joint_angle)
                        new_data.qvel[da] = 0.0
                    elif new_meta["specs"][i]["is_ball"]:
                        new_data.qpos[qa:qa + 4] = [1.0, 0.0, 0.0, 0.0]
                        new_data.qvel[da:da + 3] = 0.0
                    else:
                        new_data.qpos[qa] = 0.0
                        new_data.qvel[da] = 0.0

                fqa = new_meta["mj_flex_qpos_adrs"][i]
                fda = new_meta["mj_flex_dof_adrs"][i]
                if fqa >= 0 and fda >= 0:
                    if i in saved_fq:
                        new_data.qpos[fqa:fqa + 4] = saved_fq[i]
                        new_data.qvel[fda:fda + 3] = saved_fv[i]
                    else:
                        new_data.qpos[fqa:fqa + 4] = [1.0, 0.0, 0.0, 0.0]
                        new_data.qvel[fda:fda + 3] = 0.0

        self.model = new_model
        self.data = new_data
        self._ctrl_data = new_ctrl_data
        self._id_data = new_id_data
        self.meta = new_meta

        if self.carrier is None:
            self.carrier = CarrierAssemblyController(new_model, new_meta["specs"])
        else:
            self.carrier.rebind_model(new_model)
            if preserve_state:
                self.carrier.sync_kinematics_to_data(new_data)

        mujoco.mj_forward(new_model, new_data)
        self.viewport.bind_model(new_model, new_data, request_repaint=from_gui_thread)
        return new_data

    def _clear_bench_stats(self):
        with self.bench_lock:
            self.bench_reset_gen += 1
            self.cur_err_rnea = self.cur_err_crba = self.cur_err_aba = 0.0
            self.peak_err_rnea = self.peak_err_crba = self.peak_err_aba = 0.0
            self.rnea_t_samples.clear()
            self.crba_t_samples.clear()
            self.aba_t_samples.clear()
            self.bench_count = 0
            self.latest_rdl["applied_scene_id"] = self.scene_id
            self.latest_rdl["active_dof"] = 0
            self.latest_rdl["tau_rnea"] = np.zeros(MAX_NV, dtype=np.float64)
            self.latest_rdl["M"] = np.zeros((MAX_NV, MAX_NV), dtype=np.float64)

    def load_scene(self, scene_id: int):
        with self.sim_lock:
            self._latest_snapshot = None
            self.scene_id = int(scene_id)
            specs = get_scene_assembly_spec(self.scene_id)
            self.docked_mods = [False] * len(specs)
            self.lock_fault = False
            self.payload_on = False
            self.carrier = None
            self._rebuild_native_model_unlocked(preserve_state=False, from_gui_thread=True)
            self._reset_state_vars_unlocked()
            self.viewport.set_preset_camera(self.scene_id)
        self._clear_bench_stats()
        self.wave_widget.clear()
        self.wave_widget.set_dof_labels(self.meta["dof_labels"])
        self._refresh_button_styles()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _init_ui(self, init_transport: str, init_host: str, init_port: int):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)
        root.addWidget(splitter)

        # Left: 3D MuJoCo Viewport with floating top-right Topology Graph & CRBA M(q) HUD
        self.viewport = MuJoCoViewport(self.sim_lock, self._render_3d_overlay, self)
        self.viewport.setMinimumWidth(720)
        self.topo_matrix_widget = TopologyAndMatrixWidget(self.viewport)
        self.viewport.on_hud_resized = self._on_hud_geometry_changed
        self.viewport.attach_top_right_hud(self.topo_matrix_widget)
        splitter.addWidget(self.viewport)

        # Right: Widened Control, Waveform Benchmark & Summary Panel (680 px default, resizable)
        panel_container = QWidget()
        panel_container.setMinimumWidth(640)
        panel = QVBoxLayout(panel_container)
        panel.setContentsMargins(4, 0, 0, 0)
        panel.setSpacing(8)
        splitter.addWidget(panel_container)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([1060, 680])

        # Area 1: Remote RDL Transport Bar
        net_grp = QGroupBox("1. 远端RDL动力学引擎(UDP Local | TCP Remote)")
        net_lay = QGridLayout(net_grp)
        self.cmb_transport = QComboBox()
        self.cmb_transport.addItems(["UDP (Local)", "TCP (Remote)"])
        self.cmb_transport.setCurrentIndex(1 if init_transport.lower() == "tcp" else 0)
        self.edt_host = QLineEdit(init_host)
        self.edt_port = QLineEdit(str(init_port))
        self.edt_port.setFixedWidth(70)
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.setFixedWidth(84)
        self.btn_connect.clicked.connect(self.on_connect_clicked)
        self.lbl_link = QLabel("RDL BENCH: WAITING (Local MuJoCo Running)...")
        self.lbl_link.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_link.setStyleSheet("font-weight: bold; color: #b45309;")

        net_lay.addWidget(QLabel("Protocol:"), 0, 0)
        net_lay.addWidget(self.cmb_transport, 0, 1)
        net_lay.addWidget(QLabel("Host IP:"), 0, 2)
        net_lay.addWidget(self.edt_host, 0, 3)
        net_lay.addWidget(QLabel("Port:"), 0, 4)
        net_lay.addWidget(self.edt_port, 0, 5)
        net_lay.addWidget(self.btn_connect, 0, 6)
        net_lay.addWidget(self.lbl_link, 1, 0, 1, 7)
        panel.addWidget(net_grp)

        # Area 2: Robot Config, MuJoCo Compliance & Joint Assembly Console
        topo_grp = QGroupBox("2. 机器人模型配置/模块组装#")#Local MuJoCo Plant Config & Base-to-Tip Joint Assembly Console")
        topo_lay = QGridLayout(topo_grp)
        for col in range(3):
            topo_lay.setColumnStretch(col, 1)

        self.cmb_scene = QComboBox()
        self.cmb_scene.addItems(SCENE_DISPLAY_NAMES)
        self.cmb_scene.setCurrentIndex(self.scene_id)
        self.cmb_scene.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.cmb_scene.currentIndexChanged.connect(self.on_scene_changed)

        self.cmb_flex = QComboBox()
        self.cmb_flex.addItems(FLEX_DISPLAY_NAMES)
        init_flex_idx = [p[0] for p in FLEX_PRESETS].index(self.flex_preset)
        self.cmb_flex.setCurrentIndex(init_flex_idx)
        self.cmb_flex.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.cmb_flex.currentIndexChanged.connect(self.on_flex_changed)

        self.chk_auto = QCheckBox("Auto 0->N + Step Test")
        self.chk_auto.setChecked(True)
        self.chk_auto.toggled.connect(self._on_auto_toggled)

        self.chk_skeleton = QCheckBox("3D Skeleton Overlay")
        self.chk_skeleton.setChecked(False)
        self.chk_skeleton.toggled.connect(self._on_skeleton_toggled)

        self.chk_topo_hud = QCheckBox("3D Topo & M(q) HUD")
        self.chk_topo_hud.setChecked(True)
        self.chk_topo_hud.toggled.connect(self._on_topo_hud_toggled)

        btn_reset = QPushButton("Reset to Empty Base")
        btn_reset.clicked.connect(self.reset_simulation)

        self.btn_step_joint = QPushButton("Install +1 & Test")
        self.btn_undock_all = QPushButton("Disassemble to Base")
        self.btn_lock_fault = QPushButton("Lock Fault Joint")
        self.btn_payload = QPushButton("Attach 5kg")
        self.btn_reconfig = QPushButton("RDL Reconfig: ON")
        self.btn_gravity = QPushButton("Ground (-9.81)")

        for b in (btn_reset, self.btn_step_joint, self.btn_undock_all,
                  self.btn_lock_fault, self.btn_payload, self.btn_reconfig, self.btn_gravity):
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            b.setFixedHeight(27)

        self.btn_step_joint.clicked.connect(self.on_install_next_joint)
        self.btn_undock_all.clicked.connect(self.on_disassemble_all)
        self.btn_lock_fault.clicked.connect(self.toggle_lock_fault)
        self.btn_payload.clicked.connect(self.toggle_payload)
        self.btn_reconfig.clicked.connect(self.toggle_reconfig)
        self.btn_gravity.clicked.connect(self.toggle_gravity)

        topo_lay.addWidget(QLabel("Config:"), 0, 0)
        topo_lay.addWidget(self.cmb_scene, 0, 1, 1, 2)
        topo_lay.addWidget(QLabel("MuJoCo Flex:"), 1, 0)
        topo_lay.addWidget(self.cmb_flex, 1, 1, 1, 2)
        topo_lay.addWidget(self.chk_auto, 2, 0)
        topo_lay.addWidget(self.chk_skeleton, 2, 1)
        topo_lay.addWidget(self.chk_topo_hud, 2, 2)
        topo_lay.addWidget(self.btn_step_joint, 3, 0)
        topo_lay.addWidget(self.btn_undock_all, 3, 1)
        topo_lay.addWidget(btn_reset, 3, 2)
        topo_lay.addWidget(self.btn_reconfig, 4, 0)
        topo_lay.addWidget(self.btn_lock_fault, 4, 1)
        topo_lay.addWidget(self.btn_payload, 4, 2)
        topo_lay.addWidget(self.btn_gravity, 5, 0, 1, 3)

        # HUD Size Slider (70% .. 180%, default 125%; also supports dragging HUD bottom-left corner)
        self.sld_hud_size = QSlider(Qt.Horizontal)
        self.sld_hud_size.setRange(70, 180)
        self.sld_hud_size.setValue(125)
        self.sld_hud_size.setToolTip("调整右上角拓扑结构与惯量矩阵HUD大小（也可直接拖拽HUD左下角/左边框/底边框自由拉伸）")
        self.sld_hud_size.valueChanged.connect(self._on_hud_scale_changed)
        self.lbl_hud_size = QLabel("125%")
        self.lbl_hud_size.setFixedWidth(108)
        self.lbl_hud_size.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hud_row = QHBoxLayout()
        hud_row.setContentsMargins(0, 0, 0, 0)
        hud_row.addWidget(self.sld_hud_size, stretch=1)
        hud_row.addWidget(self.lbl_hud_size, stretch=0)
        topo_lay.addWidget(QLabel("HUD Size:"), 6, 0)
        topo_lay.addLayout(hud_row, 6, 1, 1, 2)
        panel.addWidget(topo_grp)

        # Area 3: RNEA / CRBA / ABA Errors, Joint Torques & Per-Algo Timing Curves (expanded!)
        wave_grp = QGroupBox("3. RNEA/CRBA/ABA算法验证")
        wave_lay = QVBoxLayout(wave_grp)
        wave_lay.setContentsMargins(6, 6, 6, 6)
        self.wave_widget = VerificationWaveformWidget()
        wave_lay.addWidget(self.wave_widget)
        panel.addWidget(wave_grp, stretch=1)

        # Area 4: Benchmark Summary Card + Export
        conc_grp = QGroupBox("4. 远端动力学引擎性能测试与验证报告")
        conc_lay = QVBoxLayout(conc_grp)
        self.lbl_conclusion = QLabel("Local MuJoCo running. Connect remote C++ RDL server for RNEA/CRBA/ABA comparison...")
        self.lbl_conclusion.setFont(QFont("Monospace", 9))
        self.lbl_conclusion.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_conclusion.setFixedHeight(140)
        self.lbl_conclusion.setWordWrap(True)
        btn_export = QPushButton("Export Report")
        btn_export.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        btn_export.setFixedHeight(28)
        btn_export.clicked.connect(self.export_report)
        conc_lay.addWidget(self.lbl_conclusion)
        conc_lay.addWidget(btn_export)
        panel.addWidget(conc_grp)

    def _current_installed_mask_unlocked(self) -> int:
        mask = 0
        for i, is_d in enumerate(self.docked_mods):
            if is_d:
                mask |= (1 << i)
        return mask

    def _current_installed_dof_unlocked(self) -> int:
        dof = 0
        for i, is_d in enumerate(self.docked_mods):
            if is_d:
                if self.lock_fault and i == self.meta["fault_mod"]:
                    continue
                dof += self.meta["mod_v_len"][i]
        return dof

    def _active_v_indices_unlocked(self) -> List[int]:
        res = []
        for i, is_d in enumerate(self.docked_mods):
            if not is_d:
                continue
            if self.lock_fault and i == self.meta["fault_mod"]:
                continue
            v0 = self.meta["mod_v_start"][i]
            vl = self.meta["mod_v_len"][i]
            res.extend(range(v0, v0 + vl))
        return res

    def _active_mj_dof_indices_unlocked(self) -> List[int]:
        """Returns MuJoCo DOF indices in exact ascending order matching RDL packed CRBA order."""
        dofs = []
        for i, is_d in enumerate(self.docked_mods):
            if not is_d:
                continue
            if self.lock_fault and i == self.meta["fault_mod"]:
                continue
            da = self.meta["mj_dof_adrs"][i]
            vl = self.meta["mod_v_len"][i]
            if da >= 0:
                dofs.extend(range(da, da + vl))
        return dofs

    def _read_current_eta_unlocked(self) -> np.ndarray:
        eta = np.zeros(MAX_NV, dtype=np.float64)
        for i in range(self.meta["n_mods"]):
            qa = self.meta["mj_qpos_adrs"][i]
            if not self.docked_mods[i] or qa < 0:
                continue
            v0 = self.meta["mod_v_start"][i]
            if self.meta["specs"][i]["is_ball"]:
                R = quat_to_mat(self.data.qpos[qa:qa + 4])
                eta[v0:v0 + 3] = mat_to_euler_zyx(R)
            else:
                eta[v0] = float(self.data.qpos[qa])
        return eta

    def _eta_to_targets(
        self, eta: np.ndarray, eta_d: np.ndarray, eta_dd: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        q_des = np.zeros(MAX_NQ, dtype=np.float64)
        qd_des = np.zeros(MAX_NV, dtype=np.float64)
        qdd_des = np.zeros(MAX_NV, dtype=np.float64)

        for i in range(self.meta["n_mods"]):
            qs = self.meta["mod_q_start"][i]
            vs = self.meta["mod_v_start"][i]
            if self.meta["specs"][i]["is_ball"]:
                if self.docked_mods[i]:
                    qb, wb, ab = euler_zyx_to_quat_vel_acc(
                        eta[vs:vs + 3], eta_d[vs:vs + 3], eta_dd[vs:vs + 3]
                    )
                    q_des[qs:qs + 4] = qb
                    qd_des[vs:vs + 3] = wb
                    qdd_des[vs:vs + 3] = ab
                else:
                    q_des[qs:qs + 4] = [1.0, 0.0, 0.0, 0.0]
            else:
                if self.docked_mods[i]:
                    q_des[qs] = float(eta[vs])
                    qd_des[vs] = float(eta_d[vs])
                    qdd_des[vs] = float(eta_dd[vs])
        return q_des, qd_des, qdd_des

    def _refresh_button_styles(self):
        n_inst = sum(1 for d in self.docked_mods if d)
        n_tot = len(self.docked_mods)
        cur_dof = self._current_installed_dof_unlocked()
        carrier_busy = self.carrier is not None and self.carrier.is_busy
        state_key = (self.scene_id, self.flex_preset, n_inst, n_tot, cur_dof, carrier_busy,
                     self.run_state, self.lock_fault, self.payload_on, self.space_mode, self.reconfig_on)
        if state_key == self._last_btn_state:
            return
        self._last_btn_state = state_key

        if carrier_busy:
            self.btn_step_joint.setText("Carrier Installing...")
            self.btn_undock_all.setText("Carrier Busy...")
        elif self.run_state == "STEP_DYNAMICS_TEST":
            self.btn_step_joint.setText(f"Testing {cur_dof}-DOF...")
            self.btn_undock_all.setText("Disassemble to Base")
        else:
            if n_inst < n_tot:
                nxt_lbl = self.meta["specs"][n_inst]["label"].split()[0]
                self.btn_step_joint.setText(f"Install +1 ({nxt_lbl})")
            else:
                self.btn_step_joint.setText("Re-Run Sine Test")
            self.btn_undock_all.setText("Disassemble to Base" if n_inst > 0 else "Empty Base (0-DOF)")

        fm = self.meta["fault_mod"]
        fm_inst = (fm < len(self.docked_mods)) and self.docked_mods[fm]
        if self.scene_id == SCENE_UR_SERIAL:
            self.btn_lock_fault.setText("Unlock Elbow J3" if self.lock_fault else ("Lock Elbow J3 (-1)" if fm_inst else "J3 Not Installed"))
        elif self.scene_id == SCENE_DUAL_BRANCH:
            self.btn_lock_fault.setText("Unlock Left Elbow" if self.lock_fault else ("Lock Left Elbow (-1)" if fm_inst else "L3 Not Installed"))
        else:
            self.btn_lock_fault.setText("Unlock Arm-A Elbow" if self.lock_fault else ("Lock Arm-A Elbow (-1)" if fm_inst else "A2 Not Installed"))

        self.btn_payload.setText("Detach 5kg" if self.payload_on else "Attach 5kg")
        self.btn_gravity.setText("Space (0g)" if self.space_mode else "Ground (-9.81)")

        if self.reconfig_on:
            self.btn_reconfig.setText("RDL Reconfig: ON")
            self.btn_reconfig.setStyleSheet("background-color: #10b981; color: white; font-weight: bold;")
        else:
            self.btn_reconfig.setText("RDL Reconfig: OFF")
            self.btn_reconfig.setStyleSheet("background-color: #ef4444; color: white; font-weight: bold;")

    def on_scene_changed(self, idx: int):
        self.load_scene(idx)

    def on_flex_changed(self, idx: int):
        if not (0 <= idx < len(FLEX_PRESETS)):
            return
        with self.sim_lock:
            self.flex_preset = FLEX_PRESETS[idx][0]
            self._rebuild_native_model_unlocked(preserve_state=True, from_gui_thread=True)
            self.max_flex_deflect_deg = 0.0
            self.pending_event_marker = True
        self._clear_bench_stats()
        print(f"[MuJoCo Compliance] Switched live to: {FLEX_PRESETS[idx][1]}", flush=True)
        self._refresh_button_styles()

    def on_connect_clicked(self):
        transport = "tcp" if self.cmb_transport.currentIndex() == 1 else "udp"
        host = self.edt_host.text().strip() or "127.0.0.1"
        try:
            port = int(self.edt_port.text().strip())
        except ValueError:
            port = 5600
        ok, msg = self.transport_client.connect(transport, host, port)
        self.lbl_link.setText(f"RDL BENCH: {msg}")
        self.lbl_link.setStyleSheet(f"font-weight: bold; color: {'#059669' if ok else '#dc2626'};")

    def _on_auto_toggled(self, checked: bool):
        with self.sim_lock:
            self.auto_cycle = bool(checked)
            if self.auto_cycle:
                if all(self.docked_mods):
                    self.run_state = "FULL_SINE_TEST"
                    self.full_sine_time = 0.0
                elif self.carrier is not None and not self.carrier.is_busy and self.run_state != "STEP_DYNAMICS_TEST":
                    self.run_state = "CARRIER_INSTALL"
                    self.carrier.queue_install_next(self.docked_mods)

    def _on_skeleton_toggled(self, checked: bool):
        with self.sim_lock:
            self.show_skeleton_overlay = bool(checked)

    def _on_topo_hud_toggled(self, checked: bool):
        self.topo_matrix_widget.setVisible(bool(checked))
        if checked:
            self.viewport._layout_hud()

    def _on_hud_scale_changed(self, pct: int):
        self.viewport.set_hud_scale(pct / 100.0)

    def _on_hud_geometry_changed(self, hud_w: int, hud_h: int):
        if not hasattr(self, "lbl_hud_size"):
            return
        if self.viewport.hud_custom_size is None:
            pct = int(round(self.viewport.hud_scale * 100))
            self.lbl_hud_size.setText(f"{pct}% ({hud_w}x{hud_h})")
        else:
            self.lbl_hud_size.setText(f"{hud_w}x{hud_h}")

    def _bump_topology_epoch_unlocked(self):
        self.topology_epoch += 1
        self.pending_event_marker = True

    def _on_carrier_dock_change_unlocked(self, mod_idx: int, is_docked: bool) -> mujoco.MjData:
        if mod_idx < len(self.docked_mods) and self.docked_mods[mod_idx] != is_docked:
            self.docked_mods[mod_idx] = is_docked
            vs = self.meta["mod_v_start"][mod_idx]
            vl = self.meta["mod_v_len"][mod_idx]
            self.eta_hold_ref[vs:vs + vl] = 0.0
            if not is_docked and mod_idx == self.meta["fault_mod"] and self.lock_fault:
                self.lock_fault = False
            new_data = self._rebuild_native_model_unlocked(preserve_state=True, from_gui_thread=False)
            self._bump_topology_epoch_unlocked()
            return new_data
        return self.data

    def _start_step_dynamics_test_unlocked(self):
        self.run_state = "STEP_DYNAMICS_TEST"
        self.step_test_time = 0.0
        self.eta_step_start = self._read_current_eta_unlocked()
        with self.bench_lock:
            self._stage_peak_rnea = 0.0
            self._stage_peak_crba = 0.0
            self._stage_peak_aba  = 0.0
            self._stage_peak_flex = 0.0
            self._stage_peak_track = 0.0
            self._stage_rnea_ts.clear()
            self._stage_crba_ts.clear()
            self._stage_aba_ts.clear()
            self._stage_rebuild_us = float(self.latest_rdl.get("t_rebuild_us", 0.0))

    def _record_completed_stage_unlocked(self):
        n_inst = sum(1 for d in self.docked_mods if d)
        if n_inst <= 0:
            return
        cur_dof = self._current_installed_dof_unlocked()
        last_idx = n_inst - 1
        j_lbl = self.meta["specs"][last_idx]["label"]
        mask_str = f"0x{self._current_installed_mask_unlocked():03X}"

        with self.bench_lock:
            pr = self._stage_peak_rnea
            pc = self._stage_peak_crba
            pa = self._stage_peak_aba
            pf = self._stage_peak_flex
            pt = self._stage_peak_track
            tr_avg = float(np.mean(self._stage_rnea_ts)) if self._stage_rnea_ts else 0.0
            tc_avg = float(np.mean(self._stage_crba_ts)) if self._stage_crba_ts else 0.0
            ta_avg = float(np.mean(self._stage_aba_ts))  if self._stage_aba_ts  else 0.0
            reb_us = self._stage_rebuild_us
            has_rdl = len(self._stage_rnea_ts) > 0

        if not has_rdl:
            verdict = "LOCAL"
        elif not self.reconfig_on:
            verdict = "OFF"
        elif self.flex_preset == "rigid":
            verdict = "PASS" if (pr < 1e-4 and pc < 1e-6 and pa < 1e-4) else "CHECK"
        else:
            verdict = "PASS" if (pt < 0.15 and pf < 6.0) else "CHECK"

        rec = {
            "stage_mod": n_inst,
            "stage_dof": cur_dof,
            "joint_installed": j_lbl,
            "mask": mask_str,
            "flex_preset": self.flex_preset,
            "rebuild_us": round(reb_us, 2),
            "t_rnea_avg_us": round(tr_avg, 2),
            "t_crba_avg_us": round(tc_avg, 2),
            "t_aba_avg_us":  round(ta_avg, 2),
            "peak_err_rnea_nm": float(pr),
            "peak_err_crba_f":  float(pc),
            "peak_err_aba":     float(pa),
            "peak_flex_deg":    round(pf, 3),
            "peak_track_rad":   round(pt, 4),
            "verdict": verdict,
        }
        self.stage_results = [r for r in self.stage_results if r["stage_mod"] != n_inst]
        self.stage_results.append(rec)
        self.stage_results.sort(key=lambda x: x["stage_mod"])

        print(
            f"[Stage {n_inst}/{self.meta['n_mods']} {verdict}] {j_lbl} ({cur_dof}-DOF, Flex={self.flex_preset}) | "
            f"Avg Time(RNEA/CRBA/ABA) = {tr_avg:.1f} / {tc_avg:.1f} / {ta_avg:.1f} us",
            flush=True,
        )

    def _reset_state_vars_unlocked(self):
        self.eta_hold_ref[:] = 0.0
        self.docked_mods = [False] * self.meta["n_mods"]
        self.lock_fault = False
        self.payload_on = False
        if self.carrier is not None:
            self.carrier.reset(self.data)
        self._bump_topology_epoch_unlocked()
        self.stage_results.clear()
        self.cur_tau_mj[:] = 0.0
        self.cur_track_err_rad = 0.0
        self.cur_flex_deflect_deg = 0.0
        self.max_track_err = 0.0
        self.max_flex_deflect_deg = 0.0
        self.step_test_time = 0.0
        self.full_sine_time = 0.0
        if self.auto_cycle and self.carrier is not None:
            self.run_state = "CARRIER_INSTALL"
            self.carrier.queue_install_next(self.docked_mods)
        else:
            self.run_state = "MANUAL_IDLE"
        mujoco.mj_forward(self.model, self.data)

    def reset_simulation(self):
        with self.sim_lock:
            self.docked_mods = [False] * self.meta["n_mods"]
            self.lock_fault = False
            self.payload_on = False
            self._rebuild_native_model_unlocked(preserve_state=False, from_gui_thread=True)
            self._reset_state_vars_unlocked()
        self._clear_bench_stats()
        self.wave_widget.clear()
        self._refresh_button_styles()

    def on_install_next_joint(self):
        with self.sim_lock:
            if self.carrier is None or self.carrier.is_busy or self.run_state == "STEP_DYNAMICS_TEST":
                return
            self.auto_cycle = False
            self.chk_auto.blockSignals(True)
            self.chk_auto.setChecked(False)
            self.chk_auto.blockSignals(False)

            if all(self.docked_mods):
                self._start_step_dynamics_test_unlocked()
                return

            if any(self.docked_mods):
                self.eta_settle_start = self._read_current_eta_unlocked()
                self.settle_time = 0.0
                self.run_state = "SETTLE_THEN_INSTALL_ONE"
            else:
                self.run_state = "CARRIER_INSTALL"
                self.carrier.queue_install_next(self.docked_mods)
        self._refresh_button_styles()

    def on_disassemble_all(self):
        with self.sim_lock:
            if self.carrier is None or self.carrier.is_busy or not any(self.docked_mods):
                return
            self.auto_cycle = False
            self.chk_auto.blockSignals(True)
            self.chk_auto.setChecked(False)
            self.chk_auto.blockSignals(False)

            self.eta_settle_start = self._read_current_eta_unlocked()
            self.settle_time = 0.0
            self.run_state = "SETTLE_THEN_DISASSEMBLE"
        self._refresh_button_styles()

    def toggle_lock_fault(self):
        with self.sim_lock:
            fm = self.meta["fault_mod"]
            if not self.docked_mods[fm]:
                return
            if not self.lock_fault:
                qa = self.meta["mj_qpos_adrs"][fm]
                if qa >= 0:
                    self.locked_joint_angle = float(self.data.qpos[qa])
                self.lock_fault = True
                self._rebuild_native_model_unlocked(preserve_state=True, from_gui_thread=True)
            else:
                self.lock_fault = False
                self._rebuild_native_model_unlocked(preserve_state=True, just_unlocked_mod=fm, from_gui_thread=True)
            self._bump_topology_epoch_unlocked()
        self._refresh_button_styles()

    def toggle_payload(self):
        with self.sim_lock:
            self.payload_on = not self.payload_on
            self._rebuild_native_model_unlocked(preserve_state=True, from_gui_thread=True)
            self._bump_topology_epoch_unlocked()
        self._refresh_button_styles()

    def toggle_reconfig(self):
        with self.sim_lock:
            self.reconfig_on = not self.reconfig_on
            self._bump_topology_epoch_unlocked()
        self._refresh_button_styles()

    def toggle_gravity(self):
        with self.sim_lock:
            self.space_mode = not self.space_mode
            self.model.opt.gravity[:] = [0.0, 0.0, 0.0 if self.space_mode else -9.81]
            self._bump_topology_epoch_unlocked()
        self._refresh_button_styles()

    # ------------------------------------------------------------------
    # Local MuJoCo Complete Closed-Loop Control (Computed-Torque via mj_inverse)
    # ------------------------------------------------------------------
    def _compute_local_mj_control_unlocked(
        self, q_cur: np.ndarray, qd_cur: np.ndarray,
        q_des: np.ndarray, qd_des: np.ndarray, qdd_des: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Passivity-Based Inverse-Dynamics Feedforward + Collocated Torque-Space PD:
          tau_cmd = tau_ff(q, qd, qdd_des) + Kp_tau * e_q + Kd_tau * e_qd
        Because feedback is applied directly in collocated torque space rather than multiplied
        by the full rigid inertia M_qq, this avoids the M_qq / M_eff (~28x) Schur-complement
        gain amplification across series-elastic couplers and eliminates high-frequency chatter
        across ALL compliance presets (soft, realistic, stiff, rigid).
        """
        tau_cmd = np.zeros(MAX_NV, dtype=np.float64)
        tau_fb = np.zeros(MAX_NV, dtype=np.float64)
        max_e = 0.0
        if self.model is None or self.data is None or self._ctrl_data is None:
            return tau_cmd, max_e

        self._ctrl_data.qpos[:] = self.data.qpos[:]
        self._ctrl_data.qvel[:] = self.data.qvel[:]
        self._ctrl_data.qacc[:] = 0.0
        self._ctrl_data.qfrc_applied[:] = 0.0
        self._ctrl_data.xfrc_applied[:] = 0.0

        any_active = False
        for i in range(self.meta["n_mods"]):
            da = self.meta["mj_dof_adrs"][i]
            if da < 0 or not self.docked_mods[i] or (self.lock_fault and i == self.meta["fault_mod"]):
                continue
            any_active = True
            qs = self.meta["mod_q_start"][i]
            vs = self.meta["mod_v_start"][i]
            kp = self.meta["mod_kp"][i]
            kd = self.meta["mod_kd"][i]

            if self.meta["specs"][i]["is_ball"]:
                R_c = quat_to_mat(q_cur[qs:qs + 4])
                R_d = quat_to_mat(q_des[qs:qs + 4])
                R_err = R_c.T @ R_d
                e_R = log_so3(R_err)
                max_e = max(max_e, float(np.linalg.norm(e_R)))
                w_des_b = R_err @ qd_des[vs:vs + 3]
                a_des_b = R_err @ qdd_des[vs:vs + 3]
                e_w = w_des_b - qd_cur[vs:vs + 3]
                # Feedforward ONLY desired trajectory acceleration into mj_inverse
                self._ctrl_data.qacc[da:da + 3] = a_des_b
                tau_fb[vs:vs + 3] = kp * e_R + kd * e_w
            else:
                e_q = float(q_des[qs] - q_cur[qs])
                e_qd = float(qd_des[vs] - qd_cur[vs])
                max_e = max(max_e, abs(e_q))
                self._ctrl_data.qacc[da] = float(qdd_des[vs])
                tau_fb[vs] = kp * e_q + kd * e_qd

        if not any_active:
            return tau_cmd, 0.0

        mujoco.mj_inverse(self.model, self._ctrl_data)

        for i in range(self.meta["n_mods"]):
            da = self.meta["mj_dof_adrs"][i]
            if da < 0 or not self.docked_mods[i] or (self.lock_fault and i == self.meta["fault_mod"]):
                continue
            vs = self.meta["mod_v_start"][i]
            vl = self.meta["mod_v_len"][i]
            tau_ff_i = self._ctrl_data.qfrc_inverse[da:da + vl]
            tau_cmd[vs:vs + vl] = np.clip(tau_ff_i + tau_fb[vs:vs + vl], -260.0, 260.0)

        return tau_cmd, max_e

    def _capture_mj_ground_truth_snapshot_unlocked(
        self, q_cur: np.ndarray, qd_cur: np.ndarray, tau_applied: np.ndarray
    ) -> Dict:
        """
        Captures a single synchronized MuJoCo physical snapshot (after mj_forward with
        applied torques) containing exact inputs & ground-truth outputs for remote RDL
        RNEA, CRBA, and ABA verification.
        """
        qdd_mj = np.zeros(MAX_NV, dtype=np.float64)
        tau_mj_rnea = np.zeros(MAX_NV, dtype=np.float64)
        M_mj_pad = np.zeros((MAX_NV, MAX_NV), dtype=np.float64)
        max_flex_deg = 0.0

        for fqa in self.meta["mj_flex_qpos_adrs"]:
            if fqa >= 0:
                deg = quat_angle_deg(self.data.qpos[fqa:fqa + 4])
                if deg > max_flex_deg:
                    max_flex_deg = deg

        # Extract true forward-dynamics acceleration qacc_mj from data.qacc (ABA ground truth & RNEA input)
        for i in range(self.meta["n_mods"]):
            da = self.meta["mj_dof_adrs"][i]
            if da < 0 or not self.docked_mods[i] or (self.lock_fault and i == self.meta["fault_mod"]):
                continue
            vs = self.meta["mod_v_start"][i]
            vl = self.meta["mod_v_len"][i]
            qdd_mj[vs:vs + vl] = self.data.qacc[da:da + vl]

        # Extract exact MuJoCo inverse dynamics torque at live (qpos, qvel, data.qacc) (RNEA ground truth)
        self._id_data.qpos[:] = self.data.qpos[:]
        self._id_data.qvel[:] = self.data.qvel[:]
        self._id_data.qacc[:] = self.data.qacc[:]
        self._id_data.qfrc_applied[:] = 0.0
        self._id_data.xfrc_applied[:] = 0.0
        mujoco.mj_inverse(self.model, self._id_data)

        for i in range(self.meta["n_mods"]):
            da = self.meta["mj_dof_adrs"][i]
            if da < 0 or not self.docked_mods[i] or (self.lock_fault and i == self.meta["fault_mod"]):
                continue
            vs = self.meta["mod_v_start"][i]
            vl = self.meta["mod_v_len"][i]
            tau_mj_rnea[vs:vs + vl] = self._id_data.qfrc_inverse[da:da + vl]

        # Extract exact MuJoCo active Mass Matrix M_mj via mj_fullM (CRBA ground truth)
        act_mj_dofs = self._active_mj_dof_indices_unlocked()
        n_act = len(act_mj_dofs)
        if n_act > 0 and self.model.nv > 0:
            M_full = np.zeros((self.model.nv, self.model.nv), dtype=np.float64, order="C")
            try:
                mujoco.mj_fullM(self.model, self.data, M_full)     # MuJoCo >= 3.10
            except TypeError:
                mujoco.mj_fullM(self.model, M_full, self.data.qM)  # MuJoCo <= 3.9
            idx = np.asarray(act_mj_dofs, dtype=np.intp)
            M_mj_pad[:n_act, :n_act] = M_full[np.ix_(idx, idx)]

        self._snapshot_seq += 1
        return {
            "seq": self._snapshot_seq,
            "sim_time": float(self.data.time),
            "scene_id": self.scene_id,
            "flags": self._current_flags_unlocked(),
            "epoch": self.topology_epoch,
            "inst_mask": self._current_installed_mask_unlocked(),
            "locked_angle": float(self.locked_joint_angle),
            "payload_mass": float(self.payload_mass if self.payload_on else 0.0),
            "gravity": np.array(self.model.opt.gravity, dtype=np.float64),
            "q": q_cur.copy(),
            "qd": qd_cur.copy(),
            "qdd_mj": qdd_mj,
            "tau_in": tau_applied.copy(),
            "tau_mj_rnea": tau_mj_rnea,
            "M_mj_pad": M_mj_pad,
            "active_vs": self._active_v_indices_unlocked(),
            "flex_deg": max_flex_deg,
            "in_step_test": (self.run_state == "STEP_DYNAMICS_TEST"),
            "reconfig_on": self.reconfig_on,
        }

    # ------------------------------------------------------------------
    # C2 Trajectories (Works uniformly for Revolute & Spherical ZYX Euler)
    # ------------------------------------------------------------------
    def _eval_step_test_eta_unlocked(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        total_nv = self.meta["total_nv"]
        eta_dock = self.meta["eta_dock"]
        spec = self.meta["sine_spec"]
        bias, amp, freq, phase = spec["bias"], spec["amp"], spec["freq"], spec["phase"]

        t_up = self.STEP_RAMP_UP
        t_w_end = t_up + self.STEP_WAVE_DUR
        t_down = self.STEP_RAMP_DOWN
        t_tot = self.STEP_TOTAL_DUR

        if t < t_up:
            p, dp, d2p = min_jerk(t / t_up)
            b_s, b_ds, b_d2s = p, dp / t_up, d2p / (t_up ** 2)
            e, de, d2e = b_s, b_ds, b_d2s
        elif t < t_w_end:
            b_s, b_ds, b_d2s = 1.0, 0.0, 0.0
            e, de, d2e = 1.0, 0.0, 0.0
        elif t < t_tot:
            b_s, b_ds, b_d2s = 1.0, 0.0, 0.0
            p, dp, d2p = min_jerk((t - t_w_end) / t_down)
            e, de, d2e = 1.0 - p, -dp / t_down, -d2p / (t_down ** 2)
        else:
            b_s, b_ds, b_d2s = 1.0, 0.0, 0.0
            e, de, d2e = 0.0, 0.0, 0.0

        eta = np.zeros(MAX_NV, dtype=np.float64)
        eta_d = np.zeros(MAX_NV, dtype=np.float64)
        eta_dd = np.zeros(MAX_NV, dtype=np.float64)

        active_vs = set(self._active_v_indices_unlocked())
        for v in range(total_nv):
            if v not in active_vs:
                continue
            dq_b = float(eta_dock[v] - self.eta_step_start[v])
            qb = float(self.eta_step_start[v]) + b_s * dq_b
            qdb = b_ds * dq_b
            qddb = b_d2s * dq_b

            w = 2.0 * math.pi * float(freq[v])
            ang = w * t + float(phase[v])
            sv, cv = math.sin(ang), math.cos(ang)
            g = float(bias[v]) + float(amp[v]) * sv
            gd = float(amp[v]) * w * cv
            gdd = -float(amp[v]) * (w ** 2) * sv

            eta[v] = qb + e * g
            eta_d[v] = qdb + de * g + e * gd
            eta_dd[v] = qddb + d2e * g + 2.0 * de * gd + e * gdd

        return eta, eta_d, eta_dd

    def _eval_full_sine_eta_unlocked(self, t: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        total_nv = self.meta["total_nv"]
        eta_dock = self.meta["eta_dock"]
        spec = self.meta["sine_spec"]
        bias, amp, freq, phase = spec["bias"], spec["amp"], spec["freq"], spec["phase"]

        if t < self.FULL_SINE_RAMP:
            r, dr, d2r = min_jerk(t / self.FULL_SINE_RAMP)
            rd = dr / self.FULL_SINE_RAMP
            rdd = d2r / (self.FULL_SINE_RAMP ** 2)
        else:
            r, rd, rdd = 1.0, 0.0, 0.0

        eta = np.zeros(MAX_NV, dtype=np.float64)
        eta_d = np.zeros(MAX_NV, dtype=np.float64)
        eta_dd = np.zeros(MAX_NV, dtype=np.float64)

        active_vs = set(self._active_v_indices_unlocked())
        for v in range(total_nv):
            if v not in active_vs:
                continue
            w = 2.0 * math.pi * float(freq[v])
            ang = w * t + float(phase[v])
            sv, cv = math.sin(ang), math.cos(ang)
            g = float(bias[v]) + float(amp[v]) * sv
            gd = float(amp[v]) * w * cv
            gdd = -float(amp[v]) * (w ** 2) * sv

            eta[v] = float(eta_dock[v]) + r * g
            eta_d[v] = rd * g + r * gd
            eta_dd[v] = rdd * g + 2.0 * rd * gd + r * gdd

        return eta, eta_d, eta_dd

    def _compute_reference_unlocked(self, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_mods = self.meta["n_mods"]
        total_nv = self.meta["total_nv"]
        eta_dock = self.meta["eta_dock"]

        eta = np.zeros(MAX_NV, dtype=np.float64)
        eta_d = np.zeros(MAX_NV, dtype=np.float64)
        eta_dd = np.zeros(MAX_NV, dtype=np.float64)

        n_inst = sum(1 for d in self.docked_mods if d)
        cur_dof = self._current_installed_dof_unlocked()

        if self.run_state == "CARRIER_INSTALL":
            eta[:] = self.eta_hold_ref
            self.phase_text = f"Base->Tip ({cur_dof}/{total_nv} DOF): {self.carrier.status_text if self.carrier else ''}"
            if self.carrier is not None and not self.carrier.is_busy and n_inst > 0:
                self._start_step_dynamics_test_unlocked()

        elif self.run_state == "STEP_DYNAMICS_TEST":
            self.step_test_time += dt
            eta, eta_d, eta_dd = self._eval_step_test_eta_unlocked(self.step_test_time)
            last_lbl = self.meta["specs"][max(0, n_inst - 1)]["label"].split()[0]
            self.phase_text = (
                f"Stage {n_inst}/{n_mods} [{last_lbl} -> {cur_dof}-DOF] Sine Test "
                f"({self.step_test_time:.1f}/{self.STEP_TOTAL_DUR:.1f}s)"
            )
            if self.step_test_time >= self.STEP_TOTAL_DUR:
                self._record_completed_stage_unlocked()
                for v in self._active_v_indices_unlocked():
                    self.eta_hold_ref[v] = eta_dock[v]

                if self.auto_cycle:
                    if not all(self.docked_mods):
                        self.run_state = "CARRIER_INSTALL"
                        self.carrier.queue_install_next(self.docked_mods)
                    else:
                        self.run_state = "FULL_SINE_TEST"
                        self.full_sine_time = 0.0
                else:
                    if all(self.docked_mods):
                        self.run_state = "FULL_SINE_TEST"
                        self.full_sine_time = 0.0
                    else:
                        self.run_state = "MANUAL_IDLE"

        elif self.run_state == "FULL_SINE_TEST":
            self.full_sine_time += dt
            eta, eta_d, eta_dd = self._eval_full_sine_eta_unlocked(self.full_sine_time)
            self.phase_text = f"Full {total_nv}-DOF Assembled | Continuous C2 Sine Tracking (t={self.full_sine_time:.1f}s)"

        elif self.run_state in ("SETTLE_THEN_INSTALL_ONE", "SETTLE_THEN_DISASSEMBLE"):
            self.settle_time += dt
            s, vs, acc_s = min_jerk(self.settle_time / self.SETTLE_DUR)
            for v in self._active_v_indices_unlocked():
                dq = float(eta_dock[v] - self.eta_settle_start[v])
                eta[v] = float(self.eta_settle_start[v]) + s * dq
                eta_d[v] = (vs / self.SETTLE_DUR) * dq
                eta_dd[v] = (acc_s / (self.SETTLE_DUR ** 2)) * dq
            self.phase_text = "Settling to Assembly-Ready Pose..."
            if self.settle_time >= self.SETTLE_DUR:
                for v in self._active_v_indices_unlocked():
                    self.eta_hold_ref[v] = eta_dock[v]
                if self.run_state == "SETTLE_THEN_INSTALL_ONE":
                    self.run_state = "CARRIER_INSTALL"
                    self.carrier.queue_install_next(self.docked_mods)
                else:
                    self.run_state = "CARRIER_DISASSEMBLE"
                    self.carrier.queue_disassemble_all(self.docked_mods)

        elif self.run_state == "CARRIER_DISASSEMBLE":
            eta[:] = self.eta_hold_ref
            self.phase_text = f"Disassembling ({cur_dof}/{total_nv} DOF): {self.carrier.status_text if self.carrier else ''}"
            if self.carrier is not None and not self.carrier.is_busy:
                self.run_state = "MANUAL_IDLE"
                self.stage_results.clear()

        else:  # MANUAL_IDLE
            eta[:] = self.eta_hold_ref
            self.phase_text = (
                f"Ready ({cur_dof}/{total_nv} DOF Installed) - Click 'Install +1' or enable Auto"
                if cur_dof > 0 else "Empty Base Pedestal (0-DOF) - Click 'Install +1' or enable Auto"
            )

        if self.lock_fault and self.docked_mods[self.meta["fault_mod"]]:
            fv = self.meta["mod_v_start"][self.meta["fault_mod"]]
            eta[fv] = self.locked_joint_angle
            eta_d[fv] = 0.0
            eta_dd[fv] = 0.0

        return self._eta_to_targets(eta, eta_d, eta_dd)

    def _current_flags_unlocked(self) -> int:
        f = 0
        if any(self.docked_mods):
            f |= TOPO_FLAG_DOCKED_MODULE
        if self.lock_fault and self.docked_mods[self.meta["fault_mod"]]:
            f |= TOPO_FLAG_LOCK_FAULT_JOINT
        if self.payload_on:
            f |= TOPO_FLAG_PAYLOAD_ATTACHED
        if self.reconfig_on:
            f |= TOPO_FLAG_RECONFIG_ENABLED
        if self.space_mode:
            f |= TOPO_FLAG_SPACE_0G_MODE
        return f

    # ------------------------------------------------------------------
    # Thread 1: Local 1 kHz MuJoCo Complete Modeling & Closed-Loop Control
    # ------------------------------------------------------------------
    def _sim_loop(self):
        snap_divider = 0
        while self._running:
            t_wall0 = time.perf_counter()

            with self.sim_lock:
                if self.model is None or self.data is None:
                    time.sleep(0.01)
                    continue

                dt_sim = float(self.model.opt.timestep)
                q_des, qd_des, qdd_des = self._compute_reference_unlocked(dt_sim)

                q_cur = np.zeros(MAX_NQ, dtype=np.float64)
                qd_cur = np.zeros(MAX_NV, dtype=np.float64)
                for i in range(self.meta["n_mods"]):
                    qs, ql = self.meta["mod_q_start"][i], self.meta["mod_q_len"][i]
                    vs, vl = self.meta["mod_v_start"][i], self.meta["mod_v_len"][i]
                    qa = self.meta["mj_qpos_adrs"][i]
                    da = self.meta["mj_dof_adrs"][i]
                    if qa >= 0 and da >= 0:
                        q_cur[qs:qs + ql] = self.data.qpos[qa:qa + ql]
                        qd_cur[vs:vs + vl] = self.data.qvel[da:da + vl]
                    elif self.meta["specs"][i]["is_ball"]:
                        q_cur[qs:qs + 4] = [1.0, 0.0, 0.0, 0.0]
                    elif self.lock_fault and i == self.meta["fault_mod"]:
                        q_cur[qs] = self.locked_joint_angle

                # 1. Local MuJoCo Complete Closed-Loop Computed-Torque Control
                tau_ctrl, trk_err = self._compute_local_mj_control_unlocked(
                    q_cur, qd_cur, q_des, qd_des, qdd_des
                )
                self.cur_tau_mj[:] = tau_ctrl
                self.cur_track_err_rad = trk_err
                self.max_track_err = max(self.max_track_err, trk_err)

                self.data.qfrc_applied[:] = 0.0
                for i in range(self.meta["n_mods"]):
                    da = self.meta["mj_dof_adrs"][i]
                    if da >= 0 and self.docked_mods[i] and not (self.lock_fault and i == self.meta["fault_mod"]):
                        vs, vl = self.meta["mod_v_start"][i], self.meta["mod_v_len"][i]
                        self.data.qfrc_applied[da:da + vl] = tau_ctrl[vs:vs + vl]

                # 2. Evaluate exact forward dynamics at current (q, qd, tau_ctrl) & publish snapshot
                snap_divider += 1
                if snap_divider >= 2:  # Up to 500 Hz ground-truth snapshots for remote RDL benchmark
                    snap_divider = 0
                    mujoco.mj_forward(self.model, self.data)
                    snap = self._capture_mj_ground_truth_snapshot_unlocked(q_cur, qd_cur, tau_ctrl)
                    self.cur_flex_deflect_deg = snap["flex_deg"]
                    self.max_flex_deflect_deg = max(self.max_flex_deflect_deg, snap["flex_deg"])
                    if self.run_state == "STEP_DYNAMICS_TEST":
                        with self.bench_lock:
                            self._stage_peak_flex = max(self._stage_peak_flex, snap["flex_deg"])
                            self._stage_peak_track = max(self._stage_peak_track, trk_err)
                    self._latest_snapshot = snap

                # 3. Step Carrier Assembly Robot & MuJoCo Physics
                prev_model = self.model
                if self.carrier is not None:
                    self.data = self.carrier.step_and_apply_control(
                        self.data, dt_sim, self._on_carrier_dock_change_unlocked
                    )
                if self.model is prev_model:
                    mujoco.mj_step(self.model, self.data)

            rem = 0.001 - (time.perf_counter() - t_wall0)
            if rem > 0.00015:
                time.sleep(rem)

    # ------------------------------------------------------------------
    # Thread 2: Asynchronous Remote RDL Benchmark (RNEA / CRBA / ABA)
    # ------------------------------------------------------------------
    def _rdl_bench_loop(self):
        last_sent_seq = -1
        while self._running:
            if not self.transport_client.connected:
                if self.transport_client.transport == "tcp":
                    now_w = time.perf_counter()
                    if now_w - self._last_tcp_reconnect_wall >= 1.0:
                        self._last_tcp_reconnect_wall = now_w
                        self.transport_client.connect(
                            "tcp", self.transport_client.host, self.transport_client.port
                        )
                time.sleep(0.02)
                continue

            snap = self._latest_snapshot
            if snap is None or snap["seq"] == last_sent_seq:
                time.sleep(0.002)
                continue

            with self.bench_lock:
                gen_before = self.bench_reset_gen

            last_sent_seq = snap["seq"]
            tx_bytes = struct.pack(
                SIM_TO_RDL_FMT,
                MAGIC_SIM_TO_RDL,
                snap["seq"],
                snap["sim_time"],
                snap["scene_id"],
                snap["flags"],
                snap["epoch"],
                snap["inst_mask"],
                snap["locked_angle"],
                snap["payload_mass"],
                *snap["gravity"].tolist(),
                *snap["q"].tolist(),
                *snap["qd"].tolist(),
                *snap["qdd_mj"].tolist(),
                *snap["tau_in"].tolist(),
            )

            resp = self.transport_client.exchange(tx_bytes, expected_seq=snap["seq"])
            if resp is None:
                with self.bench_lock:
                    self.link_alive = False
                time.sleep(0.02)
                continue

            # Compare RDL RNEA / CRBA / ABA against THIS EXACT MuJoCo snapshot!
            synced = (
                resp["ack_seq"] == snap["seq"]
                and resp["applied_epoch"] == snap["epoch"]
                and resp["applied_scene_id"] == snap["scene_id"]
            )
            active_vs = snap["active_vs"]

            with self.bench_lock:
                # Discard replies that were already in-flight before a scene/flex reset
                if self.bench_reset_gen != gen_before:
                    continue

                self.link_alive = True
                self.latest_rdl = resp

                if active_vs and synced:
                    err_rnea = float(np.linalg.norm(resp["tau_rnea"][active_vs] - snap["tau_mj_rnea"][active_vs]))
                    err_crba = float(np.linalg.norm(resp["M"] - snap["M_mj_pad"], ord="fro"))
                    err_aba  = float(np.linalg.norm(resp["qdd_aba"][active_vs] - snap["qdd_mj"][active_vs]))

                    self.cur_err_rnea = err_rnea
                    self.cur_err_crba = err_crba
                    self.cur_err_aba  = err_aba
                    self.peak_err_rnea = max(self.peak_err_rnea, err_rnea)
                    self.peak_err_crba = max(self.peak_err_crba, err_crba)
                    self.peak_err_aba  = max(self.peak_err_aba,  err_aba)

                    self.rnea_t_samples.append(float(resp["t_rnea_us"]))
                    self.crba_t_samples.append(float(resp["t_crba_us"]))
                    self.aba_t_samples.append(float(resp["t_aba_us"]))
                    self.bench_count += 1

                    if snap["in_step_test"]:
                        self._stage_peak_rnea = max(self._stage_peak_rnea, err_rnea)
                        self._stage_peak_crba = max(self._stage_peak_crba, err_crba)
                        self._stage_peak_aba  = max(self._stage_peak_aba,  err_aba)
                        self._stage_rnea_ts.append(float(resp["t_rnea_us"]))
                        self._stage_crba_ts.append(float(resp["t_crba_us"]))
                        self._stage_aba_ts.append(float(resp["t_aba_us"]))
                        self._stage_rebuild_us = float(resp["t_rebuild_us"])

                    now_wall = time.perf_counter()
                    if now_wall - self._last_console_print_wall >= 0.5:
                        self._last_console_print_wall = now_wall
                        sc_short = ["UR-6DOF", "DualBranch", "X-BallBase"][snap["scene_id"]]
                        print(
                            f"[RDL Bench] {sc_short} | {len(active_vs):2d}-DOF | "
                            f"Flex={self.flex_preset}({snap['flex_deg']:4.2f}deg) | "
                            f"Time(RNEA/CRBA/ABA) = {_fmt_us(resp['t_rnea_us'])}/{_fmt_us(resp['t_crba_us'])}/{_fmt_us(resp['t_aba_us'])} us "
                            f"(Total={resp['t_total_us']:.1f} us)",
                            flush=True,
                        )
                elif not active_vs:
                    self.cur_err_rnea = 0.0
                    self.cur_err_crba = 0.0
                    self.cur_err_aba  = 0.0

    # ------------------------------------------------------------------
    # Optional 3D Kinematic Tree Overlay Renderer
    # ------------------------------------------------------------------
    def _render_3d_overlay(self, scn: mujoco.MjvScene):
        if not self.show_skeleton_overlay:
            return

        def add_sphere(pos, radius, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, int(mujoco.mjtGeom.mjGEOM_SPHERE),
                np.array([radius, 0.0, 0.0], dtype=np.float64),
                np.asarray(pos, dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(),
                np.array(rgba, dtype=np.float32),
            )
            scn.ngeom += 1

        def add_line(p1, p2, width, rgba):
            if scn.ngeom >= scn.maxgeom:
                return
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, int(mujoco.mjtGeom.mjGEOM_CAPSULE),
                np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64),
                np.eye(3, dtype=np.float64).ravel(), np.array(rgba, dtype=np.float32),
            )
            mujoco.mjv_connector(
                g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), width,
                np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64),
            )
            scn.ngeom += 1

        jpos: List[Optional[np.ndarray]] = []
        for idx in range(self.meta["n_mods"]):
            jid = self.meta["mj_jnt_ids"][idx]
            bid = self.meta["mj_link_body_ids"][idx]
            if jid >= 0:
                jpos.append(self.data.xanchor[jid].copy())
            elif bid >= 0:
                jpos.append(self.data.xpos[bid].copy())
            else:
                jpos.append(None)

        fm = self.meta["fault_mod"]
        applied_mask = int(self.latest_rdl.get("applied_module_mask", 0))

        def mod_rgba(idx: int):
            if not self.docked_mods[idx]:
                return [0.96, 0.62, 0.12, 0.55]
            if idx == fm and self.lock_fault:
                return [0.95, 0.22, 0.22, 0.95]
            if applied_mask & (1 << idx):
                if self.meta["specs"][idx]["is_ball"]:
                    return [0.55, 0.25, 0.95, 0.95]
                return [0.08, 0.90, 0.45, 0.95] if idx >= 3 else [0.0, 0.85, 0.98, 0.90]
            return [0.95, 0.20, 0.20, 0.95]

        for idx, pos in enumerate(jpos):
            if pos is not None and self.docked_mods[idx]:
                r = 0.026 if self.meta["specs"][idx]["is_ball"] else 0.018
                add_sphere(pos, r, mod_rgba(idx))

        for u, v, req_m in self.meta["overlay_edges"]:
            if not self.docked_mods[req_m] or jpos[u] is None or jpos[v] is None:
                continue
            add_line(jpos[u], jpos[v], 0.006, mod_rgba(v))

        for gid, m_idx, req_m in self.meta["ee_geoms"]:
            if gid < 0 or not self.docked_mods[req_m] or jpos[m_idx] is None:
                continue
            add_line(jpos[m_idx], self.data.geom_xpos[gid], 0.005, mod_rgba(m_idx))

    # ------------------------------------------------------------------
    # 30 Hz UI Refresh & Report Export
    # ------------------------------------------------------------------
    def _refresh_gui(self):
        self.viewport.update()
        with self.sim_lock:
            sid = self.scene_id
            fp = self.flex_preset
            inst_mask = self._current_installed_mask_unlocked()
            active_vs = self._active_v_indices_unlocked()
            lock_f = self.lock_fault
            pay_on = self.payload_on
            rec_on = self.reconfig_on
            phase = self.phase_text
            tau_mj = self.cur_tau_mj.copy()
            flex_deg = self.cur_flex_deflect_deg
            max_flx = self.max_flex_deflect_deg
            ev_mk = self.pending_event_marker
            self.pending_event_marker = False
            n_passed = sum(1 for r in self.stage_results if r["verdict"] == "PASS")
            n_mods = self.meta["n_mods"]
            sim_t = float(self.data.time) if self.data is not None else 0.0

        with self.bench_lock:
            rdl = dict(self.latest_rdl)
            alive = self.link_alive
            e_rnea = self.cur_err_rnea
            e_crba = self.cur_err_crba
            e_aba  = self.cur_err_aba
            pr = self.peak_err_rnea
            pc = self.peak_err_crba
            pa = self.peak_err_aba
            r_avg, _, r_p99, r_max = _stats_summary(self.rnea_t_samples)
            c_avg, _, c_p99, c_max = _stats_summary(self.crba_t_samples)
            a_avg, _, a_p99, a_max = _stats_summary(self.aba_t_samples)

        self._refresh_button_styles()

        proto = self.transport_client.transport.upper()
        rtt = self.transport_client.last_rtt_ms
        if alive:
            self.lbl_link.setText(
                f"RDL ONLINE ({proto} {self.transport_client.host}:{self.transport_client.port} | "
                f"RTT:{rtt:.2f}ms) | {phase}"
            )
            self.lbl_link.setStyleSheet("font-weight: bold; color: #059669;")
        else:
            self.lbl_link.setText(
                f"RDL OFFLINE (Local MuJoCo Active) | {phase}"
            )
            self.lbl_link.setStyleSheet("font-weight: bold; color: #b45309;")

        applied_mask = int(rdl.get("applied_module_mask", 0)) if alive else inst_mask
        disp_dof = int(rdl["active_dof"]) if alive else len(active_vs)
        self.topo_matrix_widget.update_state(sid, disp_dof, inst_mask, applied_mask, lock_f, pay_on, rec_on, rdl["M"])

        tau_rdl = rdl["tau_rnea"] if (alive and rdl.get("applied_scene_id") == sid) else np.zeros(MAX_NV, dtype=np.float64)
        self.wave_widget.push_sample(
            e_rnea, e_crba, e_aba,
            rdl["t_rnea_us"] if alive else 0.0,
            rdl["t_crba_us"] if alive else 0.0,
            rdl["t_aba_us"]  if alive else 0.0,
            flex_deg, tau_rdl, active_vs, ev_mk,
            sim_time=sim_t,
        )

        tot_wcet = rdl["t_rnea_wcet_us"] + rdl["t_crba_wcet_us"] + rdl["t_aba_wcet_us"]
        margin_pct = max(0.0, 100.0 * (1.0 - tot_wcet / 1000.0))

        summary = (
            #f"[1] Stages ({fp:<9}) : {n_passed}/{n_mods} PASS | Mask: 0x{inst_mask:03X} | Flex: {flex_deg:.2f}deg (Peak:{max_flx:.2f}deg)\n"
            f"[1] Stages  : {n_passed}/{n_mods} PASS | Mask: 0x{inst_mask:03X} | Flex: {flex_deg:.2f}deg (Peak:{max_flx:.2f}deg)\n"
            f"[2] RDL Time Avg/P99  : RNEA {_fmt_us(r_avg)}/{_fmt_us(r_p99)} | CRBA {_fmt_us(c_avg)}/{_fmt_us(c_p99)} | ABA {_fmt_us(a_avg)}/{_fmt_us(a_p99)} us\n"
            f"[3] C++ RT & Rebuild  : Total {rdl['t_total_us']:4.1f}us (1kHz Margin:{margin_pct:.1f}%) | "
            f"Rebuild:{rdl['t_rebuild_us']:4.1f}us | Alloc:{rdl['rt_heap_allocs']} | Drop:{rdl['rt_drop_count']}"
        )
        self.lbl_conclusion.setText(summary)

    def export_report(self):
        out_dir = QFileDialog.getExistingDirectory(self, "Select Directory for Verification Report", os.getcwd())
        if not out_dir:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        with self.sim_lock:
            sid = self.scene_id
            fp = self.flex_preset
            has_ball = bool(self.meta["has_ball_base"])
            inst_mask_str = f"0x{self._current_installed_mask_unlocked():03X}"
            max_flx = self.max_flex_deflect_deg
            max_trk = self.max_track_err
            stages_copy = list(self.stage_results)
        with self.bench_lock:
            rdl = dict(self.latest_rdl)
            r_avg, r_med, r_p99, r_max = _stats_summary(self.rnea_t_samples)
            c_avg, c_med, c_p99, c_max = _stats_summary(self.crba_t_samples)
            a_avg, a_med, a_p99, a_max = _stats_summary(self.aba_t_samples)
            pr, pc, pa = self.peak_err_rnea, self.peak_err_crba, self.peak_err_aba
            cnt = self.bench_count

        report = {
            "timestamp": ts,
            "architecture": "local_mujoco_modeling_and_control__remote_rdl_rnea_crba_aba",
            "scene_id": sid,
            "scene_name": SCENE_DISPLAY_NAMES[sid],
            "mujoco_flex_preset": fp,
            "has_spherical_ball_base": has_ball,
            "installed_module_mask": inst_mask_str,
            "transport": self.transport_client.transport,
            "target_host": f"{self.transport_client.host}:{self.transport_client.port}",
            "rtt_ms": round(self.transport_client.last_rtt_ms, 3),
            "active_dof": int(rdl["active_dof"]),
            "benchmark_samples": int(cnt),
            "peak_coupler_flex_deflection_deg": round(max_flx, 3),
            "local_tracking_error_peak_rad": round(max_trk, 5),
            "accuracy_peak": {
                "rnea_l2_nm": float(pr),
                "crba_frobenius_kgm2": float(pc),
                "aba_l2_rad_s2": float(pa),
            },
            "timing_us": {
                "rnea": {"avg": round(r_avg, 2), "median": round(r_med, 2), "p99": round(r_p99, 2), "wcet": round(max(r_max, rdl["t_rnea_wcet_us"]), 2)},
                "crba": {"avg": round(c_avg, 2), "median": round(c_med, 2), "p99": round(c_p99, 2), "wcet": round(max(c_max, rdl["t_crba_wcet_us"]), 2)},
                "aba":  {"avg": round(a_avg, 2), "median": round(a_med, 2), "p99": round(a_p99, 2), "wcet": round(max(a_max, rdl["t_aba_wcet_us"]), 2)},
                "rebuild_last_us": round(rdl["t_rebuild_us"], 2),
                "rt_jitter_max_us": round(rdl["t_rt_jitter_max_us"], 2),
            },
            "rt_drop_count": int(rdl["rt_drop_count"]),
            "rt_heap_allocs": int(rdl["rt_heap_allocs"]),
            "per_stage_results": stages_copy,
        }

        json_path = os.path.join(out_dir, f"rdl_bench_report_{ts}.json")
        md_path = os.path.join(out_dir, f"rdl_bench_report_{ts}.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)

        md_lines = [
            f"# Remote RDL (RNEA / CRBA / ABA) vs Local MuJoCo Benchmark Report ({ts})",
            "",
            f"- **Robot Configuration**: `{report['scene_name']}`",
            f"- **MuJoCo Plant Compliance**: `{fp}` (Peak Elastic Deflection: `{report['peak_coupler_flex_deflection_deg']} deg`)",
            f"- **Control Ownership**: `Local MuJoCo Full Modeling & Closed-Loop Control`",
            f"- **Remote RDL Role**: `Pure Rigid-Body RNEA / CRBA / ABA Compute Engine`",
            f"- **Transport**: `{report['transport'].upper()}` -> `{report['target_host']}` (RTT: `{report['rtt_ms']} ms`, Samples: `{cnt}`)",
            "",
            "## Per-Algorithm Timing & Accuracy Statistics",
            "",
            "| Algorithm | Peak Discrepancy vs MuJoCo | Avg (us) | Median (us) | P99 (us) | WCET (us) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| **RNEA** (Inverse Dynamics) | `{_fmt_err(pr)} Nm` | `{report['timing_us']['rnea']['avg']}` | `{report['timing_us']['rnea']['median']}` | `{report['timing_us']['rnea']['p99']}` | `{report['timing_us']['rnea']['wcet']}` |",
            f"| **CRBA** (Mass Matrix) | `{_fmt_err(pc)} kg·m²` | `{report['timing_us']['crba']['avg']}` | `{report['timing_us']['crba']['median']}` | `{report['timing_us']['crba']['p99']}` | `{report['timing_us']['crba']['wcet']}` |",
            f"| **ABA** (Forward Dynamics) | `{_fmt_err(pa)} rad/s²` | `{report['timing_us']['aba']['avg']}` | `{report['timing_us']['aba']['median']}` | `{report['timing_us']['aba']['p99']}` | `{report['timing_us']['aba']['wcet']}` |",
            "",
            f"- **RT Heap Allocations / Dropped Ticks**: `{report['rt_heap_allocs']} / {report['rt_drop_count']}` | **Last Shadow Graph Rebuild**: `{report['timing_us']['rebuild_last_us']} us`",
            "",
            "## Per-Stage Progressive Assembly (0 -> N DOF) Results",
            "",
            "| Stage | Active DOF | Installed Module | Flex (deg) | Peak RNEA Err (Nm) | Peak CRBA Err | Peak ABA Err (rad/s²) | Avg RNEA/CRBA/ABA (us) | Status |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for sr in stages_copy:
            md_lines.append(
                f"| `#{sr['stage_mod']}` | `{sr['stage_dof']}-DOF` | {sr['joint_installed']} | "
                f"`{sr['peak_flex_deg']}` | `{_fmt_err(sr['peak_err_rnea_nm'])}` | "
                f"`{_fmt_err(sr['peak_err_crba_f'])}` | `{_fmt_err(sr['peak_err_aba'])}` | "
                f"`{sr['t_rnea_avg_us']}/{sr['t_crba_avg_us']}/{sr['t_aba_avg_us']}` | **{sr['verdict']}** |"
            )

        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")

        QMessageBox.information(self, "Report Exported", f"Benchmark report saved:\n{md_path}\n{json_path}")

    def closeEvent(self, event):
        self._running = False
        if self.sim_thread.is_alive():
            self.sim_thread.join(timeout=0.5)
        if self.bench_thread.is_alive():
            self.bench_thread.join(timeout=0.5)
        self.transport_client.disconnect()
        super().closeEvent(event)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Local MuJoCo Control + Remote RDL RNEA/CRBA/ABA Benchmark GUI"
    )
    parser.add_argument("--transport", choices=["udp", "tcp"], default="tcp", help="UDP (local/LAN) or TCP (remote)")
    parser.add_argument("--host", default="192.168.1.1", help="Target IP of Remote C++ RDL server")
    parser.add_argument("--port", type=int, default=5601, help="Target UDP/TCP port")
    parser.add_argument("--scene", type=int, choices=[0, 1, 2], default=1,
                        help="Initial scene: 0=UR-6DOF, 1=Dual-Branch, 2=X-Shape (Spherical Base)")
    parser.add_argument("--flex", choices=["realistic", "soft", "stiff", "rigid"], default="rigid",
                        help="Initial MuJoCo mechanical compliance preset (default: realistic)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = QApplication(sys.argv)
    win = TopologyShowcaseWindow(
        init_transport=args.transport,
        init_host=args.host,
        init_port=args.port,
        init_scene=args.scene,
        init_flex=args.flex,
    )
    win.show()
    sys.exit(app.exec_())
