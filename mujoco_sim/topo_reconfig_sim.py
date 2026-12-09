#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
topo_reconfig_sim.py
Multi-Configuration MuJoCo 3D Showcase & Processor-in-the-Loop (PIL) Verification GUI
for RDL Dynamic Topology Reconstruction.

Features:
  - Realistic procedural industrial CAD meshes & studio lighting in `topo_assets/`
  - Large 6-DOF Heavy-Duty Industrial Carrier Robot with articulated 2-finger parallel
    gripper that picks dockable modules from a staging workstation and performs coaxial
    assembly / disassembly onto the target modular robot (no self-assembly!)
  - 3 Selectable Target Modular Robot Configurations via GUI Dropdown:
      0. UR-Style 6-DOF Arm        : 3-DOF UR Base Arm + Carrier-Assembled 3-DOF Wrist (3 -> 6 DOF)
      1. Dual-Branch Y-Tree Robot  : 2-DOF Torso + Left 3-DOF Arm + Carrier-Assembled Right Arm (5 -> 8 DOF)
      2. X-Shape 4-Branch Robot    : 2-DOF Hub + 2 Fixed & 2 Carrier-Assembled Limbs (6 -> 8 -> 10 DOF)

Connects to Cross-Platform (Windows / macOS / Linux / Raspberry Pi) C++ RDL Controller:
  - Local / Direct LAN : Raw UDP (sub-millisecond latency)
  - Remote Network     : Raw TCP (TCP_NODELAY, reliable framed stream)

Usage:
  pip install mujoco numpy PyQt5 PyOpenGL
  python3 topo_reconfig_sim.py --transport udp --host 127.0.0.1 --port 5600
  python3 topo_reconfig_sim.py --transport tcp --host <remote_ip> --port 5600 --scene 2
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

# Ensure local `topo_assets` package resolves regardless of current working directory
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from topo_assets import (
    SCENE_UR_SERIAL,
    SCENE_DUAL_BRANCH,
    SCENE_X_QUAD_BRANCH,
    SCENE_DISPLAY_NAMES,
    load_mesh_assets,
    build_scene_xml,
    get_scene_assembly_spec,
    CarrierAssemblyController,
)

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QPushButton, QLabel, QLineEdit, QComboBox, QCheckBox,
        QGroupBox, QOpenGLWidget, QFileDialog, QMessageBox, QSizePolicy
    )
    from PyQt5.QtCore import QTimer, Qt, QPointF, QRectF
    from PyQt5.QtGui import QSurfaceFormat, QPainter, QColor, QPen, QBrush, QFont, QPainterPath
    QT_BINDING = "PyQt5"
except ImportError:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QPushButton, QLabel, QLineEdit, QComboBox, QCheckBox,
        QGroupBox, QFileDialog, QMessageBox, QSizePolicy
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
# 1. Binary Protocol Constants (Strictly Matching examples/topo_protocol.hpp)
# ============================================================================
MAGIC_SIM_TO_RDL = 0x52444C54  # "RDLT"
MAGIC_RDL_TO_SIM = 0x544C4452  # "TLDR"
MAX_JOINTS = 10

SIM_TO_RDL_FMT = "<IQdIIIdd3d10d10d10d10d10d"  # 472 bytes
RDL_TO_SIM_FMT = "<IQIIIIII10d10d100d6d"       # 1044 bytes
SIM_TO_RDL_SIZE = struct.calcsize(SIM_TO_RDL_FMT)
RDL_TO_SIM_SIZE = struct.calcsize(RDL_TO_SIM_FMT)

TOPO_FLAG_DOCKED_MODULE    = (1 << 0)
TOPO_FLAG_LOCK_FAULT_JOINT = (1 << 1)
TOPO_FLAG_PAYLOAD_ATTACHED = (1 << 2)
TOPO_FLAG_RECONFIG_ENABLED = (1 << 3)
TOPO_FLAG_SPACE_0G_MODE    = (1 << 4)
TOPO_FLAG_DOCKED_MODULE_2  = (1 << 5)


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


# ============================================================================
# 2. Dual-Mode Raw UDP (Local/LAN) & Raw TCP (Remote) Transport Client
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
                    s.settimeout(0.05)
                    self.sock = s
                    self.connected = True
                    self.last_error = ""
                    return True, f"TCP connected to {self.host}:{self.port}"
                else:
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    s.settimeout(0.02)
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
            if self.sock is not None:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None
            self.connected = False

    def exchange(self, tx_bytes: bytes) -> Optional[dict]:
        with self.lock:
            if not self.connected or self.sock is None:
                return None

            t0 = time.perf_counter()
            try:
                if self.transport == "tcp":
                    self.sock.sendall(tx_bytes)
                    chunks = []
                    rem = RDL_TO_SIM_SIZE
                    while rem > 0:
                        chunk = self.sock.recv(rem)
                        if not chunk:
                            raise ConnectionError("Remote TCP peer closed connection")
                        chunks.append(chunk)
                        rem -= len(chunk)
                    raw = b"".join(chunks)
                else:
                    self.sock.sendto(tx_bytes, (self.host, self.port))
                    raw, _ = self.sock.recvfrom(4096)
                    if len(raw) != RDL_TO_SIM_SIZE:
                        return None

                self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
                vals = struct.unpack(RDL_TO_SIM_FMT, raw)
                if vals[0] != MAGIC_RDL_TO_SIM:
                    return None

                return {
                    "ack_seq": vals[1],
                    "applied_scene_id": vals[2],
                    "active_dof": vals[3],
                    "applied_epoch": vals[4],
                    "applied_flags": vals[5],
                    "rt_drop_count": vals[6],
                    "rt_heap_allocs": vals[7],
                    "tau_cmd": np.array(vals[8:18], dtype=np.float64),
                    "tau_grav": np.array(vals[18:28], dtype=np.float64),
                    "M": np.array(vals[28:128], dtype=np.float64).reshape(10, 10),
                    "t_dyn_us": vals[128],
                    "t_dyn_avg_us": vals[129],
                    "t_dyn_wcet_us": vals[130],
                    "t_rebuild_us": vals[131],
                    "t_rt_jitter_us": vals[132],
                    "t_rt_jitter_max_us": vals[133],
                }
            except socket.timeout:
                return None
            except Exception as exc:
                self.last_error = str(exc)
                if self.transport == "tcp":
                    try:
                        self.sock.close()
                    except Exception:
                        pass
                    self.sock = None
                    self.connected = False
                return None


# ============================================================================
# 3. Multi-Scene Topology Tree + Adaptive M(q) Heatmap & Waveform Widgets
# ============================================================================
class TopologyAndMatrixWidget(QWidget):
    """Draws the live Kinematic Tree (UR / Dual-Branch Y / X-Shape Quad) & Mass Matrix M(q) Heatmap."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(200)
        self.scene_id = SCENE_UR_SERIAL
        self.active_dof = 3
        self.docked_mods = [False]
        self.lock_fault = False
        self.payload_on = False
        self.reconfig_on = True
        self.M = np.eye(10, dtype=np.float64)

    def update_state(self, scene_id: int, active_dof: int, docked_mods: List[bool],
                     lock_fault: bool, payload_on: bool, reconfig_on: bool, M: np.ndarray):
        self.scene_id = scene_id
        self.active_dof = max(1, min(10, int(active_dof)))
        self.docked_mods = list(docked_mods)
        self.lock_fault = lock_fault
        self.payload_on = payload_on
        self.reconfig_on = reconfig_on
        self.M = M
        self.update()

    def _mod_color(self, is_docked: bool) -> QColor:
        if is_docked and self.reconfig_on:
            return QColor(16, 185, 129)
        if is_docked and not self.reconfig_on:
            return QColor(239, 68, 68)
        return QColor(245, 158, 11, 130)

    def _draw_node_graph(self, p: QPainter, split_x: int, h: int):
        col_base = QColor(71, 85, 105)
        col_blue = QColor(14, 165, 233)
        col_lock = QColor(148, 163, 184)
        dock0 = bool(self.docked_mods[0]) if len(self.docked_mods) >= 1 else False
        dock1 = bool(self.docked_mods[1]) if len(self.docked_mods) >= 2 else False
        col_mod0 = self._mod_color(dock0)
        col_mod1 = self._mod_color(dock1)

        if self.scene_id == SCENE_UR_SERIAL:
            title = f"UR-Style Tree ({self.active_dof}-DOF)"
            nodes = [
                ("Base", 0.08, 0.56, col_base, False),
                ("J1",   0.20, 0.56, col_blue, False),
                ("J2",   0.33, 0.56, col_blue, False),
                ("J3",   0.46, 0.56, col_lock if (self.lock_fault and self.reconfig_on) else col_blue,
                 self.lock_fault and self.reconfig_on),
                ("J4",   0.62, 0.38 if dock0 else 0.72, col_mod0, False),
                ("J5",   0.76, 0.38 if dock0 else 0.72, col_mod0, False),
                ("J6",   0.90, 0.38 if dock0 else 0.72, col_mod0, False),
            ]
            edges = [
                (0, 1, True, col_base), (1, 2, True, col_base), (2, 3, True, col_base),
                (3, 4, dock0, col_mod0), (4, 5, True, col_mod0), (5, 6, True, col_mod0),
            ]
            pay_anchor = 6 if dock0 else 3

        elif self.scene_id == SCENE_DUAL_BRANCH:
            title = f"Dual-Branch Y-Tree ({self.active_dof}-DOF)"
            nodes = [
                ("B",  0.07, 0.54, col_base, False),
                ("T1", 0.19, 0.54, col_blue, False),
                ("T2", 0.32, 0.54, col_blue, False),
                ("L1", 0.50, 0.28, col_blue, False),
                ("L2", 0.69, 0.28, col_blue, False),
                ("L3", 0.88, 0.28, col_lock if (self.lock_fault and self.reconfig_on) else col_blue,
                 self.lock_fault and self.reconfig_on),
                ("R1", 0.50, 0.80, col_mod0, False),
                ("R2", 0.69, 0.80, col_mod0, False),
                ("R3", 0.88, 0.80, col_mod0, False),
            ]
            edges = [
                (0, 1, True, col_base), (1, 2, True, col_base),
                (2, 3, True, col_blue), (3, 4, True, col_blue), (4, 5, True, col_blue),
                (2, 6, dock0, col_mod0), (6, 7, True, col_mod0), (7, 8, True, col_mod0),
            ]
            pay_anchor = 8 if dock0 else 5

        else:
            title = f"X-Shape 4-Branch ({self.active_dof}-DOF)"
            nodes = [
                ("Hub", 0.50, 0.54, col_base, False),
                ("A1",  0.34, 0.36, col_blue, False),
                ("A2",  0.18, 0.20, col_lock if (self.lock_fault and self.reconfig_on) else col_blue,
                 self.lock_fault and self.reconfig_on),
                ("B1",  0.66, 0.72, col_blue, False),
                ("B2",  0.82, 0.86, col_blue, False),
                ("C1",  0.66, 0.36, col_mod0, False),
                ("C2",  0.82, 0.20, col_mod0, False),
                ("D1",  0.34, 0.72, col_mod1, False),
                ("D2",  0.18, 0.86, col_mod1, False),
            ]
            edges = [
                (0, 1, True, col_blue), (1, 2, True, col_blue),
                (0, 3, True, col_blue), (3, 4, True, col_blue),
                (0, 5, dock0, col_mod0), (5, 6, True, col_mod0),
                (0, 7, dock1, col_mod1), (7, 8, True, col_mod1),
            ]
            pay_anchor = 6 if dock0 else 2

        p.setPen(QColor(30, 41, 59))
        p.setFont(QFont("Sans", 9, QFont.Bold))
        p.drawText(8, 16, title)

        pts = [QPointF(nx * (split_x - 16) + 8, ny * (h - 32) + 22) for _, nx, ny, _, _ in nodes]

        for u, v, is_solid, col in edges:
            if not is_solid:
                p.setPen(QPen(QColor(203, 213, 225), 1.5, Qt.DotLine))
            else:
                p.setPen(QPen(col, 2.6))
            p.drawLine(pts[u], pts[v])

        if self.payload_on:
            anc = pts[pay_anchor]
            dy = 22 if anc.y() < h * 0.65 else -22
            pay_pt = QPointF(anc.x(), anc.y() + dy)
            pay_col = QColor(220, 38, 38) if self.reconfig_on else QColor(239, 68, 68, 130)
            p.setPen(QPen(pay_col, 2.0))
            p.drawLine(anc, pay_pt)
            p.setBrush(QBrush(pay_col))
            p.drawEllipse(pay_pt, 9, 9)
            p.setPen(QColor(255, 255, 255))
            p.setFont(QFont("Sans", 6, QFont.Bold))
            p.drawText(QRectF(pay_pt.x() - 12, pay_pt.y() - 7, 24, 14), Qt.AlignCenter, "5kg")

        for (lbl, _, _, col, is_locked), pt in zip(nodes, pts):
            p.setPen(QPen(QColor(30, 41, 59), 1.3))
            p.setBrush(QBrush(col))
            r = 12 if len(lbl) > 2 else 11
            p.drawEllipse(pt, r, r)
            p.setPen(QColor(255, 255, 255))
            p.setFont(QFont("Sans", 7, QFont.Bold))
            p.drawText(QRectF(pt.x() - 14, pt.y() - 8, 28, 16), Qt.AlignCenter, lbl)
            if is_locked:
                p.setPen(QColor(180, 83, 9))
                p.setFont(QFont("Sans", 6, QFont.Bold))
                p.drawText(int(pt.x() - 14), int(pt.y() - 14), "LOCK")

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(248, 250, 252))

        split_x = int(w * 0.50)
        self._draw_node_graph(p, split_x, h)

        p.setPen(QPen(QColor(203, 213, 225), 1))
        p.drawLine(split_x, 8, split_x, h - 8)

        n = self.active_dof
        p.setPen(QColor(30, 41, 59))
        p.setFont(QFont("Sans", 9, QFont.Bold))
        stale_tag = "" if self.reconfig_on else " [STALE]"
        p.drawText(split_x + 10, 16, f"Mass Matrix M(q): {n}x{n}{stale_tag}")

        grid_size = min(w - split_x - 20, h - 28)
        gx0 = split_x + 10 + max(0, (w - split_x - 20 - grid_size) // 2)
        gy0 = 22
        cell = grid_size / float(n)

        sub_M = self.M[:n, :n]
        vmax = max(0.25, float(np.max(np.abs(sub_M))))

        font_pt = 7 if n <= 6 else (6 if n <= 8 else 5)
        p.setFont(QFont("Monospace", font_pt))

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
                if cell >= 16:
                    p.setPen(QColor(15, 23, 42) if ratio < 0.62 else QColor(255, 255, 255))
                    txt = "0" if abs(val) < 1e-5 else (f"{val:.2f}" if n <= 6 else f"{val:.1f}")
                    p.drawText(rect, Qt.AlignCenter, txt)


class VerificationWaveformWidget(QWidget):
    """Dual real-time oscilloscope: Online Dynamics Consistency Residual + Hard-RT Timing."""

    def __init__(self, max_pts: int = 240, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.max_pts = max_pts
        self.bias_err_hist = deque([0.0] * max_pts, maxlen=max_pts)
        self.track_err_hist = deque([0.0] * max_pts, maxlen=max_pts)
        self.tdyn_hist = deque([0.0] * max_pts, maxlen=max_pts)
        self.event_markers = deque([0] * max_pts, maxlen=max_pts)

    def push_sample(self, bias_err_nm: float, track_err_rad: float, t_dyn_us: float, is_topo_event: bool):
        self.bias_err_hist.append(float(bias_err_nm))
        self.track_err_hist.append(float(track_err_rad))
        self.tdyn_hist.append(float(t_dyn_us))
        self.event_markers.append(1 if is_topo_event else 0)
        self.update()

    def clear(self):
        for dq in (self.bias_err_hist, self.track_err_hist, self.tdyn_hist, self.event_markers):
            dq.clear()
            dq.extend([0] * self.max_pts)
        self.update()

    def _draw_panel(self, p: QPainter, rect: QRectF, title: str,
                    series_a, col_a: QColor, lbl_a: str,
                    series_b=None, col_b: QColor = None, lbl_b: str = "",
                    y_max: float = 10.0, redline_y: Optional[float] = None):
        p.fillRect(rect, QColor(255, 255, 255))
        p.setPen(QPen(QColor(203, 213, 225), 1))
        p.drawRect(rect)

        p.setFont(QFont("Sans", 8, QFont.Bold))
        p.setPen(QColor(30, 41, 59))
        p.drawText(int(rect.left() + 6), int(rect.top() + 13), title)
        p.setPen(col_a)
        p.drawText(int(rect.right() - 188), int(rect.top() + 13), lbl_a)
        if series_b is not None and col_b is not None:
            p.setPen(col_b)
            p.drawText(int(rect.right() - 90), int(rect.top() + 13), lbl_b)

        plot = QRectF(rect.left() + 6, rect.top() + 18, rect.width() - 12, rect.height() - 22)
        n = len(series_a)
        if n < 2:
            return

        p.setPen(QPen(QColor(245, 158, 11, 150), 1.2, Qt.DashLine))
        for idx, mk in enumerate(self.event_markers):
            if mk:
                x = plot.left() + (idx / float(n - 1)) * plot.width()
                p.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        if redline_y is not None and redline_y <= y_max:
            ry = plot.bottom() - (redline_y / y_max) * plot.height()
            p.setPen(QPen(QColor(220, 38, 38, 170), 1.2, Qt.DashLine))
            p.drawLine(QPointF(plot.left(), ry), QPointF(plot.right(), ry))

        def stroke(data, color, scale_max):
            path = QPainterPath()
            for i, val in enumerate(data):
                x = plot.left() + (i / float(n - 1)) * plot.width()
                clamped = max(0.0, min(scale_max, float(val)))
                y = plot.bottom() - (clamped / scale_max) * plot.height()
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setPen(QPen(color, 1.8))
            p.drawPath(path)

        stroke(series_a, col_a, y_max)
        if series_b is not None and col_b is not None:
            stroke(series_b, col_b, max(0.25, float(max(series_b)) * 1.2))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor(248, 250, 252))

        half_h = (h - 6) / 2.0
        cur_bias = self.bias_err_hist[-1]
        cur_trk = self.track_err_hist[-1]
        cur_tdyn = self.tdyn_hist[-1]

        top_ymax = max(2.0, min(120.0, max(self.bias_err_hist) * 1.2 + 0.5))
        self._draw_panel(
            p, QRectF(2, 2, w - 4, half_h - 2),
            "Online Dynamics Check",
            self.bias_err_hist, QColor(220, 38, 38), f"Bias:{cur_bias:.3f}Nm",
            self.track_err_hist, QColor(37, 99, 235), f"Err:{cur_trk:.3f}rad",
            y_max=top_ymax
        )

        bot_ymax = max(120.0, max(self.tdyn_hist) * 1.35 + 10.0)
        redline = 1000.0 if bot_ymax >= 1000.0 else None
        self._draw_panel(
            p, QRectF(2, half_h + 4, w - 4, half_h - 2),
            "C++ / RPi T_dyn (us) [Budget: 1000us]",
            self.tdyn_hist, QColor(16, 185, 129), f"T_dyn:{cur_tdyn:.1f}us",
            y_max=bot_ymax, redline_y=redline
        )


# ============================================================================
# 4. MuJoCo 3D OpenGL Viewport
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

        mujoco.mjv_defaultCamera(self.cam)
        mujoco.mjv_defaultOption(self.opt)
        mujoco.mjv_defaultPerturb(self.pert)
        self.set_preset_camera(SCENE_UR_SERIAL)

    def set_preset_camera(self, scene_id: int):
        """Frames the entire assembly workcell: Large Carrier Arm + Staging Table + Target Robot."""
        self.cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        if scene_id == SCENE_DUAL_BRANCH:
            self.cam.distance = 3.25
            self.cam.azimuth = 128.0
            self.cam.elevation = -21.0
            self.cam.lookat[:] = [-0.30, -0.14, 0.64]
        elif scene_id == SCENE_X_QUAD_BRANCH:
            self.cam.distance = 3.35
            self.cam.azimuth = 126.0
            self.cam.elevation = -25.0
            self.cam.lookat[:] = [-0.32, -0.16, 0.58]
        else:
            self.cam.distance = 3.20
            self.cam.azimuth = 124.0
            self.cam.elevation = -20.0
            self.cam.lookat[:] = [-0.26, -0.12, 0.62]

    def bind_model(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self._need_reinit = True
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
        self.last_x = float(event.pos().x())
        self.last_y = float(event.pos().y())

    def mouseMoveEvent(self, event):
        dx = float(event.pos().x()) - self.last_x
        dy = float(event.pos().y()) - self.last_y
        self.last_x = float(event.pos().x())
        self.last_y = float(event.pos().y())
        btns = event.buttons()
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

    def wheelEvent(self, event):
        steps = event.angleDelta().y() / 120.0
        self.cam.distance = float(max(0.35, self.cam.distance * (0.9 ** steps)))
        self.update()


# ============================================================================
# 5. Main Showcase Application (Carrier-Assembled 3-Config PIL Verification)
# ============================================================================
class TopologyShowcaseWindow(QMainWindow):
    POSE_MOVE_DUR = 1.8
    POSE_HOLD_DUR = 0.7
    SETTLE_DUR = 0.85

    def __init__(self, init_transport="udp", init_host="127.0.0.1", init_port=5600, init_scene=0):
        super().__init__()
        self.setWindowTitle(
            f"RDL Dynamic Topology Reconstruction - Industrial Carrier-Assembled PIL Showcase ({QT_BINDING})"
        )
        self.resize(1500, 920)

        self.sim_lock = threading.Lock()
        self.transport_client = RdlTransportClient()
        self.mesh_assets = load_mesh_assets()

        # Scene & interactive topology state
        self.scene_id = int(init_scene) if init_scene in (0, 1, 2) else SCENE_UR_SERIAL
        self.docked_mods: List[bool] = [False]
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

        # Auto-cycle & manual carrier assembly coordination state
        self.auto_phase = "CARRIER_ASSEMBLE"
        self.phase_timer = 0.0
        self.pose_idx = 0
        self.pose_timer = 0.0
        self.manual_action: Optional[str] = None  # None | "SETTLE_THEN_ASSEMBLE" | "SETTLE_THEN_DISASSEMBLE" | "CARRIER_BUSY"
        self.manual_settle_t = 0.0
        self.manual_q_start = np.zeros(MAX_JOINTS, dtype=np.float64)
        self._last_btn_state = None

        self.model = None
        self.data = None
        self._const_data = None
        self.meta: Dict = {}
        self.carrier: Optional[CarrierAssemblyController] = None

        self.latest_rdl = {
            "applied_scene_id": self.scene_id,
            "active_dof": 3, "applied_epoch": 0, "applied_flags": TOPO_FLAG_RECONFIG_ENABLED,
            "rt_drop_count": 0, "rt_heap_allocs": 0,
            "tau_cmd": np.zeros(MAX_JOINTS), "tau_grav": np.zeros(MAX_JOINTS), "M": np.eye(MAX_JOINTS),
            "t_dyn_us": 0.0, "t_dyn_avg_us": 0.0, "t_dyn_wcet_us": 0.0,
            "t_rebuild_us": 0.0, "t_rt_jitter_us": 0.0, "t_rt_jitter_max_us": 0.0,
        }
        self.link_alive = False
        self.phase_text = "Initializing Workcell..."
        self.cur_bias_err_nm = 0.0
        self.cur_track_err_rad = 0.0
        self.max_bias_err_on = 0.0
        self.max_track_err_on = 0.0
        self.max_track_err_off = 0.0
        self._running = True

        self._init_ui(init_transport, init_host, init_port)
        self.load_scene(self.scene_id)
        self.on_connect_clicked()

        self.sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
        self.sim_thread.start()

        self.gui_timer = QTimer(self)
        self.gui_timer.timeout.connect(self._refresh_gui)
        self.gui_timer.start(33)

    # ------------------------------------------------------------------
    # Scene Loader & Metadata Resolver
    # ------------------------------------------------------------------
    def _build_scene_metadata_unlocked(self, scene_id: int) -> Dict:
        m = self.model
        specs = get_scene_assembly_spec(scene_id)

        if scene_id == SCENE_UR_SERIAL:
            n_jnt = 6
            fault_j = 2
            base_jnts = [0, 1, 2]
            mod_jnts = [3, 4, 5]
            q_dock = np.array([0.00, -math.pi / 3.0, math.pi / 3.0, 0.0, 0.0, 0.0, 0, 0, 0, 0], dtype=np.float64)
            test_poses = [
                ("Pose 1: Ready",          q_dock.copy()),
                ("Pose 2: High Reach",     np.array([ 0.35, -1.30,  0.75,  0.55,  0.40,  0.00, 0, 0, 0, 0], dtype=np.float64)),
                ("Pose 3: Front Work",     np.array([-0.35, -0.78,  1.28, -0.50, -0.45,  0.65, 0, 0, 0, 0], dtype=np.float64)),
                ("Pose 4: Folded Inspect", np.array([ 0.15, -1.15,  1.55,  0.40,  0.35, -0.65, 0, 0, 0, 0], dtype=np.float64)),
            ]
            base_bodies = ["link1", "link2", "link3", "payload_base"]
            # (body_name, arm_jac_body, mod_idx, mod_branch_jnts_or_None)
            docked_bodies = [
                ("mod_0_base", "link3", 0, None),
                ("link4", "link3", 0, [3, 4, 5]),
                ("link5", "link3", 0, [3, 4, 5]),
                ("link6", "link3", 0, [3, 4, 5]),
                ("payload_docked", "link3", 0, [3, 4, 5]),
            ]
            overlay_edges = [
                (0, 1, -1), (1, 2, -1), (2, 3, 0), (3, 4, 0), (4, 5, 0)
            ]
            ee_geoms = [("ee_tip_0", 5, 0)]

        elif scene_id == SCENE_DUAL_BRANCH:
            n_jnt = 8
            fault_j = 4
            base_jnts = [0, 1, 2, 3, 4]
            mod_jnts = [5, 6, 7]
            q_dock = np.array([0.00, 0.00, -0.35, 0.20, 0.55, 0.0, 0.0, 0.0, 0, 0], dtype=np.float64)
            test_poses = [
                ("Pose 1: Ready",            q_dock.copy()),
                ("Pose 2: Dual Reach",       np.array([ 0.00,  0.12, -0.55,  0.08, 0.35, -0.55, -0.08, 0.35, 0, 0], dtype=np.float64)),
                ("Pose 3: Torso Turn Lift",  np.array([ 0.35, -0.10, -0.75,  0.35, 0.85, -0.45, -0.25, 0.65, 0, 0], dtype=np.float64)),
                ("Pose 4: Balanced Spread",  np.array([-0.30,  0.05, -0.45,  0.45, 0.75, -0.45, -0.45, 0.75, 0, 0], dtype=np.float64)),
            ]
            base_bodies = ["torso_yaw_body", "torso_pitch_body", "l_shoulder", "l_upper", "l_forearm", "payload_base"]
            docked_bodies = [
                ("mod_0_base", "torso_pitch_body", 0, None),
                ("r_shoulder", "torso_pitch_body", 0, [5, 6, 7]),
                ("r_upper", "torso_pitch_body", 0, [5, 6, 7]),
                ("r_forearm", "torso_pitch_body", 0, [5, 6, 7]),
                ("payload_docked", "torso_pitch_body", 0, [5, 6, 7]),
            ]
            overlay_edges = [
                (0, 1, -1), (1, 2, -1), (2, 3, -1), (3, 4, -1),
                (1, 5, 0), (5, 6, 0), (6, 7, 0),
            ]
            ee_geoms = [("ee_tip_0", 4, -1), ("ee_tip_1", 7, 0)]

        else:  # SCENE_X_QUAD_BRANCH
            n_jnt = 10
            fault_j = 3
            base_jnts = [0, 1, 2, 3, 4, 5]
            mod_jnts = [6, 7, 8, 9]
            q_dock = np.array([0.00, 0.00, -0.35, 0.55, -0.35, 0.55, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            test_poses = [
                ("Pose 1: Ready",             q_dock.copy()),
                ("Pose 2: 4-Limb Elevated",   np.array([ 0.25,  0.00, -0.65, 0.45, -0.65, 0.45, -0.65, 0.45, -0.65, 0.45], dtype=np.float64)),
                ("Pose 3: Hub Pitch Balance", np.array([-0.25,  0.14, -0.25, 0.75, -0.55, 0.40, -0.25, 0.75, -0.55, 0.40], dtype=np.float64)),
                ("Pose 4: Compact Fold",      np.array([ 0.00, -0.10, -0.50, 0.95, -0.50, 0.95, -0.50, 0.95, -0.50, 0.95], dtype=np.float64)),
            ]
            base_bodies = ["hub_yaw_body", "hub_pitch_body", "armA_l1", "armA_l2", "armB_l1", "armB_l2", "payload_base"]
            docked_bodies = [
                ("mod_0_base", "hub_pitch_body", 0, None),
                ("armC_l1", "hub_pitch_body", 0, [6, 7]),
                ("armC_l2", "hub_pitch_body", 0, [6, 7]),
                ("payload_docked", "hub_pitch_body", 0, [6, 7]),
                ("mod_1_base", "hub_pitch_body", 1, None),
                ("armD_l1", "hub_pitch_body", 1, [8, 9]),
                ("armD_l2", "hub_pitch_body", 1, [8, 9]),
            ]
            overlay_edges = [
                (0, 1, -1),
                (1, 2, -1), (2, 3, -1),
                (1, 4, -1), (4, 5, -1),
                (1, 6, 0),  (6, 7, 0),
                (1, 8, 1),  (8, 9, 1),
            ]
            ee_geoms = [("ee_tip_0", 3, -1), ("ee_tip_1", 5, -1), ("ee_tip_2", 7, 0), ("ee_tip_3", 9, 1)]

        return {
            "specs": specs,
            "n_mods": len(specs),
            "n_jnt": n_jnt,
            "fault_j": fault_j,
            "base_jnts": base_jnts,
            "mod_jnts": mod_jnts,
            "mod_jnt_groups": [list(sp["mod_jnts"]) for sp in specs],
            "qpos_ids": [int(m.joint(f"j{i}").qposadr[0]) for i in range(n_jnt)],
            "dof_ids":  [int(m.joint(f"j{i}").dofadr[0]) for i in range(n_jnt)],
            "jnt_ids":  [int(m.joint(f"j{i}").id) for i in range(n_jnt)],
            "q_dock": q_dock,
            "test_poses": test_poses,
            "lock_eq_id": int(mujoco.mj_name2id(m, int(mujoco.mjtObj.mjOBJ_EQUALITY), "lock_fault")),
            "body_pay_base":     int(m.body("payload_base").id),
            "body_pay_docked":   int(m.body("payload_docked").id),
            "geom_pay_base":     int(m.geom("payload_base_geom").id),
            "geom_pay_base_b":   int(m.geom("payload_base_band").id),
            "geom_pay_docked":   int(m.geom("payload_docked_geom").id),
            "geom_pay_docked_b": int(m.geom("payload_docked_band").id),
            "geom_fault":        int(m.geom("fault_joint_geom").id),
            "base_body_ids":     [int(m.body(b).id) for b in base_bodies],
            "docked_bodies":     [(int(m.body(b).id), int(m.body(jb).id), midx, md) for b, jb, midx, md in docked_bodies],
            "overlay_edges":     overlay_edges,
            "ee_geoms":          [(int(m.geom(g).id), j_idx, midx) for g, j_idx, midx in ee_geoms],
        }

    def load_scene(self, scene_id: int):
        with self.sim_lock:
            self.scene_id = int(scene_id)
            grav_z = 0.0 if self.space_mode else -9.81
            xml_str = build_scene_xml(self.scene_id, grav_z)
            self.model = mujoco.MjModel.from_xml_string(xml_str, assets=self.mesh_assets)
            self.data = mujoco.MjData(self.model)
            self._const_data = mujoco.MjData(self.model)
            self.meta = self._build_scene_metadata_unlocked(self.scene_id)
            self.carrier = CarrierAssemblyController(self.model, self.meta["specs"])
            self._reset_simulation_unlocked()
            self.viewport.set_preset_camera(self.scene_id)
            self.viewport.bind_model(self.model, self.data)
        self.wave_widget.clear()
        self._refresh_button_styles()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _init_ui(self, init_transport: str, init_host: str, init_port: int):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        self.viewport = MuJoCoViewport(self.sim_lock, self._render_3d_overlay, self)
        root.addWidget(self.viewport, stretch=1)

        panel_container = QWidget()
        panel_container.setFixedWidth(560)
        panel = QVBoxLayout(panel_container)
        panel.setContentsMargins(0, 0, 0, 0)
        root.addWidget(panel_container, stretch=0)

        # Area 1: Transport Bar
        net_grp = QGroupBox("1. Cross-Platform C++ / RPi PIL Transport (Local UDP / Remote TCP)")
        net_lay = QGridLayout(net_grp)
        self.cmb_transport = QComboBox()
        self.cmb_transport.addItems(["UDP (Local / LAN)", "TCP (Remote)"])
        self.cmb_transport.setCurrentIndex(1 if init_transport.lower() == "tcp" else 0)
        self.edt_host = QLineEdit(init_host)
        self.edt_port = QLineEdit(str(init_port))
        self.edt_port.setFixedWidth(64)
        self.btn_connect = QPushButton("Connect")
        self.btn_connect.setFixedWidth(74)
        self.btn_connect.clicked.connect(self.on_connect_clicked)
        self.lbl_link = QLabel("LINK: WAITING...")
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

        # Area 2: Robot Configuration Dropdown + Interactive Topology Console
        topo_grp = QGroupBox("2. Robot Configuration & Carrier-Robot Assembly Console")
        topo_lay = QGridLayout(topo_grp)
        for col in range(3):
            topo_lay.setColumnStretch(col, 1)

        self.cmb_scene = QComboBox()
        self.cmb_scene.addItems(SCENE_DISPLAY_NAMES)
        self.cmb_scene.setCurrentIndex(self.scene_id)
        self.cmb_scene.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.cmb_scene.currentIndexChanged.connect(self.on_scene_changed)

        self.chk_auto = QCheckBox("Auto Assemble & Test")
        self.chk_auto.setChecked(True)
        self.chk_auto.toggled.connect(self._on_auto_toggled)

        self.chk_skeleton = QCheckBox("3D Skeleton Overlay")
        self.chk_skeleton.setChecked(False)
        self.chk_skeleton.toggled.connect(self._on_skeleton_toggled)

        btn_reset = QPushButton("Reset Cell")
        btn_reset.clicked.connect(self.reset_simulation)

        self.btn_dock = QPushButton("Carrier Assemble")
        self.btn_lock_fault = QPushButton("Lock Fault Joint")
        self.btn_payload = QPushButton("Attach 5kg Payload")
        self.btn_reconfig = QPushButton("RDL Dynamic Reconfig: ON")
        self.btn_gravity = QPushButton("Gravity: Ground (-9.81)")

        for b in (btn_reset, self.btn_dock, self.btn_lock_fault,
                  self.btn_payload, self.btn_reconfig, self.btn_gravity):
            b.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            b.setFixedHeight(28)

        self.btn_dock.clicked.connect(self.toggle_dock_manual)
        self.btn_lock_fault.clicked.connect(self.toggle_lock_fault)
        self.btn_payload.clicked.connect(self.toggle_payload)
        self.btn_reconfig.clicked.connect(self.toggle_reconfig)
        self.btn_gravity.clicked.connect(self.toggle_gravity)

        topo_lay.addWidget(QLabel("Config:"), 0, 0)
        topo_lay.addWidget(self.cmb_scene, 0, 1, 1, 2)
        topo_lay.addWidget(self.chk_auto, 1, 0)
        topo_lay.addWidget(self.chk_skeleton, 1, 1)
        topo_lay.addWidget(btn_reset, 1, 2)
        topo_lay.addWidget(self.btn_dock, 2, 0)
        topo_lay.addWidget(self.btn_lock_fault, 2, 1)
        topo_lay.addWidget(self.btn_payload, 2, 2)
        topo_lay.addWidget(self.btn_reconfig, 3, 0, 1, 2)
        topo_lay.addWidget(self.btn_gravity, 3, 2)
        panel.addWidget(topo_grp)

        # Area 3: Live Topology Tree & Mass Matrix Heatmap
        viz_grp = QGroupBox("3. Live Kinematic Graph & Mass Matrix M(q)")
        viz_lay = QVBoxLayout(viz_grp)
        viz_lay.setContentsMargins(4, 4, 4, 4)
        self.topo_matrix_widget = TopologyAndMatrixWidget()
        viz_lay.addWidget(self.topo_matrix_widget)
        panel.addWidget(viz_grp)

        # Area 4: Live Verification Waveforms
        wave_grp = QGroupBox("4. Online Dynamics Consistency & Hard-RT Timing")
        wave_lay = QVBoxLayout(wave_grp)
        wave_lay.setContentsMargins(4, 4, 4, 4)
        self.wave_widget = VerificationWaveformWidget()
        wave_lay.addWidget(self.wave_widget)
        panel.addWidget(wave_grp)

        # Area 5: Auto Verification Conclusion Card + Export
        conc_grp = QGroupBox("5. Online Verification Results & Conclusion")
        conc_lay = QVBoxLayout(conc_grp)
        self.lbl_conclusion = QLabel("Waiting for C++ RDL telemetry...")
        self.lbl_conclusion.setFont(QFont("Monospace", 8))
        self.lbl_conclusion.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_conclusion.setFixedHeight(68)
        self.lbl_conclusion.setWordWrap(True)
        btn_export = QPushButton("Export Verification Report (JSON + Markdown)")
        btn_export.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        btn_export.setFixedHeight(28)
        btn_export.clicked.connect(self.export_report)
        conc_lay.addWidget(self.lbl_conclusion)
        conc_lay.addWidget(btn_export)
        panel.addWidget(conc_grp)

    def _refresh_button_styles(self):
        any_docked = any(self.docked_mods)
        carrier_busy = self.carrier is not None and self.carrier.is_busy
        state_key = (self.scene_id, any_docked, carrier_busy, self.lock_fault,
                     self.payload_on, self.space_mode, self.reconfig_on)
        if state_key == self._last_btn_state:
            return
        self._last_btn_state = state_key

        if carrier_busy:
            self.btn_dock.setText("Carrier Working...")
        elif self.scene_id == SCENE_UR_SERIAL:
            self.btn_dock.setText("Carrier Undock Wrist" if any_docked else "Carrier Dock Wrist")
        elif self.scene_id == SCENE_DUAL_BRANCH:
            self.btn_dock.setText("Carrier Undock R-Arm" if any_docked else "Carrier Dock R-Arm")
        else:
            self.btn_dock.setText("Carrier Undock C&D" if any_docked else "Carrier Dock C&D")

        if self.scene_id == SCENE_UR_SERIAL:
            self.btn_lock_fault.setText("Unlock Elbow J3" if self.lock_fault else "Lock Elbow J3 (-1)")
        elif self.scene_id == SCENE_DUAL_BRANCH:
            self.btn_lock_fault.setText("Unlock Left Elbow" if self.lock_fault else "Lock Left Elbow (-1)")
        else:
            self.btn_lock_fault.setText("Unlock Arm-A Elbow" if self.lock_fault else "Lock Arm-A Elbow (-1)")

        self.btn_payload.setText("Detach 5kg Payload" if self.payload_on else "Attach 5kg Payload")
        self.btn_gravity.setText("Gravity: Space (0g)" if self.space_mode else "Gravity: Ground (-9.81)")

        if self.reconfig_on:
            self.btn_reconfig.setText("RDL Dynamic Reconfig: ON (Active)")
            self.btn_reconfig.setStyleSheet("background-color: #10b981; color: white; font-weight: bold;")
        else:
            self.btn_reconfig.setText("RDL Dynamic Reconfig: OFF (A/B Unmodeled!)")
            self.btn_reconfig.setStyleSheet("background-color: #ef4444; color: white; font-weight: bold;")

    def on_scene_changed(self, idx: int):
        self.load_scene(idx)

    def on_connect_clicked(self):
        transport = "tcp" if self.cmb_transport.currentIndex() == 1 else "udp"
        host = self.edt_host.text().strip() or "127.0.0.1"
        try:
            port = int(self.edt_port.text().strip())
        except ValueError:
            port = 5600
        ok, msg = self.transport_client.connect(transport, host, port)
        self.lbl_link.setText(f"LINK: {msg}")
        self.lbl_link.setStyleSheet(f"font-weight: bold; color: {'#059669' if ok else '#dc2626'};")

    def _on_auto_toggled(self, checked: bool):
        with self.sim_lock:
            self.auto_cycle = bool(checked)
            self.manual_action = None
            if self.auto_cycle:
                if all(self.docked_mods):
                    self.auto_phase = "POSTURE_TEST"
                    self.pose_idx = 0
                    self.pose_timer = 0.0
                else:
                    self.auto_phase = "CARRIER_ASSEMBLE"
                    if self.carrier is not None and not self.carrier.is_busy:
                        self.carrier.queue_assemble_all(self.docked_mods)
                self.phase_timer = 0.0
            else:
                self.pose_idx = 0
                self.pose_timer = 0.0

    def _on_skeleton_toggled(self, checked: bool):
        with self.sim_lock:
            self.show_skeleton_overlay = bool(checked)

    def _bump_topology_epoch_unlocked(self):
        self.topology_epoch += 1
        self.pending_event_marker = True

    def _apply_payload_mass_unlocked(self):
        mod0_docked = bool(self.docked_mods[0]) if self.docked_mods else False
        m_base = self.payload_mass if (self.payload_on and not mod0_docked) else 1e-6
        m_dock = self.payload_mass if (self.payload_on and mod0_docked) else 1e-6
        i_b = 0.4 * m_base * (0.055 ** 2)
        i_d = 0.4 * m_dock * (0.055 ** 2)

        self.model.body_mass[self.meta["body_pay_base"]] = m_base
        self.model.body_inertia[self.meta["body_pay_base"]] = [i_b, i_b, i_b]
        a_base = 1.0 if (self.payload_on and not mod0_docked) else 0.0
        self.model.geom_rgba[self.meta["geom_pay_base"], 3] = a_base
        self.model.geom_rgba[self.meta["geom_pay_base_b"], 3] = a_base

        self.model.body_mass[self.meta["body_pay_docked"]] = m_dock
        self.model.body_inertia[self.meta["body_pay_docked"]] = [i_d, i_d, i_d]
        a_dock = 1.0 if (self.payload_on and mod0_docked) else 0.0
        self.model.geom_rgba[self.meta["geom_pay_docked"], 3] = a_dock
        self.model.geom_rgba[self.meta["geom_pay_docked_b"], 3] = a_dock
        # IMPORTANT: mj_setConst overwrites the passed MjData.qpos with qpos0!
        # Always pass a dedicated scratch MjData so live simulation state is never reset.
        if self._const_data is not None:
            mujoco.mj_setConst(self.model, self._const_data)

    def _on_carrier_dock_change_unlocked(self, mod_idx: int, is_docked: bool):
        if mod_idx < len(self.docked_mods) and self.docked_mods[mod_idx] != is_docked:
            self.docked_mods[mod_idx] = is_docked
            self._apply_payload_mass_unlocked()
            self._bump_topology_epoch_unlocked()

    def _reset_simulation_unlocked(self):
        mujoco.mj_resetData(self.model, self.data)
        self.model.opt.gravity[:] = [0.0, 0.0, 0.0 if self.space_mode else -9.81]

        # Start target modular robot in its clean assembly-ready pose (NOT self-assembling!)
        for i in range(self.meta["n_jnt"]):
            self.data.qpos[self.meta["qpos_ids"][i]] = self.meta["q_dock"][i]

        self.docked_mods = [False] * self.meta["n_mods"]
        self.lock_fault = False
        self.payload_on = False
        self.data.eq_active[self.meta["lock_eq_id"]] = 0
        self.model.geom_rgba[self.meta["geom_fault"]] = [0.15, 0.52, 0.80, 1.0]

        if self.carrier is not None:
            self.carrier.reset(self.data)

        self._apply_payload_mass_unlocked()
        self._bump_topology_epoch_unlocked()
        self.max_bias_err_on = 0.0
        self.max_track_err_on = 0.0
        self.max_track_err_off = 0.0

        self.auto_phase = "CARRIER_ASSEMBLE"
        self.phase_timer = 0.0
        self.pose_idx = 0
        self.pose_timer = 0.0
        self.manual_action = None
        if self.auto_cycle and self.carrier is not None:
            self.carrier.queue_assemble_all(self.docked_mods)

        mujoco.mj_forward(self.model, self.data)

    def reset_simulation(self):
        with self.sim_lock:
            self._reset_simulation_unlocked()
        self.wave_widget.clear()
        self._refresh_button_styles()

    def toggle_dock_manual(self):
        with self.sim_lock:
            if self.carrier is None or self.carrier.is_busy:
                return
            self.auto_cycle = False
            self.chk_auto.blockSignals(True)
            self.chk_auto.setChecked(False)
            self.chk_auto.blockSignals(False)

            # Capture current target robot pose and settle smoothly to assembly-ready pose before carrier moves in
            for i in range(self.meta["n_jnt"]):
                self.manual_q_start[i] = float(self.data.qpos[self.meta["qpos_ids"][i]])
            self.manual_settle_t = 0.0
            if any(self.docked_mods):
                self.manual_action = "SETTLE_THEN_DISASSEMBLE"
            else:
                self.manual_action = "SETTLE_THEN_ASSEMBLE"
        self._refresh_button_styles()

    def toggle_lock_fault(self):
        with self.sim_lock:
            self.lock_fault = not self.lock_fault
            fj = self.meta["fault_j"]
            if self.lock_fault:
                self.locked_joint_angle = float(self.data.qpos[self.meta["qpos_ids"][fj]])
                self.model.eq_data[self.meta["lock_eq_id"], 0] = self.locked_joint_angle
                self.data.eq_active[self.meta["lock_eq_id"]] = 1
                self.model.geom_rgba[self.meta["geom_fault"]] = [0.92, 0.18, 0.18, 1.0]
            else:
                self.data.eq_active[self.meta["lock_eq_id"]] = 0
                self.model.geom_rgba[self.meta["geom_fault"]] = [0.15, 0.52, 0.80, 1.0]
            self._bump_topology_epoch_unlocked()
        self._refresh_button_styles()

    def toggle_payload(self):
        with self.sim_lock:
            self.payload_on = not self.payload_on
            self._apply_payload_mass_unlocked()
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
    # Exact MuJoCo Ground-Truth Gravity Torque via Geometric Jacobians
    # ------------------------------------------------------------------
    def _compute_mj_ground_truth_gravity_unlocked(self) -> np.ndarray:
        grav = np.array(self.model.opt.gravity, dtype=np.float64)
        tau_g = np.zeros(MAX_JOINTS, dtype=np.float64)
        if np.linalg.norm(grav) < 1e-9:
            return tau_g

        jacp = np.zeros((3, int(self.model.nv)), dtype=np.float64)
        base_jnts = self.meta["base_jnts"]
        dof_ids = self.meta["dof_ids"]

        for bid in self.meta["base_body_ids"]:
            m_b = float(self.model.body_mass[bid])
            if m_b <= 1e-5:
                continue
            pt = self.data.xipos[bid]
            fg = m_b * grav
            mujoco.mj_jac(self.model, self.data, jacp, None, pt, bid)
            for j in base_jnts:
                tau_g[j] -= float(jacp[:, dof_ids[j]] @ fg)

        for bid, parent_jac_bid, midx, branch_jnts in self.meta["docked_bodies"]:
            if not (midx < len(self.docked_mods) and self.docked_mods[midx]):
                continue
            m_b = float(self.model.body_mass[bid])
            if m_b <= 1e-5:
                continue
            pt = self.data.xipos[bid]
            fg = m_b * grav
            mujoco.mj_jac(self.model, self.data, jacp, None, pt, parent_jac_bid)
            for j in base_jnts:
                tau_g[j] -= float(jacp[:, dof_ids[j]] @ fg)
            if branch_jnts:
                mujoco.mj_jac(self.model, self.data, jacp, None, pt, bid)
                for j in branch_jnts:
                    tau_g[j] -= float(jacp[:, dof_ids[j]] @ fg)

        return tau_g

    # ------------------------------------------------------------------
    # Multi-Scene Standard Posture Dynamics Test & Carrier Coordination
    # ------------------------------------------------------------------
    def _eval_preset_posture_test_unlocked(self, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Smoothly transitions through standard preset robot postures with dwell holds."""
        poses = self.meta["test_poses"]
        n_poses = len(poses)
        n_jnt = self.meta["n_jnt"]
        q_des = self.meta["q_dock"].copy()
        qd_des = np.zeros(MAX_JOINTS, dtype=np.float64)
        qdd_des = np.zeros(MAX_JOINTS, dtype=np.float64)

        seg_total = self.POSE_MOVE_DUR + self.POSE_HOLD_DUR
        self.pose_timer += dt
        if self.pose_timer >= seg_total:
            self.pose_timer -= seg_total
            self.pose_idx = (self.pose_idx + 1) % n_poses

        src_q = poses[self.pose_idx][1]
        nxt_idx = (self.pose_idx + 1) % n_poses
        dst_name, dst_q = poses[nxt_idx]

        if self.pose_timer < self.POSE_MOVE_DUR:
            s, vs, acc_s = min_jerk(self.pose_timer / self.POSE_MOVE_DUR)
            for i in range(n_jnt):
                dq = dst_q[i] - src_q[i]
                q_des[i] = src_q[i] + s * dq
                qd_des[i] = (vs / self.POSE_MOVE_DUR) * dq
                qdd_des[i] = (acc_s / (self.POSE_MOVE_DUR ** 2)) * dq
            label = f"Dynamics Test -> {dst_name}"
        else:
            q_des[:n_jnt] = dst_q[:n_jnt]
            label = f"Dynamics Hold @ {dst_name}"

        # Keep undocked modular joints safely at 0.0
        for m_i, grp in enumerate(self.meta["mod_jnt_groups"]):
            if not self.docked_mods[m_i]:
                for j in grp:
                    q_des[j] = 0.0
                    qd_des[j] = 0.0
                    qdd_des[j] = 0.0

        return q_des, qd_des, qdd_des, label

    def _compute_reference_unlocked(self, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_jnt = self.meta["n_jnt"]
        q_dock = self.meta["q_dock"]
        q_des = q_dock.copy()
        qd_des = np.zeros(MAX_JOINTS, dtype=np.float64)
        qdd_des = np.zeros(MAX_JOINTS, dtype=np.float64)

        if not self.auto_cycle:
            if self.manual_action in ("SETTLE_THEN_ASSEMBLE", "SETTLE_THEN_DISASSEMBLE"):
                self.manual_settle_t += dt
                s, vs, acc_s = min_jerk(self.manual_settle_t / self.SETTLE_DUR)
                for i in range(n_jnt):
                    dq = q_dock[i] - self.manual_q_start[i]
                    q_des[i] = self.manual_q_start[i] + s * dq
                    qd_des[i] = (vs / self.SETTLE_DUR) * dq
                    qdd_des[i] = (acc_s / (self.SETTLE_DUR ** 2)) * dq
                self.phase_text = "Target Settling to Assembly-Ready Pose..."
                if self.manual_settle_t >= self.SETTLE_DUR:
                    if self.manual_action == "SETTLE_THEN_ASSEMBLE":
                        self.carrier.queue_assemble_all(self.docked_mods)
                    else:
                        self.carrier.queue_disassemble_all(self.docked_mods)
                    self.manual_action = "CARRIER_BUSY"
            elif self.manual_action == "CARRIER_BUSY":
                self.phase_text = self.carrier.status_text if self.carrier else "Carrier Working..."
                if self.carrier is None or not self.carrier.is_busy:
                    self.manual_action = None
                    self.pose_idx = 0
                    self.pose_timer = 0.0
            else:
                q_des, qd_des, qdd_des, lbl = self._eval_preset_posture_test_unlocked(dt)
                self.phase_text = f"Manual Mode | {lbl}"
        else:
            # Automated Assembly -> Continuous Standard Posture Dynamics Test (NO Disassembly)
            if self.auto_phase == "CARRIER_ASSEMBLE":
                self.phase_text = f"Assembling: {self.carrier.status_text}" if self.carrier else "Carrier Assembling"
                if self.carrier is not None and not self.carrier.is_busy:
                    self.auto_phase = "POSTURE_TEST"
                    self.pose_idx = 0
                    self.pose_timer = 0.0
            else:  # POSTURE_TEST (stays assembled permanently!)
                q_des, qd_des, qdd_des, lbl = self._eval_preset_posture_test_unlocked(dt)
                self.phase_text = f"Assembled | {lbl}"

        if self.lock_fault:
            fj = self.meta["fault_j"]
            q_des[fj] = self.locked_joint_angle
            qd_des[fj] = 0.0
            qdd_des[fj] = 0.0

        return q_des, qd_des, qdd_des

    def _current_flags_unlocked(self) -> int:
        f = 0
        if len(self.docked_mods) >= 1 and self.docked_mods[0]:
            f |= TOPO_FLAG_DOCKED_MODULE
        if len(self.docked_mods) >= 2 and self.docked_mods[1]:
            f |= TOPO_FLAG_DOCKED_MODULE_2
        if self.lock_fault:
            f |= TOPO_FLAG_LOCK_FAULT_JOINT
        if self.payload_on:
            f |= TOPO_FLAG_PAYLOAD_ATTACHED
        if self.reconfig_on:
            f |= TOPO_FLAG_RECONFIG_ENABLED
        if self.space_mode:
            f |= TOPO_FLAG_SPACE_0G_MODE
        return f

    # ------------------------------------------------------------------
    # Simulation & Network Exchange Thread
    # ------------------------------------------------------------------
    def _sim_loop(self):
        while self._running:
            t_wall0 = time.perf_counter()

            with self.sim_lock:
                if self.model is None or self.data is None:
                    time.sleep(0.01)
                    continue

                n_jnt = self.meta["n_jnt"]
                substeps = 1 if self.transport_client.last_rtt_ms < 2.5 else min(
                    8, max(1, int(round(self.transport_client.last_rtt_ms)))
                )
                step_dt = float(self.model.opt.timestep) * substeps

                q_des, qd_des, qdd_des = self._compute_reference_unlocked(step_dt if self.link_alive else 0.0)
                q_cur = np.zeros(MAX_JOINTS, dtype=np.float64)
                qd_cur = np.zeros(MAX_JOINTS, dtype=np.float64)
                for i in range(n_jnt):
                    q_cur[i] = float(self.data.qpos[self.meta["qpos_ids"][i]])
                    qd_cur[i] = float(self.data.qvel[self.meta["dof_ids"][i]])

                grav = np.array(self.model.opt.gravity, dtype=np.float64)
                flags = self._current_flags_unlocked()
                self.seq_counter += 1
                sent_scene_id = self.scene_id

                tx_bytes = struct.pack(
                    SIM_TO_RDL_FMT,
                    MAGIC_SIM_TO_RDL,
                    self.seq_counter,
                    float(self.data.time),
                    sent_scene_id,
                    flags,
                    self.topology_epoch,
                    float(self.locked_joint_angle),
                    float(self.payload_mass if self.payload_on else 0.0),
                    *grav.tolist(),
                    *q_cur.tolist(),
                    *qd_cur.tolist(),
                    *q_des.tolist(),
                    *qd_des.tolist(),
                    *qdd_des.tolist(),
                )

            resp = self.transport_client.exchange(tx_bytes)

            with self.sim_lock:
                if resp is not None and self.scene_id == sent_scene_id:
                    self.link_alive = True
                    self.latest_rdl = resp

                    self.data.qfrc_applied[:] = 0.0
                    tau_cmd = resp["tau_cmd"]
                    dof_ids = self.meta["dof_ids"]
                    for i in range(self.meta["n_jnt"]):
                        self.data.qfrc_applied[dof_ids[i]] = tau_cmd[i]

                    # Online exact MuJoCo gravity residual check on target modular robot
                    tau_g_mj = self._compute_mj_ground_truth_gravity_unlocked()
                    active_idx = [
                        j for j in self.meta["base_jnts"]
                        if not (self.lock_fault and j == self.meta["fault_j"])
                    ]
                    for m_i, grp in enumerate(self.meta["mod_jnt_groups"]):
                        if self.docked_mods[m_i]:
                            active_idx += grp

                    diff_g = resp["tau_grav"][active_idx] - tau_g_mj[active_idx]
                    self.cur_bias_err_nm = float(np.linalg.norm(diff_g))
                    self.cur_track_err_rad = float(np.max(np.abs(q_des[active_idx] - q_cur[active_idx])))

                    if (self.reconfig_on
                            and resp["applied_epoch"] == self.topology_epoch
                            and resp["applied_scene_id"] == self.scene_id):
                        self.max_bias_err_on = max(self.max_bias_err_on, self.cur_bias_err_nm)
                        self.max_track_err_on = max(self.max_track_err_on, self.cur_track_err_rad)
                    elif not self.reconfig_on:
                        self.max_track_err_off = max(self.max_track_err_off, self.cur_track_err_rad)

                    dt_sim = float(self.model.opt.timestep)
                    for _ in range(substeps):
                        # Refresh undocked modular joint local PD and carrier control at exact 1 kHz physics rate
                        for m_i, grp in enumerate(self.meta["mod_jnt_groups"]):
                            if not (self.docked_mods[m_i] and self.reconfig_on):
                                for j in grp:
                                    qj = float(self.data.qpos[self.meta["qpos_ids"][j]])
                                    qdj = float(self.data.qvel[dof_ids[j]])
                                    self.data.qfrc_applied[dof_ids[j]] = (
                                        55.0 * (q_des[j] - qj) + 5.5 * (qd_des[j] - qdj)
                                    )
                        if self.carrier is not None:
                            self.carrier.step_and_apply_control(
                                self.data, dt_sim, self._on_carrier_dock_change_unlocked
                            )
                        mujoco.mj_step(self.model, self.data)
                elif resp is None:
                    self.link_alive = False

            rem = 0.001 - (time.perf_counter() - t_wall0)
            if rem > 0.0002:
                time.sleep(rem)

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

        jpos = [self.data.xanchor[jid].copy() for jid in self.meta["jnt_ids"]]
        base_set = set(self.meta["base_jnts"])
        fj = self.meta["fault_j"]

        base_col = [0.0, 0.85, 0.98, 0.90]

        def mod_rgba(m_idx: int):
            is_d = (0 <= m_idx < len(self.docked_mods)) and self.docked_mods[m_idx]
            if is_d and self.reconfig_on:
                return [0.08, 0.90, 0.45, 0.95]
            if is_d and not self.reconfig_on:
                return [0.95, 0.20, 0.20, 0.95]
            return [0.96, 0.62, 0.12, 0.65]

        for idx, pos in enumerate(jpos):
            if idx == fj and self.lock_fault:
                c = [0.95, 0.22, 0.22, 0.95]
            elif idx in base_set:
                c = base_col
            else:
                m_idx = next((mi for mi, grp in enumerate(self.meta["mod_jnt_groups"]) if idx in grp), 0)
                c = mod_rgba(m_idx)
            add_sphere(pos, 0.018, c)

        for u, v, m_idx in self.meta["overlay_edges"]:
            if m_idx >= 0 and not self.docked_mods[m_idx]:
                continue
            col = base_col if m_idx < 0 else mod_rgba(m_idx)
            add_line(jpos[u], jpos[v], 0.006, col)

        for gid, j_idx, m_idx in self.meta["ee_geoms"]:
            ee_p = self.data.geom_xpos[gid]
            col = base_col if m_idx < 0 else mod_rgba(m_idx)
            add_line(jpos[j_idx], ee_p, 0.005, col)

    # ------------------------------------------------------------------
    # 30 Hz UI Refresh & Report Export
    # ------------------------------------------------------------------
    def _refresh_gui(self):
        self.viewport.update()
        with self.sim_lock:
            rdl = dict(self.latest_rdl)
            alive = self.link_alive
            bias_err = self.cur_bias_err_nm
            trk_err = self.cur_track_err_rad
            ev_mk = self.pending_event_marker
            self.pending_event_marker = False
            sid = self.scene_id
            docked_mods = list(self.docked_mods)
            lock_f = self.lock_fault
            pay_on = self.payload_on
            rec_on = self.reconfig_on
            phase = self.phase_text
            max_b_on = self.max_bias_err_on
            max_t_on = self.max_track_err_on
            max_t_off = self.max_track_err_off

        self._refresh_button_styles()

        proto = self.transport_client.transport.upper()
        rtt = self.transport_client.last_rtt_ms
        if alive:
            self.lbl_link.setText(
                f"LINK: {proto} ONLINE ({self.transport_client.host}:{self.transport_client.port}) | "
                f"RTT: {rtt:.2f} ms | {phase}"
            )
            self.lbl_link.setStyleSheet("font-weight: bold; color: #059669;")
        else:
            self.lbl_link.setText(
                f"LINK: WAITING FOR C++ RDL ({proto} {self.transport_client.host}:{self.transport_client.port})"
            )
            self.lbl_link.setStyleSheet("font-weight: bold; color: #b45309;")

        self.topo_matrix_widget.update_state(sid, rdl["active_dof"], docked_mods, lock_f, pay_on, rec_on, rdl["M"])
        self.wave_widget.push_sample(bias_err, trk_err, rdl["t_dyn_us"], ev_mk)

        dyn_ok = "PASS" if (rec_on and bias_err < 0.45) else ("A/B OFF" if not rec_on else "CHECK")
        rt_ok = "PASS" if rdl["t_dyn_wcet_us"] < 500.0 else "WARN"
        swap_ok = "PASS" if (rdl["rt_drop_count"] == 0 and rdl["rt_heap_allocs"] == 0) else "FAIL"
        margin_pct = max(0.0, 100.0 * (1.0 - rdl["t_dyn_wcet_us"] / 1000.0))

        summary = (
            f"[1] Dynamics Consistency  : {dyn_ok:<7} | Live Residual: {bias_err:6.4f} Nm (Peak ON: {max_b_on:.4f} Nm)\n"
            f"[2] Tracking Control      : Live |e_q|: {trk_err:6.4f} rad | Peak ON: {max_t_on:.4f} vs OFF: {max_t_off:.4f} rad\n"
            f"[3] Hard-RT Compute (C++) : {rt_ok:<7} | Avg: {rdl['t_dyn_avg_us']:5.1f} us | WCET: {rdl['t_dyn_wcet_us']:5.1f} us "
            f"| Margin: {margin_pct:5.1f}%\n"
            f"[4] Seamless Topology Swap: {swap_ok:<7} | Rebuild: {rdl['t_rebuild_us']:5.1f} us | Drops: {rdl['rt_drop_count']} "
            f"| RT Mallocs: {rdl['rt_heap_allocs']} | Jitter Max: {rdl['t_rt_jitter_max_us']:5.1f} us"
        )
        self.lbl_conclusion.setText(summary)

    def export_report(self):
        out_dir = QFileDialog.getExistingDirectory(self, "Select Directory for Verification Report", os.getcwd())
        if not out_dir:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        with self.sim_lock:
            rdl = dict(self.latest_rdl)
            report = {
                "timestamp": ts,
                "scene_id": self.scene_id,
                "scene_name": SCENE_DISPLAY_NAMES[self.scene_id],
                "transport": self.transport_client.transport,
                "target_host": f"{self.transport_client.host}:{self.transport_client.port}",
                "rtt_ms": round(self.transport_client.last_rtt_ms, 3),
                "active_dof": int(rdl["active_dof"]),
                "dynamics_consistency_peak_on_nm": round(self.max_bias_err_on, 5),
                "tracking_error_peak_on_rad": round(self.max_track_err_on, 5),
                "tracking_error_peak_off_rad": round(self.max_track_err_off, 5),
                "t_dyn_avg_us": round(rdl["t_dyn_avg_us"], 2),
                "t_dyn_wcet_us": round(rdl["t_dyn_wcet_us"], 2),
                "t_rebuild_last_us": round(rdl["t_rebuild_us"], 2),
                "t_rt_jitter_max_us": round(rdl["t_rt_jitter_max_us"], 2),
                "rt_drop_count": int(rdl["rt_drop_count"]),
                "rt_heap_allocs": int(rdl["rt_heap_allocs"]),
                "verdict": "PASS" if (rdl["rt_heap_allocs"] == 0 and rdl["t_dyn_wcet_us"] < 500.0) else "CHECK",
            }

        json_path = os.path.join(out_dir, f"rdl_pil_report_{ts}.json")
        md_path = os.path.join(out_dir, f"rdl_pil_report_{ts}.md")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)

        md_lines = [
            f"# RDL Dynamic Topology Reconstruction PIL Verification Report ({ts})",
            "",
            f"- **Robot Configuration**: `{report['scene_name']}`",
            f"- **Transport**: `{report['transport'].upper()}` -> `{report['target_host']}` (RTT: `{report['rtt_ms']} ms`)",
            f"- **Overall Verdict**: **{report['verdict']}**",
            "",
            "| Verification Metric | Measured Value | Target / Criterion |",
            "| :--- | :--- | :--- |",
            f"| Online Gravity Dynamics Residual (Reconfig ON) | `{report['dynamics_consistency_peak_on_nm']} Nm` | `< 0.45 Nm` |",
            f"| Peak Joint Tracking Error (Reconfig ON vs OFF) | `{report['tracking_error_peak_on_rad']} rad` vs `{report['tracking_error_peak_off_rad']} rad` | Zero-droop stability |",
            f"| C++ / RPi Dynamics Compute Time (Avg / WCET) | `{report['t_dyn_avg_us']} us / {report['t_dyn_wcet_us']} us` | `< 1000 us (1 kHz)` |",
            f"| Online Shadow Graph Rebuild Latency | `{report['t_rebuild_last_us']} us` | Zero RT stall |",
            f"| Hard-RT Wakeup Jitter (Max) | `{report['t_rt_jitter_max_us']} us` | Deterministic 1 kHz |",
            f"| RT Dropped Frames / RT Heap Allocations | `{report['rt_drop_count']} / {report['rt_heap_allocs']}` | `0 / 0` |",
        ]
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines) + "\n")

        QMessageBox.information(self, "Report Exported", f"Verification report saved:\n{md_path}\n{json_path}")

    def closeEvent(self, event):
        self._running = False
        if self.sim_thread.is_alive():
            self.sim_thread.join(timeout=0.5)
        self.transport_client.disconnect()
        super().closeEvent(event)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-Config MuJoCo PIL Showcase for RDL Dynamic Topology Reconstruction"
    )
    parser.add_argument("--transport", choices=["udp", "tcp"], default="udp", help="UDP (local/LAN) or TCP (remote)")
    parser.add_argument("--host", default="127.0.0.1", help="Target IP of C++ RDL controller")
    parser.add_argument("--port", type=int, default=5600, help="Target UDP/TCP port")
    parser.add_argument("--scene", type=int, choices=[0, 1, 2], default=0,
                        help="Initial scene: 0=UR-6DOF, 1=Dual-Branch, 2=X-Shape")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app = QApplication(sys.argv)
    win = TopologyShowcaseWindow(
        init_transport=args.transport,
        init_host=args.host,
        init_port=args.port,
        init_scene=args.scene,
    )
    win.show()
    sys.exit(app.exec_())
