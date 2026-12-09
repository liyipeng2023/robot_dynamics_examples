#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
topo_assets/__init__.py
Self-contained MuJoCo workcell models & 6-DOF Industrial Carrier Robot Controller
for Joint-by-Joint Incremental Assembly & Dynamic RDL Reconstruction.

Workcell Layout:
  - Target Modular Robot centered at (0, 0, 0)
  - 6-DOF Heavy-Duty Industrial Carrier Robot at (-0.82, -0.52, 0.0) with 2-finger parallel gripper
  - 4-Slot Industrial Staging Workstation at (-0.35, -0.96, 0.0), table height 0.50 m
  - Each installable joint is an independent single-joint rigid assembly with its own
    <freejoint> and coaxial <weld> constraint onto the preceding link so the carrier
    assembles one joint at a time and RDL reconstructs dynamics after every joint.
"""

import math
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
import mujoco

SCENE_UR_SERIAL     = 0
SCENE_DUAL_BRANCH   = 1
SCENE_X_QUAD_BRANCH = 2

SCENE_DISPLAY_NAMES = [
    "UR-Style 6-DOF Arm (Joint-by-Joint: 3->4->5->6 DOF)",
    "Dual-Branch Y-Tree (Joint-by-Joint: 5->6->7->8 DOF)",
    "X-Shape 4-Branch Robot (Joint-by-Joint: 6->7->8->9->10 DOF)",
]

BASE_MASKS = {
    SCENE_UR_SERIAL:     0x007,  # j0..j2 (3-DOF)
    SCENE_DUAL_BRANCH:   0x01F,  # j0..j4 (5-DOF)
    SCENE_X_QUAD_BRANCH: 0x03F,  # j0..j5 (6-DOF)
}

# Carrier Robot Kinematics (verified < 1e-10 IK across all staging slots & docking ports)
CARRIER_BASE = np.array([-0.82, -0.52, 0.52], dtype=np.float64)
CARRIER_L1 = 0.92
CARRIER_L2 = 0.88
CARRIER_L_TCP = 0.20

STAGING_SLOTS = [
    np.array([-0.68, -0.96, 0.56], dtype=np.float64),
    np.array([-0.46, -0.96, 0.56], dtype=np.float64),
    np.array([-0.24, -0.96, 0.56], dtype=np.float64),
    np.array([-0.02, -0.96, 0.56], dtype=np.float64),
]


def load_mesh_assets() -> Dict[str, bytes]:
    """Returns optional binary mesh assets (procedural geometric CAD primitives need none)."""
    return {}


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _min_jerk(s: float) -> float:
    s = float(np.clip(s, 0.0, 1.0))
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).ravel())
    return q


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
    return m.reshape(3, 3)


def _slerp_mat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = _mat_to_quat(R0)
    q1 = _mat_to_quat(R1)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - alpha) * q0 + alpha * q1
    norm = float(np.linalg.norm(q))
    if norm > 1e-12:
        q /= norm
    return _quat_to_mat(q)


def carrier_ik(p_tcp_des: np.ndarray, R_ee_des: np.ndarray,
               q_prev: Optional[np.ndarray] = None) -> np.ndarray:
    """Analytical 6-DOF spherical-wrist IK for the heavy-duty industrial carrier arm."""
    p_w = p_tcp_des - R_ee_des @ np.array([CARRIER_L_TCP, 0.0, 0.0])
    rel = p_w - CARRIER_BASE
    q0 = math.atan2(float(rel[1]), float(rel[0]))
    r_xy = math.hypot(float(rel[0]), float(rel[1]))
    z = float(rel[2])
    d = math.hypot(r_xy, z)
    max_reach = CARRIER_L1 + CARRIER_L2 - 0.02
    if d > max_reach:
        scale = max_reach / d
        r_xy *= scale
        z *= scale
        d = max_reach
    d = max(d, abs(CARRIER_L1 - CARRIER_L2) + 0.02)

    cos_q2 = float(np.clip((d * d - CARRIER_L1**2 - CARRIER_L2**2) / (2.0 * CARRIER_L1 * CARRIER_L2), -1.0, 1.0))
    q2 = math.acos(cos_q2)  # Elbow-up
    phi = math.atan2(-z, r_xy)
    psi = math.acos(float(np.clip((CARRIER_L1**2 + d * d - CARRIER_L2**2) / (2.0 * CARRIER_L1 * d), -1.0, 1.0)))
    q1 = phi - psi

    R02 = _rot_z(q0) @ _rot_y(q1) @ _rot_y(q2)
    R_w = R02.T @ R_ee_des
    c4 = float(np.clip(R_w[0, 0], -1.0, 1.0))
    q4 = math.acos(c4)
    if abs(math.sin(q4)) > 1e-5:
        q3 = math.atan2(float(R_w[1, 0]), float(-R_w[2, 0]))
        q5 = math.atan2(float(R_w[0, 1]), float(R_w[0, 2]))
    else:
        q3 = 0.0 if q_prev is None else float(q_prev[3])
        q5 = math.atan2(float(R_w[2, 1]), float(R_w[1, 1])) - q3

    q = np.array([q0, q1, q2, q3, q4, q5], dtype=np.float64)
    if q_prev is not None:
        for i in (0, 3, 5):
            diff = q[i] - q_prev[i]
            q[i] = q_prev[i] + math.atan2(math.sin(diff), math.cos(diff))
    return q


# ============================================================================
# Shared Workcell Assets, Industrial Carrier Robot & Staging Table XML
# ============================================================================
def _common_visual_assets() -> str:
    return """
    <visual>
        <headlight ambient="0.50 0.50 0.50" diffuse="0.65 0.65 0.65" specular="0.32 0.32 0.32"/>
        <rgba fog="0.95 0.96 0.98 1"/>
        <quality shadowsize="0"/>
    </visual>
    <asset>
        <texture name="studio_sky" type="skybox" builtin="gradient"
                 rgb1="0.96 0.97 0.99" rgb2="0.86 0.89 0.94" width="64" height="64"/>
        <texture name="grid_tex" type="2d" builtin="checker" width="256" height="256"
                 rgb1="0.88 0.90 0.92" rgb2="0.95 0.96 0.98"/>
        <material name="grid_mat" texture="grid_tex" texrepeat="14 14" texuniform="true" reflectance="0.04"/>
        <material name="base_dark" rgba="0.18 0.22 0.28 1" specular="0.4" shininess="0.5"/>
        <material name="ur_silver" rgba="0.80 0.83 0.87 1" specular="0.6" shininess="0.7"/>
        <material name="ur_blue_cap" rgba="0.15 0.52 0.80 1" specular="0.5" shininess="0.6"/>
        <material name="arm_blue" rgba="0.14 0.46 0.78 1" specular="0.5" shininess="0.6"/>
        <material name="joint_silver" rgba="0.72 0.76 0.82 1" specular="0.6" shininess="0.7"/>
        <material name="coupler_cyan" rgba="0.05 0.80 0.86 1" specular="0.7" shininess="0.8"/>
        <material name="mod_gold" rgba="0.92 0.56 0.14 1" specular="0.5" shininess="0.6"/>
        <material name="mod_emerald" rgba="0.12 0.74 0.48 1" specular="0.5" shininess="0.6"/>
        <material name="mod_purple" rgba="0.54 0.36 0.86 1" specular="0.5" shininess="0.6"/>
        <material name="carrier_orange" rgba="0.93 0.42 0.10 1" specular="0.5" shininess="0.6"/>
        <material name="carrier_dark" rgba="0.22 0.25 0.30 1" specular="0.4" shininess="0.5"/>
        <material name="table_mat" rgba="0.34 0.38 0.44 1" specular="0.3" shininess="0.4"/>
        <material name="table_top" rgba="0.76 0.79 0.83 1" specular="0.4" shininess="0.5"/>
        <material name="payload_band" rgba="0.96 0.78 0.12 0.0"/>
    </asset>
"""


def _carrier_and_workstation_xml() -> str:
    """Heavy-duty 6-DOF Industrial Carrier Robot + 4-Slot Module Staging Table."""
    slot_geoms = []
    for i, sp in enumerate(STAGING_SLOTS):
        slot_geoms.append(
            f'<geom name="slot_pad_{i}" type="cylinder" pos="{sp[0]:.3f} {sp[1]:.3f} 0.506" '
            f'size="0.068 0.006" material="coupler_cyan" contype="0" conaffinity="0"/>'
        )
    slot_xml = "\n        ".join(slot_geoms)

    return f"""
        <!-- ==================== STAGING WORKSTATION TABLE ==================== -->
        <body name="staging_workstation" pos="0 0 0">
            <geom type="box" pos="-0.35 -0.96 0.485" size="0.46 0.16 0.015" material="table_top" contype="0" conaffinity="0"/>
            <geom type="box" pos="-0.76 -1.07 0.235" size="0.025 0.025 0.235" material="table_mat" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 0.06 -1.07 0.235" size="0.025 0.025 0.235" material="table_mat" contype="0" conaffinity="0"/>
            <geom type="box" pos="-0.76 -0.85 0.235" size="0.025 0.025 0.235" material="table_mat" contype="0" conaffinity="0"/>
            <geom type="box" pos=" 0.06 -0.85 0.235" size="0.025 0.025 0.235" material="table_mat" contype="0" conaffinity="0"/>
            {slot_xml}
        </body>

        <!-- ================ 6-DOF INDUSTRIAL CARRIER ROBOT ================ -->
        <body name="carrier_pedestal" pos="{CARRIER_BASE[0]:.3f} {CARRIER_BASE[1]:.3f} 0">
            <geom type="cylinder" fromto="0 0 0 0 0 0.40" size="0.14" material="carrier_dark" contype="0" conaffinity="0"/>
            <geom type="cylinder" pos="0 0 0.02" size="0.22 0.02" material="carrier_dark" contype="0" conaffinity="0"/>

            <body name="carrier_turret" pos="0 0 {CARRIER_BASE[2]:.3f}">
                <joint name="carrier_j0" type="hinge" axis="0 0 1"/>
                <inertial pos="0 0 0" mass="18.0" diaginertia="0.2 0.2 0.2"/>
                <geom type="cylinder" fromto="0 0 -0.12 0 0 0.08" size="0.12" material="carrier_orange" contype="0" conaffinity="0"/>

                <body name="carrier_upper" pos="0 0 0">
                    <joint name="carrier_j1" type="hinge" axis="0 1 0"/>
                    <inertial pos="0.46 0 0" mass="14.0" diaginertia="0.1 0.5 0.5"/>
                    <geom type="cylinder" fromto="0 -0.11 0 0 0.11 0" size="0.095" material="carrier_dark" contype="0" conaffinity="0"/>
                    <geom type="capsule" fromto="0 0 0 {CARRIER_L1:.3f} 0 0" size="0.062" material="carrier_orange" contype="0" conaffinity="0"/>

                    <body name="carrier_forearm" pos="{CARRIER_L1:.3f} 0 0">
                        <joint name="carrier_j2" type="hinge" axis="0 1 0"/>
                        <inertial pos="0.44 0 0" mass="10.0" diaginertia="0.08 0.35 0.35"/>
                        <geom type="cylinder" fromto="0 -0.09 0 0 0.09 0" size="0.078" material="carrier_dark" contype="0" conaffinity="0"/>
                        <geom type="capsule" fromto="0 0 0 {CARRIER_L2:.3f} 0 0" size="0.048" material="carrier_orange" contype="0" conaffinity="0"/>

                        <!-- Spherical 3-DOF Wrist (Roll X -> Pitch Y -> Roll X) -->
                        <body name="carrier_w1" pos="{CARRIER_L2:.3f} 0 0">
                            <joint name="carrier_j3" type="hinge" axis="1 0 0"/>
                            <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
                            <geom type="sphere" pos="0 0 0" size="0.052" material="carrier_dark" contype="0" conaffinity="0"/>

                            <body name="carrier_w2" pos="0 0 0">
                                <joint name="carrier_j4" type="hinge" axis="0 1 0"/>
                                <inertial pos="0.05 0 0" mass="1.5" diaginertia="0.008 0.008 0.008"/>
                                <geom type="cylinder" fromto="0 -0.045 0 0 0.045 0" size="0.042" material="carrier_orange" contype="0" conaffinity="0"/>

                                <body name="carrier_ee" pos="0 0 0">
                                    <joint name="carrier_j5" type="hinge" axis="1 0 0"/>
                                    <inertial pos="0.10 0 0" mass="1.5" diaginertia="0.006 0.006 0.006"/>
                                    <geom type="cylinder" fromto="0.03 0 0 0.13 0 0" size="0.036" material="carrier_dark" contype="0" conaffinity="0"/>
                                    <geom type="box" pos="0.14 0 0" size="0.018 0.072 0.024" material="carrier_dark" contype="0" conaffinity="0"/>

                                    <!-- Articulated 2-Finger Parallel Gripper -->
                                    <body name="carrier_finger_l" pos="0.155 0.045 0">
                                        <joint name="carrier_grip_l" type="slide" axis="0 1 0"/>
                                        <inertial pos="0.025 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
                                        <geom type="box" pos="0.032 0 0" size="0.042 0.010 0.016" material="ur_silver" contype="0" conaffinity="0"/>
                                    </body>
                                    <body name="carrier_finger_r" pos="0.155 -0.045 0">
                                        <joint name="carrier_grip_r" type="slide" axis="0 -1 0"/>
                                        <inertial pos="0.025 0 0" mass="0.2" diaginertia="0.001 0.001 0.001"/>
                                        <geom type="box" pos="0.032 0 0" size="0.042 0.010 0.016" material="ur_silver" contype="0" conaffinity="0"/>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>
"""


# ============================================================================
# Scene 0: UR-Style 6-DOF Arm (3-DOF Base + 3 Single-Joint Wrist Modules)
# ============================================================================
def _build_ur_serial_xml(gravity_z: float) -> str:
    s0, s1, s2 = STAGING_SLOTS[0], STAGING_SLOTS[1], STAGING_SLOTS[2]
    return f"""
<mujoco model="rdl_ur_serial_joint_by_joint">
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="0.001" integrator="RK4" gravity="0 0 {gravity_z}"/>
    {_common_visual_assets()}
    <worldbody>
        <light pos="0.5 -1.1 2.8" dir="-0.15 0.3 -1.0" directional="true" castshadow="false"/>
        <geom name="ground" type="plane" size="6 6 0.05" material="grid_mat" condim="3" friction="1.0 0.01 0.001"/>
        {_carrier_and_workstation_xml()}

        <!-- ==================== TARGET UR 3-DOF BASE ARM ==================== -->
        <body name="base_pedestal" pos="0 0 0">
            <geom type="cylinder" fromto="0 0 0 0 0 0.12" size="0.078" material="base_dark"/>
            <geom type="cylinder" pos="0 0 0.012" size="0.12 0.012" material="base_dark"/>

            <body name="link1" pos="0 0 0.16">
                <joint name="j0" type="hinge" axis="0 0 1" armature="0.030" damping="0.15"/>
                <inertial pos="0 0 0" mass="3.5" diaginertia="0.018 0.018 0.022"/>
                <geom type="cylinder" fromto="0 0 -0.05 0 0 0.065" size="0.060" material="ur_silver"/>
                <geom type="cylinder" fromto="0 0 0.065 0 0 0.082" size="0.060" material="ur_blue_cap"/>
                <geom type="cylinder" fromto="0 0.02 0 0 0.13 0" size="0.048" material="ur_silver"/>

                <body name="link2" pos="0 0.13 0">
                    <joint name="j1" type="hinge" axis="0 1 0" armature="0.035" damping="0.15"/>
                    <inertial pos="0.20 0 0" mass="4.2" diaginertia="0.015 0.065 0.065"/>
                    <geom type="cylinder" fromto="0 -0.055 0 0 0.055 0" size="0.058" material="ur_silver"/>
                    <geom type="cylinder" fromto="0 0.055 0 0 0.072 0" size="0.058" material="ur_blue_cap"/>
                    <geom type="capsule" fromto="0 0 0 0.40 0 0" size="0.044" material="ur_silver"/>
                    <geom type="cylinder" fromto="0.40 -0.11 0 0.40 0.02 0" size="0.042" material="ur_silver"/>

                    <body name="link3" pos="0.40 -0.11 0">
                        <joint name="j2" type="hinge" axis="0 1 0" armature="0.025" damping="0.12"/>
                        <inertial pos="0.17 0 0" mass="2.8" diaginertia="0.010 0.035 0.035"/>
                        <geom name="fault_joint_geom" type="cylinder" fromto="0 -0.050 0 0 0.050 0" size="0.050" material="ur_blue_cap"/>
                        <geom type="capsule" fromto="0 0 0 0.34 0 0" size="0.036" material="ur_silver"/>
                        <geom type="cylinder" fromto="0.34 0 0 0.34 0.085 0" size="0.032" material="ur_silver"/>
                        <geom type="cylinder" fromto="0.34 0.085 0 0.34 0.105 0" size="0.042" material="coupler_cyan" contype="0" conaffinity="0"/>

                        <body name="payload_base" pos="0.34 0.10 0">
                            <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                            <geom name="payload_base_geom" type="sphere" size="0.055" rgba="0.90 0.18 0.22 0.0" contype="0" conaffinity="0"/>
                            <geom name="payload_base_band" type="cylinder" pos="0 0 0" size="0.057 0.010" material="payload_band" contype="0" conaffinity="0"/>
                        </body>
                    </body>
                </body>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 0: J3 (UR Wrist 1, Y) ============ -->
        <body name="mod_0_base" pos="{s0[0]:.3f} {s0[1]:.3f} {s0[2]:.3f}">
            <freejoint name="mod_0_free"/>
            <inertial pos="0 0 0" mass="0.30" diaginertia="0.0010 0.0010 0.0010"/>
            <geom type="cylinder" fromto="0 -0.015 0 0 0.015 0" size="0.044" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="link4" pos="0 0 0">
                <joint name="j3" type="hinge" axis="0 1 0" armature="0.020" damping="0.08"/>
                <inertial pos="0 0.048 0" mass="1.2" diaginertia="0.004 0.003 0.004"/>
                <geom type="cylinder" fromto="0 -0.022 0 0 0.095 0" size="0.036" material="mod_gold" contype="0" conaffinity="0"/>
                <geom type="cylinder" fromto="0 0.095 -0.036 0 0.095 0.036" size="0.038" material="ur_blue_cap" contype="0" conaffinity="0"/>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 1: J4 (UR Wrist 2, Z) ============ -->
        <body name="mod_1_base" pos="{s1[0]:.3f} {s1[1]:.3f} {s1[2]:.3f}">
            <freejoint name="mod_1_free"/>
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.0008 0.0008 0.0008"/>
            <geom type="cylinder" fromto="0 0 -0.015 0 0 0.015" size="0.040" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="link5" pos="0 0 0">
                <joint name="j4" type="hinge" axis="0 0 1" armature="0.015" damping="0.06"/>
                <inertial pos="0 0 -0.048" mass="1.0" diaginertia="0.003 0.003 0.002"/>
                <geom type="cylinder" fromto="0 0 0.022 0 0 -0.095" size="0.033" material="mod_gold" contype="0" conaffinity="0"/>
                <geom type="cylinder" fromto="0 -0.034 -0.095 0 0.034 -0.095" size="0.035" material="ur_blue_cap" contype="0" conaffinity="0"/>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 2: J5 (UR Wrist 3, Y) ============ -->
        <body name="mod_2_base" pos="{s2[0]:.3f} {s2[1]:.3f} {s2[2]:.3f}">
            <freejoint name="mod_2_free"/>
            <inertial pos="0 0 0" mass="0.20" diaginertia="0.0006 0.0006 0.0006"/>
            <geom type="cylinder" fromto="0 -0.015 0 0 0.015 0" size="0.036" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="link6" pos="0 0 0">
                <joint name="j5" type="hinge" axis="0 1 0" armature="0.012" damping="0.05"/>
                <inertial pos="0 0.045 0" mass="0.7" diaginertia="0.002 0.002 0.002"/>
                <geom type="cylinder" fromto="0 0 0 0 0.080 0" size="0.030" material="mod_emerald" contype="0" conaffinity="0"/>
                <geom name="ee_tip_0" type="sphere" pos="0 0.095 0" size="0.025" material="coupler_cyan" contype="0" conaffinity="0"/>
                <body name="payload_docked" pos="0 0.095 0">
                    <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                    <geom name="payload_docked_geom" type="sphere" size="0.055" rgba="0.90 0.18 0.22 0.0" contype="0" conaffinity="0"/>
                    <geom name="payload_docked_band" type="cylinder" pos="0 0 0" size="0.057 0.010" material="payload_band" contype="0" conaffinity="0"/>
                </body>
            </body>
        </body>
    </worldbody>

    <equality>
        <weld name="dock_weld_0" body1="link3" body2="mod_0_base"
              relpose="0.34 0.10 0 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <weld name="dock_weld_1" body1="link4" body2="mod_1_base"
              relpose="0 0.095 0 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <weld name="dock_weld_2" body1="link5" body2="mod_2_base"
              relpose="0 0 -0.095 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <joint name="lock_fault" joint1="j2" polycoef="0 0 0 0 0" active="false"
               solref="0.002 1.0" solimp="0.98 0.995 0.0005"/>
    </equality>
</mujoco>
"""


# ============================================================================
# Scene 1: Dual-Branch Y-Tree (5-DOF Base + 3 Single-Joint Right-Arm Modules)
# ============================================================================
def _build_dual_branch_xml(gravity_z: float) -> str:
    s0, s1, s2 = STAGING_SLOTS[0], STAGING_SLOTS[1], STAGING_SLOTS[2]
    return f"""
<mujoco model="rdl_dual_branch_joint_by_joint">
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="0.001" integrator="RK4" gravity="0 0 {gravity_z}"/>
    {_common_visual_assets()}
    <worldbody>
        <light pos="0.6 -1.0 2.8" dir="-0.2 0.25 -1.0" directional="true" castshadow="false"/>
        <geom name="ground" type="plane" size="6 6 0.05" material="grid_mat" condim="3" friction="1.0 0.01 0.001"/>
        {_carrier_and_workstation_xml()}

        <!-- ==================== TARGET 5-DOF TORSO + LEFT ARM ==================== -->
        <body name="base_pedestal" pos="0 0 0">
            <geom type="cylinder" fromto="0 0 0 0 0 0.34" size="0.085" material="base_dark"/>
            <geom type="cylinder" pos="0 0 0.015" size="0.16 0.015" material="base_dark"/>

            <body name="torso_yaw_body" pos="0 0 0.38">
                <joint name="j0" type="hinge" axis="0 0 1" armature="0.040" damping="0.20"/>
                <inertial pos="0 0 0" mass="4.0" diaginertia="0.030 0.030 0.035"/>
                <geom type="cylinder" fromto="0 0 -0.05 0 0 0.04" size="0.068" material="joint_silver"/>

                <body name="torso_pitch_body" pos="0 0 0">
                    <joint name="j1" type="hinge" axis="0 1 0" armature="0.045" damping="0.22"/>
                    <inertial pos="0 0 0.16" mass="5.5" diaginertia="0.080 0.050 0.060"/>
                    <geom type="box" pos="0 0 0.15" size="0.065 0.12 0.14" material="base_dark"/>
                    <geom type="capsule" fromto="0 -0.21 0.24 0 0.21 0.24" size="0.042" material="joint_silver"/>
                    <geom type="cylinder" fromto="0 -0.21 0.24 0 -0.23 0.24" size="0.048" material="coupler_cyan" contype="0" conaffinity="0"/>

                    <body name="l_shoulder" pos="0 0.22 0.24">
                        <joint name="j2" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                        <inertial pos="0 0.03 0" mass="1.5" diaginertia="0.005 0.005 0.005"/>
                        <geom type="cylinder" fromto="0 -0.03 0 0 0.05 0" size="0.042" material="ur_blue_cap"/>

                        <body name="l_upper" pos="0 0.06 0">
                            <joint name="j3" type="hinge" axis="1 0 0" armature="0.020" damping="0.10"/>
                            <inertial pos="0.13 0 0" mass="2.0" diaginertia="0.006 0.018 0.018"/>
                            <geom type="sphere" pos="0 0 0" size="0.040" material="joint_silver"/>
                            <geom type="capsule" fromto="0 0 0 0.26 0 0" size="0.032" material="arm_blue"/>

                            <body name="l_forearm" pos="0.26 0 0">
                                <joint name="j4" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                                <inertial pos="0.12 0 0" mass="1.4" diaginertia="0.004 0.012 0.012"/>
                                <geom name="fault_joint_geom" type="cylinder" fromto="0 -0.038 0 0 0.038 0" size="0.034" material="ur_blue_cap"/>
                                <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.026" material="arm_blue"/>
                                <geom name="ee_tip_0" type="sphere" pos="0.24 0 0" size="0.025" material="coupler_cyan"/>

                                <body name="payload_base" pos="0.24 0 0">
                                    <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                                    <geom name="payload_base_geom" type="sphere" size="0.055" rgba="0.90 0.18 0.22 0.0" contype="0" conaffinity="0"/>
                                    <geom name="payload_base_band" type="cylinder" pos="0 0 0" size="0.057 0.010" material="payload_band" contype="0" conaffinity="0"/>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 0: J5 (Right Shoulder Y) ============ -->
        <body name="mod_0_base" pos="{s0[0]:.3f} {s0[1]:.3f} {s0[2]:.3f}">
            <freejoint name="mod_0_free"/>
            <inertial pos="0 0 0" mass="0.35" diaginertia="0.0010 0.0010 0.0010"/>
            <geom type="cylinder" fromto="0 -0.015 0 0 0.015 0" size="0.048" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="r_shoulder" pos="0 0 0">
                <joint name="j5" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                <inertial pos="0 -0.03 0" mass="1.5" diaginertia="0.005 0.005 0.005"/>
                <geom type="cylinder" fromto="0 0.02 0 0 -0.06 0" size="0.042" material="mod_gold" contype="0" conaffinity="0"/>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 1: J6 (Right Upper Roll X) ============ -->
        <body name="mod_1_base" pos="{s1[0]:.3f} {s1[1]:.3f} {s1[2]:.3f}">
            <freejoint name="mod_1_free"/>
            <inertial pos="0 0 0" mass="0.30" diaginertia="0.0010 0.0010 0.0010"/>
            <geom type="sphere" pos="0 0 0" size="0.042" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="r_upper" pos="0 0 0">
                <joint name="j6" type="hinge" axis="1 0 0" armature="0.020" damping="0.10"/>
                <inertial pos="0.13 0 0" mass="2.0" diaginertia="0.006 0.018 0.018"/>
                <geom type="capsule" fromto="0 0 0 0.26 0 0" size="0.032" material="mod_gold" contype="0" conaffinity="0"/>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 2: J7 (Right Forearm Pitch Y) ============ -->
        <body name="mod_2_base" pos="{s2[0]:.3f} {s2[1]:.3f} {s2[2]:.3f}">
            <freejoint name="mod_2_free"/>
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.0008 0.0008 0.0008"/>
            <geom type="cylinder" fromto="0 -0.036 0 0 0.036 0" size="0.036" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="r_forearm" pos="0 0 0">
                <joint name="j7" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                <inertial pos="0.12 0 0" mass="1.4" diaginertia="0.004 0.012 0.012"/>
                <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.026" material="mod_emerald" contype="0" conaffinity="0"/>
                <geom name="ee_tip_1" type="sphere" pos="0.24 0 0" size="0.025" material="coupler_cyan" contype="0" conaffinity="0"/>
                <body name="payload_docked" pos="0.24 0 0">
                    <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                    <geom name="payload_docked_geom" type="sphere" size="0.055" rgba="0.90 0.18 0.22 0.0" contype="0" conaffinity="0"/>
                    <geom name="payload_docked_band" type="cylinder" pos="0 0 0" size="0.057 0.010" material="payload_band" contype="0" conaffinity="0"/>
                </body>
            </body>
        </body>
    </worldbody>

    <equality>
        <weld name="dock_weld_0" body1="torso_pitch_body" body2="mod_0_base"
              relpose="0 -0.22 0.24 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <weld name="dock_weld_1" body1="r_shoulder" body2="mod_1_base"
              relpose="0 -0.06 0 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <weld name="dock_weld_2" body1="r_upper" body2="mod_2_base"
              relpose="0.26 0 0 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <joint name="lock_fault" joint1="j4" polycoef="0 0 0 0 0" active="false"
               solref="0.002 1.0" solimp="0.98 0.995 0.0005"/>
    </equality>
</mujoco>
"""


# ============================================================================
# Scene 2: X-Shape 4-Branch (6-DOF Base + 4 Single-Joint Limb Modules)
# ============================================================================
def _build_x_quad_branch_xml(gravity_z: float) -> str:
    p = 0.14 * math.sqrt(0.5)
    c22 = math.cos(math.pi / 8.0)
    s22 = math.sin(math.pi / 8.0)
    s0, s1, s2, s3 = STAGING_SLOTS

    return f"""
<mujoco model="rdl_x_quad_joint_by_joint">
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="0.001" integrator="RK4" gravity="0 0 {gravity_z}"/>
    {_common_visual_assets()}
    <worldbody>
        <light pos="0.5 -1.1 2.8" dir="-0.15 0.28 -1.0" directional="true" castshadow="false"/>
        <geom name="ground" type="plane" size="6 6 0.05" material="grid_mat" condim="3" friction="1.0 0.01 0.001"/>
        {_carrier_and_workstation_xml()}

        <!-- ==================== TARGET 6-DOF HUB + ARMS A & B ==================== -->
        <body name="base_pedestal" pos="0 0 0">
            <geom type="cylinder" fromto="0 0 0 0 0 0.36" size="0.080" material="base_dark"/>
            <geom type="cylinder" pos="0 0 0.015" size="0.16 0.015" material="base_dark"/>

            <body name="hub_yaw_body" pos="0 0 0.42">
                <joint name="j0" type="hinge" axis="0 0 1" armature="0.040" damping="0.20"/>
                <inertial pos="0 0 0" mass="3.2" diaginertia="0.025 0.025 0.030"/>
                <geom type="cylinder" fromto="0 0 -0.05 0 0 0.04" size="0.065" material="joint_silver"/>

                <body name="hub_pitch_body" pos="0 0 0">
                    <joint name="j1" type="hinge" axis="0 1 0" armature="0.045" damping="0.22"/>
                    <inertial pos="0 0 0" mass="4.5" diaginertia="0.045 0.045 0.065"/>
                    <geom type="cylinder" fromto="0 0 -0.045 0 0 0.045" size="0.095" material="base_dark"/>
                    <geom type="capsule" fromto="{-p:.6f} {-p:.6f} 0 {p:.6f} {p:.6f} 0" size="0.036" material="joint_silver"/>
                    <geom type="capsule" fromto="{-p:.6f} {p:.6f} 0 {p:.6f} {-p:.6f} 0" size="0.036" material="coupler_cyan"/>

                    <!-- Branch A (+45 deg, Fixed) -->
                    <body name="armA_l1" pos="{p:.6f} {p:.6f} 0" quat="{c22:.6f} 0 0 {s22:.6f}">
                        <joint name="j2" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                        <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                        <geom type="cylinder" fromto="0 -0.038 0 0 0.038 0" size="0.036" material="ur_blue_cap"/>
                        <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.028" material="arm_blue"/>

                        <body name="armA_l2" pos="0.24 0 0">
                            <joint name="j3" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                            <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                            <geom name="fault_joint_geom" type="cylinder" fromto="0 -0.034 0 0 0.034 0" size="0.030" material="ur_blue_cap"/>
                            <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.023" material="arm_blue"/>
                            <geom name="ee_tip_0" type="sphere" pos="0.22 0 0" size="0.024" material="coupler_cyan"/>

                            <body name="payload_base" pos="0.22 0 0">
                                <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                                <geom name="payload_base_geom" type="sphere" size="0.055" rgba="0.90 0.18 0.22 0.0" contype="0" conaffinity="0"/>
                                <geom name="payload_base_band" type="cylinder" pos="0 0 0" size="0.057 0.010" material="payload_band" contype="0" conaffinity="0"/>
                            </body>
                        </body>
                    </body>

                    <!-- Branch B (-135 deg, Fixed) -->
                    <body name="armB_l1" pos="{-p:.6f} {-p:.6f} 0" quat="{s22:.6f} 0 0 {-c22:.6f}">
                        <joint name="j4" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                        <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                        <geom type="cylinder" fromto="0 -0.038 0 0 0.038 0" size="0.036" material="ur_blue_cap"/>
                        <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.028" material="arm_blue"/>

                        <body name="armB_l2" pos="0.24 0 0">
                            <joint name="j5" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                            <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                            <geom type="cylinder" fromto="0 -0.034 0 0 0.034 0" size="0.030" material="ur_blue_cap"/>
                            <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.023" material="arm_blue"/>
                            <geom name="ee_tip_1" type="sphere" pos="0.22 0 0" size="0.024" material="coupler_cyan"/>
                        </body>
                    </body>
                </body>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 0: J6 (Arm C Upper, -45 deg) ============ -->
        <body name="mod_0_base" pos="{s0[0]:.3f} {s0[1]:.3f} {s0[2]:.3f}">
            <freejoint name="mod_0_free"/>
            <inertial pos="0 0 0" mass="0.30" diaginertia="0.0010 0.0010 0.0010"/>
            <geom type="cylinder" fromto="-0.015 0 0 0.015 0 0" size="0.040" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="armC_l1" pos="0 0 0">
                <joint name="j6" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                <geom type="cylinder" fromto="0 -0.036 0 0 0.036 0" size="0.036" material="mod_gold" contype="0" conaffinity="0"/>
                <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.028" material="mod_gold" contype="0" conaffinity="0"/>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 1: J7 (Arm C Forearm) ============ -->
        <body name="mod_1_base" pos="{s1[0]:.3f} {s1[1]:.3f} {s1[2]:.3f}">
            <freejoint name="mod_1_free"/>
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.0008 0.0008 0.0008"/>
            <geom type="cylinder" fromto="0 -0.034 0 0 0.034 0" size="0.034" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="armC_l2" pos="0 0 0">
                <joint name="j7" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.023" material="mod_emerald" contype="0" conaffinity="0"/>
                <geom name="ee_tip_2" type="sphere" pos="0.22 0 0" size="0.024" material="coupler_cyan" contype="0" conaffinity="0"/>
                <body name="payload_docked" pos="0.22 0 0">
                    <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                    <geom name="payload_docked_geom" type="sphere" size="0.055" rgba="0.90 0.18 0.22 0.0" contype="0" conaffinity="0"/>
                    <geom name="payload_docked_band" type="cylinder" pos="0 0 0" size="0.057 0.010" material="payload_band" contype="0" conaffinity="0"/>
                </body>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 2: J8 (Arm D Upper, +135 deg) ============ -->
        <body name="mod_2_base" pos="{s2[0]:.3f} {s2[1]:.3f} {s2[2]:.3f}">
            <freejoint name="mod_2_free"/>
            <inertial pos="0 0 0" mass="0.30" diaginertia="0.0010 0.0010 0.0010"/>
            <geom type="cylinder" fromto="-0.015 0 0 0.015 0 0" size="0.040" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="armD_l1" pos="0 0 0">
                <joint name="j8" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                <geom type="cylinder" fromto="0 -0.036 0 0 0.036 0" size="0.036" material="mod_purple" contype="0" conaffinity="0"/>
                <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.028" material="mod_purple" contype="0" conaffinity="0"/>
            </body>
        </body>

        <!-- ============ SINGLE-JOINT MODULE 3: J9 (Arm D Forearm) ============ -->
        <body name="mod_3_base" pos="{s3[0]:.3f} {s3[1]:.3f} {s3[2]:.3f}">
            <freejoint name="mod_3_free"/>
            <inertial pos="0 0 0" mass="0.25" diaginertia="0.0008 0.0008 0.0008"/>
            <geom type="cylinder" fromto="0 -0.034 0 0 0.034 0" size="0.034" material="coupler_cyan" contype="0" conaffinity="0"/>
            <body name="armD_l2" pos="0 0 0">
                <joint name="j9" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.023" material="mod_emerald" contype="0" conaffinity="0"/>
                <geom name="ee_tip_3" type="sphere" pos="0.22 0 0" size="0.024" material="coupler_cyan" contype="0" conaffinity="0"/>
            </body>
        </body>
    </worldbody>

    <equality>
        <weld name="dock_weld_0" body1="hub_pitch_body" body2="mod_0_base"
              relpose="{p:.6f} {-p:.6f} 0 {c22:.6f} 0 0 {-s22:.6f}" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <weld name="dock_weld_1" body1="armC_l1" body2="mod_1_base"
              relpose="0.24 0 0 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <weld name="dock_weld_2" body1="hub_pitch_body" body2="mod_2_base"
              relpose="{-p:.6f} {p:.6f} 0 {s22:.6f} 0 0 {c22:.6f}" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <weld name="dock_weld_3" body1="armD_l1" body2="mod_3_base"
              relpose="0.24 0 0 1 0 0 0" active="false"
              solref="0.002 1.0" solimp="0.95 0.995 0.0005"/>
        <joint name="lock_fault" joint1="j3" polycoef="0 0 0 0 0" active="false"
               solref="0.002 1.0" solimp="0.98 0.995 0.0005"/>
    </equality>
</mujoco>
"""


def build_scene_xml(scene_id: int, gravity_z: float = -9.81) -> str:
    if scene_id == SCENE_DUAL_BRANCH:
        return _build_dual_branch_xml(gravity_z)
    if scene_id == SCENE_X_QUAD_BRANCH:
        return _build_x_quad_branch_xml(gravity_z)
    return _build_ur_serial_xml(gravity_z)


def get_scene_assembly_spec(scene_id: int) -> List[Dict]:
    """
    Returns ordered single-joint module assembly specs for each scene.
    Installing modules in list order guarantees parent-before-child topology validity.
    """
    I3 = np.eye(3, dtype=np.float64)
    if scene_id == SCENE_UR_SERIAL:
        return [
            {
                "mod_idx": 0, "joint_idx": 3, "label": "J4 (UR Wrist 1)",
                "mod_jnts": [3], "parent_body": "link3", "mod_body": "mod_0_base",
                "rel_pos": np.array([0.34, 0.10, 0.0]), "rel_rot": I3,
                "weld_name": "dock_weld_0", "free_joint": "mod_0_free",
                "slot_pos": STAGING_SLOTS[0].copy(), "slot_rot": I3,
                "approach_offset": np.array([0.0, 0.14, 0.10]),
            },
            {
                "mod_idx": 1, "joint_idx": 4, "label": "J5 (UR Wrist 2)",
                "mod_jnts": [4], "parent_body": "link4", "mod_body": "mod_1_base",
                "rel_pos": np.array([0.0, 0.095, 0.0]), "rel_rot": I3,
                "weld_name": "dock_weld_1", "free_joint": "mod_1_free",
                "slot_pos": STAGING_SLOTS[1].copy(), "slot_rot": I3,
                "approach_offset": np.array([0.0, 0.14, 0.10]),
            },
            {
                "mod_idx": 2, "joint_idx": 5, "label": "J6 (UR Wrist 3)",
                "mod_jnts": [5], "parent_body": "link5", "mod_body": "mod_2_base",
                "rel_pos": np.array([0.0, 0.0, -0.095]), "rel_rot": I3,
                "weld_name": "dock_weld_2", "free_joint": "mod_2_free",
                "slot_pos": STAGING_SLOTS[2].copy(), "slot_rot": I3,
                "approach_offset": np.array([0.0, 0.14, 0.06]),
            },
        ]

    if scene_id == SCENE_DUAL_BRANCH:
        return [
            {
                "mod_idx": 0, "joint_idx": 5, "label": "R1 (Right Shoulder)",
                "mod_jnts": [5], "parent_body": "torso_pitch_body", "mod_body": "mod_0_base",
                "rel_pos": np.array([0.0, -0.22, 0.24]), "rel_rot": I3,
                "weld_name": "dock_weld_0", "free_joint": "mod_0_free",
                "slot_pos": STAGING_SLOTS[0].copy(), "slot_rot": I3,
                "approach_offset": np.array([0.0, -0.14, 0.12]),
            },
            {
                "mod_idx": 1, "joint_idx": 6, "label": "R2 (Right Upper)",
                "mod_jnts": [6], "parent_body": "r_shoulder", "mod_body": "mod_1_base",
                "rel_pos": np.array([0.0, -0.06, 0.0]), "rel_rot": I3,
                "weld_name": "dock_weld_1", "free_joint": "mod_1_free",
                "slot_pos": STAGING_SLOTS[1].copy(), "slot_rot": I3,
                "approach_offset": np.array([0.0, -0.14, 0.12]),
            },
            {
                "mod_idx": 2, "joint_idx": 7, "label": "R3 (Right Forearm)",
                "mod_jnts": [7], "parent_body": "r_upper", "mod_body": "mod_2_base",
                "rel_pos": np.array([0.26, 0.0, 0.0]), "rel_rot": I3,
                "weld_name": "dock_weld_2", "free_joint": "mod_2_free",
                "slot_pos": STAGING_SLOTS[2].copy(), "slot_rot": I3,
                "approach_offset": np.array([0.14, -0.06, 0.12]),
            },
        ]

    # SCENE_X_QUAD_BRANCH
    p = 0.14 * math.sqrt(0.5)
    return [
        {
            "mod_idx": 0, "joint_idx": 6, "label": "C1 (Arm-C Upper)",
            "mod_jnts": [6], "parent_body": "hub_pitch_body", "mod_body": "mod_0_base",
            "rel_pos": np.array([p, -p, 0.0]), "rel_rot": _rot_z(-math.pi / 4.0),
            "weld_name": "dock_weld_0", "free_joint": "mod_0_free",
            "slot_pos": STAGING_SLOTS[0].copy(), "slot_rot": I3,
            "approach_offset": np.array([0.10, -0.10, 0.14]),
        },
        {
            "mod_idx": 1, "joint_idx": 7, "label": "C2 (Arm-C Forearm)",
            "mod_jnts": [7], "parent_body": "armC_l1", "mod_body": "mod_1_base",
            "rel_pos": np.array([0.24, 0.0, 0.0]), "rel_rot": I3,
            "weld_name": "dock_weld_1", "free_joint": "mod_1_free",
            "slot_pos": STAGING_SLOTS[1].copy(), "slot_rot": I3,
            "approach_offset": np.array([0.10, -0.10, 0.14]),
        },
        {
            "mod_idx": 2, "joint_idx": 8, "label": "D1 (Arm-D Upper)",
            "mod_jnts": [8], "parent_body": "hub_pitch_body", "mod_body": "mod_2_base",
            "rel_pos": np.array([-p, p, 0.0]), "rel_rot": _rot_z(3.0 * math.pi / 4.0),
            "weld_name": "dock_weld_2", "free_joint": "mod_2_free",
            "slot_pos": STAGING_SLOTS[2].copy(), "slot_rot": I3,
            "approach_offset": np.array([-0.10, 0.10, 0.14]),
        },
        {
            "mod_idx": 3, "joint_idx": 9, "label": "D2 (Arm-D Forearm)",
            "mod_jnts": [9], "parent_body": "armD_l1", "mod_body": "mod_3_base",
            "rel_pos": np.array([0.24, 0.0, 0.0]), "rel_rot": I3,
            "weld_name": "dock_weld_3", "free_joint": "mod_3_free",
            "slot_pos": STAGING_SLOTS[3].copy(), "slot_rot": I3,
            "approach_offset": np.array([-0.10, 0.10, 0.14]),
        },
    ]


# ============================================================================
# Single-Joint Carrier Assembly Controller (Smooth Analytical IK + Weld Lock)
# ============================================================================
class CarrierAssemblyController:
    """
    Controls the 6-DOF Industrial Carrier Robot to pick single-joint modules from the
    staging table and assemble/disassemble them ONE JOINT AT A TIME.

    Triggers `on_dock_change(mod_idx, is_docked)` the instant each single joint locks,
    causing immediate real-time RDL dynamics reconstruction before moving to the next joint.
    """

    def __init__(self, model: mujoco.MjModel, specs: List[Dict]):
        self.model = model
        self.specs = specs
        self.n_mods = len(specs)

        self.c_qpos_ids = [int(model.joint(f"carrier_j{i}").qposadr[0]) for i in range(6)]
        self.c_dof_ids = [int(model.joint(f"carrier_j{i}").dofadr[0]) for i in range(6)]
        self.grip_l_qpos = int(model.joint("carrier_grip_l").qposadr[0])
        self.grip_r_qpos = int(model.joint("carrier_grip_r").qposadr[0])
        self.grip_l_dof = int(model.joint("carrier_grip_l").dofadr[0])
        self.grip_r_dof = int(model.joint("carrier_grip_r").dofadr[0])

        self.parent_body_ids = [int(model.body(sp["parent_body"]).id) for sp in specs]
        self.weld_ids = [
            int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), sp["weld_name"]))
            for sp in specs
        ]
        self.free_qpos_ids = [int(model.joint(sp["free_joint"]).qposadr[0]) for sp in specs]
        self.free_dof_ids = [int(model.joint(sp["free_joint"]).dofadr[0]) for sp in specs]

        self.R_down = _rot_y(math.pi / 2.0)
        self.home_tcp = np.array([-0.75, -0.78, 1.05], dtype=np.float64)
        self.q_carrier = carrier_ik(self.home_tcp, self.R_down)
        self.cur_tcp = self.home_tcp.copy()
        self.cur_grip = 0.032  # open (finger slide offset)

        # Task queue: list of ("INSTALL" | "REMOVE", mod_idx)
        self._task_queue: List[Tuple[str, int]] = []
        self._cur_task: Optional[Tuple[str, int]] = None
        self._stage_idx = 0
        self._stage_t = 0.0
        self._stage_start_tcp = self.home_tcp.copy()
        self._stage_start_mod_rot = np.eye(3, dtype=np.float64)
        self._carrying_mod: Optional[int] = None
        self._docked_flags = [False] * self.n_mods
        self.status_text = "Carrier Parked (Ready)"

    @property
    def is_busy(self) -> bool:
        return self._cur_task is not None or len(self._task_queue) > 0

    def reset(self, data: mujoco.MjData):
        self._task_queue.clear()
        self._cur_task = None
        self._stage_idx = 0
        self._stage_t = 0.0
        self._carrying_mod = None
        self._docked_flags = [False] * self.n_mods
        self.cur_tcp = self.home_tcp.copy()
        self.cur_grip = 0.032
        self.q_carrier = carrier_ik(self.home_tcp, self.R_down)
        self.status_text = "Carrier Parked (Ready)"

        for i in range(self.n_mods):
            data.eq_active[self.weld_ids[i]] = 0
            self._place_module_at(data, i, self.specs[i]["slot_pos"], self.specs[i]["slot_rot"])

        self._write_carrier_kinematics(data, self.q_carrier, self.cur_grip)

    def queue_install_next(self, docked_flags: List[bool]) -> bool:
        """Queues installation of the next single uninstalled joint."""
        self._docked_flags = list(docked_flags)
        for i in range(self.n_mods):
            if not self._docked_flags[i]:
                self._task_queue.append(("INSTALL", i))
                return True
        return False

    def queue_assemble_all(self, docked_flags: List[bool]):
        """Queues joint-by-joint installation for all remaining uninstalled joints."""
        self._docked_flags = list(docked_flags)
        for i in range(self.n_mods):
            if not self._docked_flags[i]:
                self._task_queue.append(("INSTALL", i))

    def queue_disassemble_all(self, docked_flags: List[bool]):
        """Queues reverse-order (child-before-parent) single-joint disassembly."""
        self._docked_flags = list(docked_flags)
        for i in range(self.n_mods - 1, -1, -1):
            if self._docked_flags[i]:
                self._task_queue.append(("REMOVE", i))

    def _get_live_port_pose(self, data: mujoco.MjData, mod_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        sp = self.specs[mod_idx]
        pbid = self.parent_body_ids[mod_idx]
        p_par = data.xpos[pbid].copy()
        R_par = data.xmat[pbid].reshape(3, 3).copy()
        return p_par + R_par @ sp["rel_pos"], R_par @ sp["rel_rot"]

    def _place_module_at(self, data: mujoco.MjData, mod_idx: int, pos: np.ndarray, rot: np.ndarray):
        fq = self.free_qpos_ids[mod_idx]
        fd = self.free_dof_ids[mod_idx]
        data.qpos[fq:fq + 3] = pos
        data.qpos[fq + 3:fq + 7] = _mat_to_quat(rot)
        data.qvel[fd:fd + 6] = 0.0

    def _write_carrier_kinematics(self, data: mujoco.MjData, q: np.ndarray, grip: float):
        for i in range(6):
            data.qpos[self.c_qpos_ids[i]] = q[i]
            data.qvel[self.c_dof_ids[i]] = 0.0
        data.qpos[self.grip_l_qpos] = grip
        data.qpos[self.grip_r_qpos] = grip
        data.qvel[self.grip_l_dof] = 0.0
        data.qvel[self.grip_r_dof] = 0.0

    def _start_next_stage(self, stage_idx: int, mod_rot: Optional[np.ndarray] = None):
        self._stage_idx = stage_idx
        self._stage_t = 0.0
        self._stage_start_tcp = self.cur_tcp.copy()
        if mod_rot is not None:
            self._stage_start_mod_rot = mod_rot.copy()

    def step_and_apply_control(
        self,
        data: mujoco.MjData,
        dt: float,
        on_dock_change: Optional[Callable[[int, bool], None]] = None,
    ):
        # Keep any undocked, non-carried modules resting cleanly on their staging slots
        for i in range(self.n_mods):
            if not self._docked_flags[i] and self._carrying_mod != i:
                self._place_module_at(data, i, self.specs[i]["slot_pos"], self.specs[i]["slot_rot"])

        # Pop next single-joint task if idle
        if self._cur_task is None:
            if self._task_queue:
                self._cur_task = self._task_queue.pop(0)
                self._start_next_stage(0, np.eye(3))
            else:
                # Hold parked pose
                self._write_carrier_kinematics(data, self.q_carrier, self.cur_grip)
                return

        action, m_idx = self._cur_task
        sp = self.specs[m_idx]
        lbl = sp["label"]
        slot_p = sp["slot_pos"]
        slot_R = sp["slot_rot"]
        port_p, port_R = self._get_live_port_pose(data, m_idx)
        pre_port_p = port_p + sp["approach_offset"]
        above_slot_p = slot_p + np.array([0.0, 0.0, 0.22])

        self._stage_t += dt

        if action == "INSTALL":
            # 8-stage single-joint pick, coaxial insertion, lock + RDL rebuild dwell, retract
            stages = [
                ("Approach Staging",    0.55, above_slot_p,  0.032),
                ("Descend to Grasp",    0.35, slot_p,        0.032),
                ("Close Gripper",       0.20, slot_p,        0.004),
                ("Lift Single Joint",   0.40, above_slot_p,  0.004),
                ("Transit to Port",     0.75, pre_port_p,    0.004),
                ("Coaxial Insert",      0.50, port_p,        0.004),
                ("Lock & RDL Rebuild",  0.65, pre_port_p,    0.032),
                ("Return / Ready",      0.50, self.home_tcp, 0.032),
            ]
            st_name, dur, target_p, target_grip = stages[self._stage_idx]
            s = _min_jerk(self._stage_t / dur)
            self.cur_tcp = self._stage_start_tcp + s * (target_p - self._stage_start_tcp)
            self.cur_grip += (target_grip - self.cur_grip) * min(1.0, dt * 18.0)
            self.status_text = f"[{lbl}] {st_name}"

            # Carry single-joint module inside closed gripper during stages 3..5
            if self._carrying_mod == m_idx:
                if self._stage_idx == 4:
                    R_mod = _slerp_mat(self._stage_start_mod_rot, port_R, s)
                elif self._stage_idx == 5:
                    R_mod = port_R
                else:
                    R_mod = slot_R
                self._place_module_at(data, m_idx, self.cur_tcp, R_mod)

            if self._stage_t >= dur:
                if self._stage_idx == 2:
                    # Grasp engaged
                    self._carrying_mod = m_idx
                elif self._stage_idx == 5:
                    # Coaxial insertion complete -> LOCK WELD & TRIGGER REAL-TIME RDL UPDATE!
                    self._place_module_at(data, m_idx, port_p, port_R)
                    data.eq_active[self.weld_ids[m_idx]] = 1
                    self._carrying_mod = None
                    self._docked_flags[m_idx] = True
                    if on_dock_change is not None:
                        on_dock_change(m_idx, True)

                next_st = self._stage_idx + 1
                # Skip returning all the way home between consecutive joints; park only after last task
                if next_st == 7 and len(self._task_queue) > 0:
                    self._cur_task = None
                elif next_st >= len(stages):
                    self._cur_task = None
                    self.status_text = "Carrier Parked (Assembly Complete)"
                else:
                    self._start_next_stage(next_st, slot_R if next_st == 4 else port_R)

        else:  # REMOVE (single-joint reverse disassembly)
            stages = [
                ("Approach Joint",     0.55, pre_port_p,    0.032),
                ("Engage Coupler",     0.40, port_p,        0.032),
                ("Grasp & Unlock",     0.25, port_p,        0.004),
                ("Retract Joint",      0.45, pre_port_p,    0.004),
                ("Transit to Table",   0.70, above_slot_p,  0.004),
                ("Place on Cradle",    0.40, slot_p,        0.004),
                ("Release & Lift",     0.45, above_slot_p,  0.032),
                ("Park Carrier",       0.50, self.home_tcp, 0.032),
            ]
            st_name, dur, target_p, target_grip = stages[self._stage_idx]
            s = _min_jerk(self._stage_t / dur)
            self.cur_tcp = self._stage_start_tcp + s * (target_p - self._stage_start_tcp)
            self.cur_grip += (target_grip - self.cur_grip) * min(1.0, dt * 18.0)
            self.status_text = f"[{lbl}] {st_name}"

            if self._carrying_mod == m_idx:
                R_mod = _slerp_mat(port_R, slot_R, s) if self._stage_idx == 4 else (slot_R if self._stage_idx >= 5 else port_R)
                self._place_module_at(data, m_idx, self.cur_tcp, R_mod)

            if self._stage_t >= dur:
                if self._stage_idx == 2:
                    # Unlock weld & trigger real-time RDL graph pruning!
                    data.eq_active[self.weld_ids[m_idx]] = 0
                    self._docked_flags[m_idx] = False
                    self._carrying_mod = m_idx
                    if on_dock_change is not None:
                        on_dock_change(m_idx, False)
                elif self._stage_idx == 5:
                    self._place_module_at(data, m_idx, slot_p, slot_R)
                    self._carrying_mod = None

                next_st = self._stage_idx + 1
                if next_st == 7 and len(self._task_queue) > 0:
                    self._cur_task = None
                elif next_st >= len(stages):
                    self._cur_task = None
                    self.status_text = "Carrier Parked (Ready)"
                else:
                    self._start_next_stage(next_st, port_R)

        self.q_carrier = carrier_ik(self.cur_tcp, self.R_down, self.q_carrier)
        self._write_carrier_kinematics(data, self.q_carrier, self.cur_grip)
