#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scene_builder.py
Modular MuJoCo MJCF 3D Scene Builder for RDL Dynamic Topology Reconstruction.

Features:
  - Studio/workshop lighting, soft 2048x2048 shadows, brushed industrial materials
  - High-detail multi-part STL CAD meshes loaded from `topo_assets/meshes/`
  - 3 selectable target modular robots (100% inertially & kinematically aligned with C++ RDL):
      0. UR-Style 6-DOF Arm (3 -> 6 DOF)
      1. Dual-Branch Y-Tree Robot (5 -> 8 DOF)
      2. X-Shape 4-Branch Robot (6 -> 8 -> 10 DOF)
  - Heavy-duty 6-DOF industrial assembly manipulator ("Carrier Arm") with articulated
    2-finger parallel servo gripper that picks dockable modules from an industrial
    parts staging table and performs coaxial assembly/disassembly.
"""

import math
from typing import Dict, List, Tuple

import numpy as np

SCENE_UR_SERIAL = 0
SCENE_DUAL_BRANCH = 1
SCENE_X_QUAD_BRANCH = 2

SCENE_DISPLAY_NAMES = [
    "UR-Style 6-DOF Arm (3+3 Carrier-Assembled)",
    "Dual-Branch Y-Tree (Torso + L/R Arms, 5->8 DOF)",
    "X-Shape 4-Branch Robot (Hub + 4 Limbs, 6->8->10 DOF)",
]

# Workcell layout (meters, world frame)
CARRIER_BASE_POS = np.array([-0.85, 0.42, 0.0], dtype=np.float64)
TABLE_CENTER_POS = np.array([-0.82, -0.82, 0.0], dtype=np.float64)
TABLE_TOP_Z = 0.46

# Carrier TCP offset in carrier_ee local frame
CARRIER_TCP_LOCAL = np.array([0.22, 0.0, 0.0], dtype=np.float64)


def _rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Converts a 3x3 proper rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def _rz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _fmt_pose7(pos: np.ndarray, quat: np.ndarray) -> str:
    return (
        f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} "
        f"{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}"
    )


def _compute_grasp_relpose(p_grasp_in_mod: np.ndarray, R_ee_in_mod: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes MuJoCo weld relpose (body2=mod_base in body1=carrier_ee frame)
    given grasp TCP position & orientation expressed in mod_base frame.
    """
    R_ee_to_mod = R_ee_in_mod.T
    p_mod_in_ee = CARRIER_TCP_LOCAL - R_ee_to_mod @ p_grasp_in_mod
    q_ee_to_mod = _rot_to_quat_wxyz(R_ee_to_mod)
    return p_mod_in_ee, q_ee_to_mod


def get_scene_assembly_spec(scene_id: int) -> List[Dict]:
    """
    Returns exact geometric & assembly specifications for each dockable module in the scene.
    Used by both `scene_builder.py` (MJCF welds & staging cradles) and `carrier_controller.py`.
    """
    tx, ty, _ = TABLE_CENTER_POS

    if scene_id == SCENE_UR_SERIAL:
        # Link 4 runs along +Y (0 -> 0.095); grasp centered at (0, 0.048, 0) from above (-Z), fingers clamp across ±X
        p_grasp = np.array([0.0, 0.048, 0.0], dtype=np.float64)
        R_ee_in_mod = np.array([
            [0.0,  1.0,  0.0],
            [0.0,  0.0, -1.0],
            [-1.0, 0.0,  0.0],
        ], dtype=np.float64)
        p_rel_ee, q_rel_ee = _compute_grasp_relpose(p_grasp, R_ee_in_mod)

        rack_pos = np.array([tx, ty - 0.04, 0.615], dtype=np.float64)
        rack_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        dock_pos = np.array([0.54, 0.12, 0.506410], dtype=np.float64)
        dock_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return [{
            "mod_idx": 0,
            "name": "UR 3-DOF Wrist",
            "mod_body": "mod_0_base",
            "free_joint": "mod_0_free",
            "parent_body": "link3",
            "dock_rel_pos": np.array([0.34, 0.10, 0.0], dtype=np.float64),
            "dock_rel_rot": np.eye(3, dtype=np.float64),
            "dock_world_pos": dock_pos,
            "dock_world_rot": np.eye(3, dtype=np.float64),
            "dock_world_quat": dock_quat,
            "rack_world_pos": rack_pos,
            "rack_world_rot": np.eye(3, dtype=np.float64),
            "rack_world_quat": rack_quat,
            "cradle_local_xy": np.array([0.0, 0.008], dtype=np.float64),
            "cradle_yaw": 0.5 * math.pi,
            "cradle_z_offset": 0.045,
            "p_grasp_in_mod": p_grasp,
            "R_ee_in_mod": R_ee_in_mod,
            "grasp_rel_pos": p_rel_ee,
            "grasp_rel_quat": q_rel_ee,
            # Coaxial insertion along -Y onto link3's +Y wrist coupler
            "pre_dock_offset_world": np.array([0.0, 0.13, 0.02], dtype=np.float64),
            "finger_close_q": 0.036,
            "finger_open_q": 0.072,
            "dock_weld": "dock_weld_0",
            "grasp_weld": "carrier_grasp_weld_0",
            "rack_weld": "rack_hold_weld_0",
            "mod_jnts": [3, 4, 5],
            "topo_flag_bit": 0,
        }]

    if scene_id == SCENE_DUAL_BRANCH:
        # r_upper runs along +X at y=-0.06; grasp centered at (0.13, -0.06, 0) from above (-Z), fingers clamp across ±Y
        p_grasp = np.array([0.13, -0.06, 0.0], dtype=np.float64)
        R_ee_in_mod = np.array([
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ], dtype=np.float64)
        p_rel_ee, q_rel_ee = _compute_grasp_relpose(p_grasp, R_ee_in_mod)

        rack_pos = np.array([tx - 0.19, ty + 0.06, 0.555], dtype=np.float64)
        rack_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        dock_pos = np.array([0.0, -0.22, 0.62], dtype=np.float64)
        dock_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return [{
            "mod_idx": 0,
            "name": "Right 3-DOF Arm",
            "mod_body": "mod_0_base",
            "free_joint": "mod_0_free",
            "parent_body": "torso_pitch_body",
            "dock_rel_pos": np.array([0.0, -0.22, 0.24], dtype=np.float64),
            "dock_rel_rot": np.eye(3, dtype=np.float64),
            "dock_world_pos": dock_pos,
            "dock_world_rot": np.eye(3, dtype=np.float64),
            "dock_world_quat": dock_quat,
            "rack_world_pos": rack_pos,
            "rack_world_rot": np.eye(3, dtype=np.float64),
            "rack_world_quat": rack_quat,
            "cradle_local_xy": np.array([-0.06, 0.0], dtype=np.float64),
            "cradle_yaw": 0.0,
            "cradle_z_offset": 0.0,
            "p_grasp_in_mod": p_grasp,
            "R_ee_in_mod": R_ee_in_mod,
            "grasp_rel_pos": p_rel_ee,
            "grasp_rel_quat": q_rel_ee,
            # Coaxial insertion along +Y into torso right shoulder socket
            "pre_dock_offset_world": np.array([0.0, -0.14, 0.02], dtype=np.float64),
            "finger_close_q": 0.034,
            "finger_open_q": 0.072,
            "dock_weld": "dock_weld_0",
            "grasp_weld": "carrier_grasp_weld_0",
            "rack_weld": "rack_hold_weld_0",
            "mod_jnts": [5, 6, 7],
            "topo_flag_bit": 0,
        }]

    # SCENE_X_QUAD_BRANCH: 2 Dockable Diagonal Limbs (Branch C at -45 deg, Branch D at +135 deg)
    r = 0.14
    p = r * math.sqrt(0.5)
    c22 = math.cos(math.pi / 8.0)
    s22 = math.sin(math.pi / 8.0)

    p_grasp = np.array([0.13, 0.0, 0.0], dtype=np.float64)
    R_ee_in_mod = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ], dtype=np.float64)
    p_rel_ee, q_rel_ee = _compute_grasp_relpose(p_grasp, R_ee_in_mod)

    rot_c = _rz(-math.pi / 4.0)
    rot_d = _rz(3.0 * math.pi / 4.0)
    quat_c = np.array([c22, 0.0, 0.0, -s22], dtype=np.float64)
    quat_d = np.array([s22, 0.0, 0.0, c22], dtype=np.float64)

    return [
        {
            "mod_idx": 0,
            "name": "Branch C (-45°)",
            "mod_body": "mod_0_base",
            "free_joint": "mod_0_free",
            "parent_body": "hub_pitch_body",
            "dock_rel_pos": np.array([p, -p, 0.0], dtype=np.float64),
            "dock_rel_rot": rot_c,
            "dock_world_pos": np.array([p, -p, 0.42], dtype=np.float64),
            "dock_world_rot": rot_c,
            "dock_world_quat": quat_c,
            "rack_world_pos": np.array([tx - 0.19, ty + 0.11, 0.555], dtype=np.float64),
            "rack_world_rot": np.eye(3, dtype=np.float64),
            "rack_world_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            "cradle_local_xy": np.array([-0.06, 0.11], dtype=np.float64),
            "cradle_yaw": 0.0,
            "cradle_z_offset": 0.0,
            "p_grasp_in_mod": p_grasp,
            "R_ee_in_mod": R_ee_in_mod,
            "grasp_rel_pos": p_rel_ee,
            "grasp_rel_quat": q_rel_ee,
            # Coaxial radial insertion inward along -45° radial vector
            "pre_dock_offset_world": rot_c @ np.array([0.14, 0.0, 0.02], dtype=np.float64),
            "finger_close_q": 0.032,
            "finger_open_q": 0.072,
            "dock_weld": "dock_weld_0",
            "grasp_weld": "carrier_grasp_weld_0",
            "rack_weld": "rack_hold_weld_0",
            "mod_jnts": [6, 7],
            "topo_flag_bit": 0,
        },
        {
            "mod_idx": 1,
            "name": "Branch D (+135°)",
            "mod_body": "mod_1_base",
            "free_joint": "mod_1_free",
            "parent_body": "hub_pitch_body",
            "dock_rel_pos": np.array([-p, p, 0.0], dtype=np.float64),
            "dock_rel_rot": rot_d,
            "dock_world_pos": np.array([-p, p, 0.42], dtype=np.float64),
            "dock_world_rot": rot_d,
            "dock_world_quat": quat_d,
            "rack_world_pos": np.array([tx - 0.19, ty - 0.11, 0.555], dtype=np.float64),
            "rack_world_rot": np.eye(3, dtype=np.float64),
            "rack_world_quat": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            "cradle_local_xy": np.array([-0.06, -0.11], dtype=np.float64),
            "cradle_yaw": 0.0,
            "cradle_z_offset": 0.0,
            "p_grasp_in_mod": p_grasp,
            "R_ee_in_mod": R_ee_in_mod,
            "grasp_rel_pos": p_rel_ee,
            "grasp_rel_quat": q_rel_ee,
            # Coaxial radial insertion inward along +135° radial vector
            "pre_dock_offset_world": rot_d @ np.array([0.14, 0.0, 0.02], dtype=np.float64),
            "finger_close_q": 0.032,
            "finger_open_q": 0.072,
            "dock_weld": "dock_weld_1",
            "grasp_weld": "carrier_grasp_weld_1",
            "rack_weld": "rack_hold_weld_1",
            "mod_jnts": [8, 9],
            "topo_flag_bit": 5,
        },
    ]


# ============================================================================
# Shared Visual / Material / Mesh Asset Block
# ============================================================================
def _common_visual_and_assets() -> str:
    mesh_names = [
        # Large heavy-duty carrier robot
        "carrier_base_body", "carrier_base_trim",
        "carrier_turret_body", "carrier_turret_trim",
        "carrier_upper_body", "carrier_upper_trim",
        "carrier_elbow_body", "carrier_elbow_trim",
        "carrier_forearm_body", "carrier_forearm_trim",
        "carrier_wrist_body",
        "carrier_gripper_body", "carrier_gripper_rails",
        "carrier_finger_l", "carrier_finger_r",
        "carrier_pad_l", "carrier_pad_r",
        # Shared hardware
        "target_pedestal_base", "target_pedestal_short", "target_pedestal_tall",
        "coupler_ring", "coupler_core",
        "payload_canister", "payload_band",
        "staging_table_frame", "staging_table_top", "staging_cradle",
        # Scene 0 UR
        "ur_l1_housing", "ur_l1_cap", "ur_l1_seal",
        "ur_l2_housing", "ur_l2_cap", "ur_l2_seal",
        "ur_l3_housing", "ur_l3_cap", "ur_l3_seal",
        "ur_l4_housing", "ur_l4_cap", "ur_l4_seal",
        "ur_l5_housing", "ur_l5_cap", "ur_l5_seal",
        "ur_l6_housing", "ur_l6_trim",
        # Scene 1 Dual-Branch
        "torso_yaw_housing", "torso_yaw_trim",
        "torso_chassis", "torso_yoke", "torso_trim",
        "branch_sh_housing", "branch_sh_cap", "branch_sh_seal",
        "branch_upper_26", "branch_upper_26_trim",
        "branch_forearm_24", "branch_forearm_24_cap", "branch_forearm_24_trim",
        # Scene 2 X-Shape
        "xhub_chassis", "xhub_trim",
        "xbranch_upper_24", "xbranch_upper_24_cap", "xbranch_upper_24_trim",
        "xbranch_forearm_22", "xbranch_forearm_22_cap", "xbranch_forearm_22_trim",
    ]
    mesh_tags = "\n        ".join(f'<mesh name="{m}" file="{m}.stl"/>' for m in mesh_names)

    return f"""
    <visual>
        <global offwidth="1280" offheight="800"/>
        <headlight ambient="0.22 0.23 0.25" diffuse="0.38 0.39 0.42" specular="0.24 0.25 0.28"/>
        <rgba haze="0.88 0.91 0.95 1"/>
        <quality shadowsize="2048" offsamples="4"/>
        <map znear="0.02" zfar="30" shadowclip="3.0"/>
    </visual>
    <asset>
        <texture name="studio_sky" type="skybox" builtin="gradient"
                 rgb1="0.82 0.86 0.92" rgb2="0.93 0.95 0.98" width="128" height="128"/>
        <texture name="shop_floor_tex" type="2d" builtin="checker" width="512" height="512"
                 rgb1="0.72 0.75 0.79" rgb2="0.79 0.82 0.86" mark="edge" markrgb="0.62 0.65 0.70"/>
        <material name="shop_floor_mat" texture="shop_floor_tex" texrepeat="12 12"
                  texuniform="true" reflectance="0.06" specular="0.16" shininess="0.30"/>

        <!-- Heavy Industrial Carrier Robot Materials (KUKA/ABB Industrial Amber-Orange & Cast Gunmetal) -->
        <material name="carrier_orange" rgba="0.88 0.38 0.05 1" specular="0.65" shininess="0.65" reflectance="0.05"/>
        <material name="carrier_gunmetal" rgba="0.16 0.18 0.21 1" specular="0.50" shininess="0.55" reflectance="0.05"/>
        <material name="carrier_steel" rgba="0.62 0.66 0.72 1" specular="0.82" shininess="0.78" reflectance="0.12"/>
        <material name="carrier_rubber" rgba="0.09 0.10 0.12 1" specular="0.15" shininess="0.20"/>

        <!-- Target Modular Robot Materials (Satin Brushed Aluminum, Titanium, Anodized Accent Caps) -->
        <material name="base_cast" rgba="0.20 0.23 0.28 1" specular="0.45" shininess="0.50"/>
        <material name="brushed_alu" rgba="0.66 0.70 0.75 1" specular="0.82" shininess="0.76" reflectance="0.12"/>
        <material name="titanium_gray" rgba="0.48 0.52 0.58 1" specular="0.72" shininess="0.68" reflectance="0.09"/>
        <material name="elastomer_dark" rgba="0.11 0.12 0.14 1" specular="0.18" shininess="0.25"/>
        <material name="ur_blue_cap" rgba="0.13 0.48 0.78 1" specular="0.70" shininess="0.72"/>
        <material name="arm_cobalt" rgba="0.14 0.42 0.72 1" specular="0.72" shininess="0.68" reflectance="0.08"/>
        <material name="coupler_cyan" rgba="0.05 0.72 0.80 1" specular="0.80" shininess="0.78"/>
        <material name="mod_gold" rgba="0.86 0.55 0.14 1" specular="0.75" shininess="0.72" reflectance="0.10"/>
        <material name="mod_emerald" rgba="0.10 0.64 0.44 1" specular="0.72" shininess="0.70" reflectance="0.08"/>
        <material name="mod_purple" rgba="0.46 0.32 0.78 1" specular="0.72" shininess="0.70" reflectance="0.08"/>

        <!-- Staging Workstation & Safety Markings -->
        <material name="table_frame_mat" rgba="0.24 0.27 0.32 1" specular="0.45" shininess="0.50"/>
        <material name="table_top_mat" rgba="0.54 0.58 0.64 1" specular="0.65" shininess="0.60" reflectance="0.08"/>
        <material name="cradle_mat" rgba="0.16 0.20 0.25 1" specular="0.40" shininess="0.45"/>
        <material name="safety_yellow" rgba="0.88 0.68 0.08 0.58" specular="0.22" shininess="0.25"/>

        {mesh_tags}
    </asset>
"""


def _studio_lights_and_floor() -> str:
    cx, cy, _ = CARRIER_BASE_POS
    return f"""
        <light name="key_light" pos="1.8 -2.2 3.6" dir="-0.45 0.55 -0.85"
               diffuse="0.70 0.69 0.67" specular="0.48 0.48 0.48" directional="true" castshadow="true"/>
        <light name="fill_light" pos="-2.4 -1.2 2.4" dir="0.75 0.35 -0.65"
               diffuse="0.26 0.29 0.36" specular="0.12 0.12 0.15" directional="true" castshadow="false"/>
        <light name="rim_light" pos="0.2 2.6 2.5" dir="-0.05 -0.80 -0.60"
               diffuse="0.22 0.24 0.28" specular="0.18 0.18 0.22" directional="true" castshadow="false"/>

        <geom name="ground" type="plane" size="8 8 0.05" material="shop_floor_mat"
              condim="3" friction="1.0 0.01 0.001"/>

        <!-- Subtle industrial workcell safety boundary zone around target & carrier -->
        <geom type="box" pos="0.0 0.0 0.001" size="0.55 0.55 0.001" rgba="0.22 0.28 0.36 0.10"
              contype="0" conaffinity="0"/>
        <geom type="box" pos="{cx:.3f} {cy:.3f} 0.001" size="0.42 0.42 0.001" material="safety_yellow"
              contype="0" conaffinity="0"/>
"""


# ============================================================================
# Large Heavy-Duty 6-DOF Industrial Carrier Robot + Parallel Servo Gripper
# ============================================================================
def _carrier_robot_xml() -> str:
    cx, cy, cz = CARRIER_BASE_POS
    return f"""
        <!-- Heavy-Duty 6-DOF Industrial Assembly Manipulator (Carrier Robot) -->
        <body name="carrier_base" pos="{cx:.4f} {cy:.4f} {cz:.4f}">
            <geom type="mesh" mesh="carrier_base_body" material="carrier_gunmetal" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="carrier_base_trim" material="carrier_steel" contype="0" conaffinity="0"/>

            <body name="carrier_turret" pos="0 0 0.42">
                <joint name="carrier_j1" type="hinge" axis="0 0 1" range="-3.14 3.14" armature="0.40" damping="12.0"/>
                <inertial pos="0.04 0 0.16" mass="24.0" diaginertia="0.65 0.65 0.55"/>
                <geom type="mesh" mesh="carrier_turret_body" material="carrier_orange" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="carrier_turret_trim" material="carrier_gunmetal" contype="0" conaffinity="0"/>

                <body name="carrier_upper" pos="0.18 0 0.26">
                    <joint name="carrier_j2" type="hinge" axis="0 1 0" range="-1.8 2.2" armature="0.45" damping="14.0"/>
                    <inertial pos="0 0 0.41" mass="22.0" diaginertia="1.35 1.35 0.25"/>
                    <geom type="mesh" mesh="carrier_upper_body" material="carrier_orange" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="carrier_upper_trim" material="carrier_gunmetal" contype="0" conaffinity="0"/>

                    <body name="carrier_elbow" pos="0 0 0.82">
                        <joint name="carrier_j3" type="hinge" axis="0 1 0" range="-2.4 2.4" armature="0.30" damping="10.0"/>
                        <inertial pos="0.08 0 0.08" mass="14.0" diaginertia="0.32 0.38 0.35"/>
                        <geom type="mesh" mesh="carrier_elbow_body" material="carrier_orange" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="carrier_elbow_trim" material="carrier_gunmetal" contype="0" conaffinity="0"/>

                        <body name="carrier_forearm" pos="0.34 0 0.10">
                            <joint name="carrier_j4" type="hinge" axis="1 0 0" range="-3.14 3.14" armature="0.15" damping="6.0"/>
                            <inertial pos="0.22 0 0" mass="9.5" diaginertia="0.08 0.24 0.24"/>
                            <geom type="mesh" mesh="carrier_forearm_body" material="carrier_orange" contype="0" conaffinity="0"/>
                            <geom type="mesh" mesh="carrier_forearm_trim" material="carrier_rubber" contype="0" conaffinity="0"/>

                            <body name="carrier_wrist_p" pos="0.44 0 0">
                                <joint name="carrier_j5" type="hinge" axis="0 1 0" range="-2.3 2.3" armature="0.10" damping="4.0"/>
                                <inertial pos="0.07 0 0" mass="4.0" diaginertia="0.025 0.035 0.035"/>
                                <geom type="mesh" mesh="carrier_wrist_body" material="carrier_gunmetal" contype="0" conaffinity="0"/>

                                <body name="carrier_ee" pos="0.14 0 0">
                                    <joint name="carrier_j6" type="hinge" axis="1 0 0" range="-3.14 3.14" armature="0.06" damping="2.5"/>
                                    <inertial pos="0.08 0 0" mass="2.8" diaginertia="0.015 0.018 0.018"/>
                                    <geom type="mesh" mesh="carrier_gripper_body" material="carrier_gunmetal" contype="0" conaffinity="0"/>
                                    <geom type="mesh" mesh="carrier_gripper_rails" material="carrier_steel" contype="0" conaffinity="0"/>
                                    <!-- Gripper status LED strip -->
                                    <geom name="carrier_status_led" type="box" pos="0.076 0 0.040" size="0.012 0.048 0.003"
                                          rgba="0.06 0.80 0.90 1" contype="0" conaffinity="0"/>
                                    <site name="carrier_tcp" pos="0.22 0 0" size="0.006" rgba="0 0 0 0"/>

                                    <!-- Articulated Parallel Servo Gripper Fingers -->
                                    <body name="carrier_finger_l" pos="0.126 0 0">
                                        <joint name="carrier_finger_l_jnt" type="slide" axis="0 1 0"
                                               range="0.020 0.082" limited="true" armature="0.02" damping="4.0"/>
                                        <inertial pos="0.05 0.01 0" mass="0.35" diaginertia="0.001 0.001 0.001"/>
                                        <geom type="mesh" mesh="carrier_finger_l" material="carrier_steel" contype="0" conaffinity="0"/>
                                        <geom type="mesh" mesh="carrier_pad_l" material="carrier_rubber" contype="0" conaffinity="0"/>
                                    </body>
                                    <body name="carrier_finger_r" pos="0.126 0 0">
                                        <joint name="carrier_finger_r_jnt" type="slide" axis="0 -1 0"
                                               range="0.020 0.082" limited="true" armature="0.02" damping="4.0"/>
                                        <inertial pos="0.05 -0.01 0" mass="0.35" diaginertia="0.001 0.001 0.001"/>
                                        <geom type="mesh" mesh="carrier_finger_r" material="carrier_steel" contype="0" conaffinity="0"/>
                                        <geom type="mesh" mesh="carrier_pad_r" material="carrier_rubber" contype="0" conaffinity="0"/>
                                    </body>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>
"""


def _staging_table_xml(specs: List[Dict]) -> str:
    tx, ty, tz = TABLE_CENTER_POS
    cradle_xml = []
    for sp in specs:
        cx, cy = sp["cradle_local_xy"]
        cz = TABLE_TOP_Z + sp.get("cradle_z_offset", 0.0)
        yaw = sp.get("cradle_yaw", 0.0)
        qz = _rot_to_quat_wxyz(_rz(yaw))
        cradle_xml.append(
            f'<geom type="mesh" mesh="staging_cradle" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
            f'quat="{qz[0]:.6f} {qz[1]:.6f} {qz[2]:.6f} {qz[3]:.6f}" '
            f'material="cradle_mat" contype="0" conaffinity="0"/>'
        )
        # Optional riser block under cradle if raised (e.g. UR wrist needs vertical clearance for link5)
        if sp.get("cradle_z_offset", 0.0) > 0.005:
            zh = sp["cradle_z_offset"]
            cradle_xml.append(
                f'<geom type="box" pos="{cx:.4f} {cy:.4f} {TABLE_TOP_Z + zh * 0.5:.4f}" '
                f'size="0.08 0.08 {zh * 0.5:.4f}" material="table_frame_mat" contype="0" conaffinity="0"/>'
            )

    cradles_str = "\n            ".join(cradle_xml)
    return f"""
        <!-- Industrial Extruded-Aluminum Parts Staging Workstation -->
        <body name="staging_table" pos="{tx:.4f} {ty:.4f} {tz:.4f}">
            <geom type="mesh" mesh="staging_table_frame" material="table_frame_mat" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="staging_table_top" material="table_top_mat" contype="0" conaffinity="0"/>
            {cradles_str}
        </body>
"""


def _carrier_and_rack_welds_xml(specs: List[Dict]) -> str:
    lines = []
    for sp in specs:
        # Grasp weld: carrier_ee -> mod_k_base (inactive until gripper closes on module)
        grasp_rp = _fmt_pose7(sp["grasp_rel_pos"], sp["grasp_rel_quat"])
        lines.append(
            f'<weld name="{sp["grasp_weld"]}" body1="carrier_ee" body2="{sp["mod_body"]}" '
            f'relpose="{grasp_rp}" active="false" '
            f'solref="0.0020 1.0" solimp="0.96 0.995 0.0005"/>'
        )
        # Rack cradle magnetic/fixture hold weld: staging_table -> mod_k_base (active at rest!)
        rack_rel_pos = sp["rack_world_pos"] - TABLE_CENTER_POS
        rack_rp = _fmt_pose7(rack_rel_pos, sp["rack_world_quat"])
        lines.append(
            f'<weld name="{sp["rack_weld"]}" body1="staging_table" body2="{sp["mod_body"]}" '
            f'relpose="{rack_rp}" active="true" '
            f'solref="0.0030 1.0" solimp="0.95 0.99 0.001"/>'
        )
    return "\n        ".join(lines)


# ============================================================================
# Scene 0: UR-Style 6-DOF Arm (3+3 Carrier-Assembled)
# ============================================================================
def build_ur_serial_mjcf_xml(gravity_z: float = -9.81) -> str:
    specs = get_scene_assembly_spec(SCENE_UR_SERIAL)
    sp0 = specs[0]
    m0_pos = sp0["rack_world_pos"]
    m0_quat = sp0["rack_world_quat"]

    return f"""
<mujoco model="rdl_ur_serial_6dof">
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="0.001" integrator="RK4" gravity="0 0 {gravity_z}"/>
    {_common_visual_and_assets()}
    <worldbody>
        {_studio_lights_and_floor()}
        {_carrier_robot_xml()}
        {_staging_table_xml(specs)}

        <!-- Target Robot: UR-Style 3-DOF Base Arm (Shoulder Pan Z -> Shoulder Lift Y -> Elbow Y) -->
        <body name="base_pedestal" pos="0 0 0">
            <geom type="mesh" mesh="target_pedestal_base" material="base_cast" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="target_pedestal_short" material="titanium_gray" contype="0" conaffinity="0"/>

            <body name="link1" pos="0 0 0.16">
                <joint name="j0" type="hinge" axis="0 0 1" armature="0.030" damping="0.15"/>
                <inertial pos="0 0 0" mass="3.5" diaginertia="0.018 0.018 0.022"/>
                <geom type="mesh" mesh="ur_l1_housing" material="brushed_alu" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="ur_l1_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="ur_l1_seal" material="elastomer_dark" contype="0" conaffinity="0"/>

                <body name="link2" pos="0 0.13 0">
                    <joint name="j1" type="hinge" axis="0 1 0" armature="0.035" damping="0.15"/>
                    <inertial pos="0.20 0 0" mass="4.2" diaginertia="0.015 0.065 0.065"/>
                    <geom type="mesh" mesh="ur_l2_housing" material="brushed_alu" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="ur_l2_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="ur_l2_seal" material="elastomer_dark" contype="0" conaffinity="0"/>

                    <body name="link3" pos="0.40 -0.11 0">
                        <joint name="j2" type="hinge" axis="0 1 0" armature="0.025" damping="0.12"/>
                        <inertial pos="0.17 0 0" mass="2.8" diaginertia="0.010 0.035 0.035"/>
                        <geom type="mesh" mesh="ur_l3_housing" material="brushed_alu" contype="0" conaffinity="0"/>
                        <geom name="fault_joint_geom" type="mesh" mesh="ur_l3_cap" rgba="0.15 0.52 0.80 1" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="ur_l3_seal" material="elastomer_dark" contype="0" conaffinity="0"/>

                        <!-- Active Quick-Change Wrist Docking Coupler (faces +Y at (0.34, 0.095, 0)) -->
                        <geom name="ur_coupler" type="mesh" mesh="coupler_ring" pos="0.34 0.092 0"
                              quat="0.707107 -0.707107 0 0" material="coupler_cyan" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="coupler_core" pos="0.34 0.092 0"
                              quat="0.707107 -0.707107 0 0" material="elastomer_dark" contype="0" conaffinity="0"/>

                        <!-- Payload on Base Arm Tip (when undocked) -->
                        <body name="payload_base" pos="0.34 0.10 0">
                            <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                            <geom name="payload_base_geom" type="mesh" mesh="payload_canister"
                                  quat="0.707107 -0.707107 0 0" rgba="0.82 0.16 0.20 0.0" contype="0" conaffinity="0"/>
                            <geom name="payload_base_band" type="mesh" mesh="payload_band"
                                  quat="0.707107 -0.707107 0 0" rgba="0.95 0.75 0.12 0.0" contype="0" conaffinity="0"/>
                        </body>
                    </body>
                </body>
            </body>
        </body>

        <!-- Dockable 3-DOF UR Orthogonal Wrist Module (starts on Industrial Staging Cradle) -->
        <body name="mod_0_base" pos="{m0_pos[0]:.6f} {m0_pos[1]:.6f} {m0_pos[2]:.6f}"
              quat="{m0_quat[0]:.6f} {m0_quat[1]:.6f} {m0_quat[2]:.6f} {m0_quat[3]:.6f}">
            <freejoint name="mod_0_free"/>
            <inertial pos="0 0 0" mass="0.8" diaginertia="0.002 0.002 0.002"/>
            <geom type="mesh" mesh="coupler_ring" quat="0.707107 0.707107 0 0" material="coupler_cyan" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="coupler_core" quat="0.707107 0.707107 0 0" material="elastomer_dark" contype="0" conaffinity="0"/>

            <body name="link4" pos="0 0 0">
                <joint name="j3" type="hinge" axis="0 1 0" armature="0.020" damping="0.08"/>
                <inertial pos="0 0.048 0" mass="1.2" diaginertia="0.004 0.003 0.004"/>
                <geom type="mesh" mesh="ur_l4_housing" material="mod_gold" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="ur_l4_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="ur_l4_seal" material="elastomer_dark" contype="0" conaffinity="0"/>

                <body name="link5" pos="0 0.095 0">
                    <joint name="j4" type="hinge" axis="0 0 1" armature="0.015" damping="0.06"/>
                    <inertial pos="0 0 -0.048" mass="1.0" diaginertia="0.003 0.003 0.002"/>
                    <geom type="mesh" mesh="ur_l5_housing" material="mod_gold" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="ur_l5_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="ur_l5_seal" material="elastomer_dark" contype="0" conaffinity="0"/>

                    <body name="link6" pos="0 0 -0.095">
                        <joint name="j5" type="hinge" axis="0 1 0" armature="0.012" damping="0.05"/>
                        <inertial pos="0 0.045 0" mass="0.7" diaginertia="0.002 0.002 0.002"/>
                        <geom type="mesh" mesh="ur_l6_housing" material="mod_emerald" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="ur_l6_trim" material="titanium_gray" contype="0" conaffinity="0"/>
                        <geom name="ee_tip_0" type="sphere" pos="0 0.095 0" size="0.014" material="coupler_cyan" contype="0" conaffinity="0"/>

                        <!-- Payload on Docked Wrist Flange -->
                        <body name="payload_docked" pos="0 0.095 0">
                            <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                            <geom name="payload_docked_geom" type="mesh" mesh="payload_canister"
                                  quat="0.707107 -0.707107 0 0" rgba="0.82 0.16 0.20 0.0" contype="0" conaffinity="0"/>
                            <geom name="payload_docked_band" type="mesh" mesh="payload_band"
                                  quat="0.707107 -0.707107 0 0" rgba="0.95 0.75 0.12 0.0" contype="0" conaffinity="0"/>
                        </body>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>

    <equality>
        <weld name="dock_weld_0" body1="link3" body2="mod_0_base"
              relpose="0.34 0.10 0 1 0 0 0" active="false"
              solref="0.0025 1.0" solimp="0.95 0.99 0.001"/>
        {_carrier_and_rack_welds_xml(specs)}
        <joint name="lock_fault" joint1="j2" polycoef="0 0 0 0 0" active="false"
               solref="0.002 1.0" solimp="0.98 0.995 0.0005"/>
    </equality>
</mujoco>
"""


# ============================================================================
# Scene 1: Dual-Branch Y-Tree Robot (Torso + L/R Arms, 5 -> 8 DOF)
# ============================================================================
def build_dual_branch_mjcf_xml(gravity_z: float = -9.81) -> str:
    specs = get_scene_assembly_spec(SCENE_DUAL_BRANCH)
    sp0 = specs[0]
    m0_pos = sp0["rack_world_pos"]
    m0_quat = sp0["rack_world_quat"]

    return f"""
<mujoco model="rdl_dual_branch_8dof">
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="0.001" integrator="RK4" gravity="0 0 {gravity_z}"/>
    {_common_visual_and_assets()}
    <worldbody>
        {_studio_lights_and_floor()}
        {_carrier_robot_xml()}
        {_staging_table_xml(specs)}

        <!-- Central 2-DOF Torso Pedestal -->
        <body name="base_pedestal" pos="0 0 0">
            <geom type="mesh" mesh="target_pedestal_base" material="base_cast" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="target_pedestal_tall" material="titanium_gray" contype="0" conaffinity="0"/>

            <body name="torso_yaw_body" pos="0 0 0.38">
                <joint name="j0" type="hinge" axis="0 0 1" armature="0.040" damping="0.20"/>
                <inertial pos="0 0 0" mass="4.0" diaginertia="0.030 0.030 0.035"/>
                <geom type="mesh" mesh="torso_yaw_housing" material="brushed_alu" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="torso_yaw_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                <body name="torso_pitch_body" pos="0 0 0">
                    <joint name="j1" type="hinge" axis="0 1 0" armature="0.045" damping="0.22"/>
                    <inertial pos="0 0 0.16" mass="5.5" diaginertia="0.080 0.050 0.060"/>
                    <geom type="mesh" mesh="torso_chassis" material="base_cast" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="torso_yoke" material="brushed_alu" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="torso_trim" material="titanium_gray" contype="0" conaffinity="0"/>

                    <!-- Right Shoulder Active Docking Socket (faces -Y) -->
                    <geom name="right_port" type="mesh" mesh="coupler_ring" pos="0 -0.215 0.24"
                          quat="0.707107 0.707107 0 0" material="coupler_cyan" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="coupler_core" pos="0 -0.215 0.24"
                          quat="0.707107 0.707107 0 0" material="elastomer_dark" contype="0" conaffinity="0"/>

                    <!-- Branch 1: Permanently Mounted Left 3-DOF Arm -->
                    <body name="l_shoulder" pos="0 0.22 0.24">
                        <joint name="j2" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                        <inertial pos="0 0.03 0" mass="1.5" diaginertia="0.005 0.005 0.005"/>
                        <geom type="mesh" mesh="branch_sh_housing" material="brushed_alu" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="branch_sh_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="branch_sh_seal" material="elastomer_dark" contype="0" conaffinity="0"/>

                        <body name="l_upper" pos="0 0.06 0">
                            <joint name="j3" type="hinge" axis="1 0 0" armature="0.020" damping="0.10"/>
                            <inertial pos="0.13 0 0" mass="2.0" diaginertia="0.006 0.018 0.018"/>
                            <geom type="mesh" mesh="branch_upper_26" material="arm_cobalt" contype="0" conaffinity="0"/>
                            <geom type="mesh" mesh="branch_upper_26_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                            <body name="l_forearm" pos="0.26 0 0">
                                <joint name="j4" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                                <inertial pos="0.12 0 0" mass="1.4" diaginertia="0.004 0.012 0.012"/>
                                <geom type="mesh" mesh="branch_forearm_24" material="brushed_alu" contype="0" conaffinity="0"/>
                                <geom name="fault_joint_geom" type="mesh" mesh="branch_forearm_24_cap"
                                      rgba="0.15 0.52 0.80 1" contype="0" conaffinity="0"/>
                                <geom type="mesh" mesh="branch_forearm_24_trim" material="elastomer_dark" contype="0" conaffinity="0"/>
                                <geom name="ee_tip_0" type="sphere" pos="0.24 0 0" size="0.014" material="coupler_cyan" contype="0" conaffinity="0"/>

                                <!-- Payload on Left Arm Tip (when undocked) -->
                                <body name="payload_base" pos="0.24 0 0">
                                    <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                                    <geom name="payload_base_geom" type="mesh" mesh="payload_canister"
                                          quat="0.707107 0 0.707107 0" rgba="0.82 0.16 0.20 0.0" contype="0" conaffinity="0"/>
                                    <geom name="payload_base_band" type="mesh" mesh="payload_band"
                                          quat="0.707107 0 0.707107 0" rgba="0.95 0.75 0.12 0.0" contype="0" conaffinity="0"/>
                                </body>
                            </body>
                        </body>
                    </body>
                </body>
            </body>
        </body>

        <!-- Branch 2: Dockable Right 3-DOF Arm Module (starts on Industrial Staging Cradle) -->
        <body name="mod_0_base" pos="{m0_pos[0]:.6f} {m0_pos[1]:.6f} {m0_pos[2]:.6f}"
              quat="{m0_quat[0]:.6f} {m0_quat[1]:.6f} {m0_quat[2]:.6f} {m0_quat[3]:.6f}">
            <freejoint name="mod_0_free"/>
            <inertial pos="0 0 0" mass="0.8" diaginertia="0.002 0.002 0.002"/>
            <geom type="mesh" mesh="coupler_ring" quat="0.707107 -0.707107 0 0" material="coupler_cyan" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="coupler_core" quat="0.707107 -0.707107 0 0" material="elastomer_dark" contype="0" conaffinity="0"/>

            <body name="r_shoulder" pos="0 0 0">
                <joint name="j5" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                <inertial pos="0 -0.03 0" mass="1.5" diaginertia="0.005 0.005 0.005"/>
                <geom type="mesh" mesh="branch_sh_housing" quat="0 0 0 1" material="brushed_alu" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="branch_sh_cap" quat="0 0 0 1" material="mod_gold" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="branch_sh_seal" quat="0 0 0 1" material="elastomer_dark" contype="0" conaffinity="0"/>

                <body name="r_upper" pos="0 -0.06 0">
                    <joint name="j6" type="hinge" axis="1 0 0" armature="0.020" damping="0.10"/>
                    <inertial pos="0.13 0 0" mass="2.0" diaginertia="0.006 0.018 0.018"/>
                    <geom type="mesh" mesh="branch_upper_26" material="mod_gold" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="branch_upper_26_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                    <body name="r_forearm" pos="0.26 0 0">
                        <joint name="j7" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                        <inertial pos="0.12 0 0" mass="1.4" diaginertia="0.004 0.012 0.012"/>
                        <geom type="mesh" mesh="branch_forearm_24" material="mod_emerald" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="branch_forearm_24_cap" material="brushed_alu" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="branch_forearm_24_trim" material="elastomer_dark" contype="0" conaffinity="0"/>
                        <geom name="ee_tip_1" type="sphere" pos="0.24 0 0" size="0.014" material="coupler_cyan" contype="0" conaffinity="0"/>

                        <!-- Payload on Right Arm Tip (when docked) -->
                        <body name="payload_docked" pos="0.24 0 0">
                            <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                            <geom name="payload_docked_geom" type="mesh" mesh="payload_canister"
                                  quat="0.707107 0 0.707107 0" rgba="0.82 0.16 0.20 0.0" contype="0" conaffinity="0"/>
                            <geom name="payload_docked_band" type="mesh" mesh="payload_band"
                                  quat="0.707107 0 0.707107 0" rgba="0.95 0.75 0.12 0.0" contype="0" conaffinity="0"/>
                        </body>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>

    <equality>
        <weld name="dock_weld_0" body1="torso_pitch_body" body2="mod_0_base"
              relpose="0 -0.22 0.24 1 0 0 0" active="false"
              solref="0.0025 1.0" solimp="0.95 0.99 0.001"/>
        {_carrier_and_rack_welds_xml(specs)}
        <joint name="lock_fault" joint1="j4" polycoef="0 0 0 0 0" active="false"
               solref="0.002 1.0" solimp="0.98 0.995 0.0005"/>
    </equality>
</mujoco>
"""


# ============================================================================
# Scene 2: X-Shape 4-Branch Robot (Hub + 4 Limbs, 6 -> 8 -> 10 DOF)
# ============================================================================
def build_x_quad_branch_mjcf_xml(gravity_z: float = -9.81) -> str:
    specs = get_scene_assembly_spec(SCENE_X_QUAD_BRANCH)
    sp0, sp1 = specs[0], specs[1]

    r = 0.14
    s45 = math.sqrt(0.5)
    p = r * s45
    c22 = math.cos(math.pi / 8.0)
    s22 = math.sin(math.pi / 8.0)

    # Radial socket orientations for Port C (-45°) and Port D (+135°)
    # coupler_ring axis is +Z; rotating by Y=+90° aligns +Z -> +X, then Z-rot aligns to port angle
    q_port_c = _rot_to_quat_wxyz(_rz(-math.pi / 4.0) @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))
    q_port_d = _rot_to_quat_wxyz(_rz(3.0 * math.pi / 4.0) @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]))

    m0_pos, m0_q = sp0["rack_world_pos"], sp0["rack_world_quat"]
    m1_pos, m1_q = sp1["rack_world_pos"], sp1["rack_world_quat"]

    return f"""
<mujoco model="rdl_x_quad_branch_10dof">
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="0.001" integrator="RK4" gravity="0 0 {gravity_z}"/>
    {_common_visual_and_assets()}
    <worldbody>
        {_studio_lights_and_floor()}
        {_carrier_robot_xml()}
        {_staging_table_xml(specs)}

        <!-- Central 2-DOF X-Frame Hub -->
        <body name="base_pedestal" pos="0 0 0">
            <geom type="mesh" mesh="target_pedestal_base" material="base_cast" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="target_pedestal_tall" material="titanium_gray" contype="0" conaffinity="0"/>

            <body name="hub_yaw_body" pos="0 0 0.42">
                <joint name="j0" type="hinge" axis="0 0 1" armature="0.040" damping="0.20"/>
                <inertial pos="0 0 0" mass="3.2" diaginertia="0.025 0.025 0.030"/>
                <geom type="mesh" mesh="torso_yaw_housing" material="brushed_alu" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="torso_yaw_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                <body name="hub_pitch_body" pos="0 0 0">
                    <joint name="j1" type="hinge" axis="0 1 0" armature="0.045" damping="0.22"/>
                    <inertial pos="0 0 0" mass="4.5" diaginertia="0.045 0.045 0.065"/>
                    <geom type="mesh" mesh="xhub_chassis" material="base_cast" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="xhub_trim" material="brushed_alu" contype="0" conaffinity="0"/>

                    <!-- Active Quick-Change Radial Docking Sockets on Ports C (-45°) & D (+135°) -->
                    <geom name="port_c_ring" type="mesh" mesh="coupler_ring" pos="{p * 0.96:.6f} {-p * 0.96:.6f} 0"
                          quat="{q_port_c[0]:.6f} {q_port_c[1]:.6f} {q_port_c[2]:.6f} {q_port_c[3]:.6f}"
                          material="coupler_cyan" contype="0" conaffinity="0"/>
                    <geom name="port_d_ring" type="mesh" mesh="coupler_ring" pos="{-p * 0.96:.6f} {p * 0.96:.6f} 0"
                          quat="{q_port_d[0]:.6f} {q_port_d[1]:.6f} {q_port_d[2]:.6f} {q_port_d[3]:.6f}"
                          material="coupler_cyan" contype="0" conaffinity="0"/>

                    <!-- Branch A (+45 deg, Fixed): J2 -> J3 -->
                    <body name="armA_l1" pos="{p:.6f} {p:.6f} 0" quat="{c22:.6f} 0 0 {s22:.6f}">
                        <joint name="j2" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                        <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                        <geom type="mesh" mesh="xbranch_upper_24" material="arm_cobalt" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="xbranch_upper_24_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="xbranch_upper_24_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                        <body name="armA_l2" pos="0.24 0 0">
                            <joint name="j3" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                            <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                            <geom type="mesh" mesh="xbranch_forearm_22" material="brushed_alu" contype="0" conaffinity="0"/>
                            <geom name="fault_joint_geom" type="mesh" mesh="xbranch_forearm_22_cap"
                                  rgba="0.15 0.52 0.80 1" contype="0" conaffinity="0"/>
                            <geom type="mesh" mesh="xbranch_forearm_22_trim" material="elastomer_dark" contype="0" conaffinity="0"/>
                            <geom name="ee_tip_0" type="sphere" pos="0.22 0 0" size="0.014" material="coupler_cyan" contype="0" conaffinity="0"/>

                            <!-- Payload on Arm A Tip (when Branch C undocked) -->
                            <body name="payload_base" pos="0.22 0 0">
                                <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                                <geom name="payload_base_geom" type="mesh" mesh="payload_canister"
                                      quat="0.707107 0 0.707107 0" rgba="0.82 0.16 0.20 0.0" contype="0" conaffinity="0"/>
                                <geom name="payload_base_band" type="mesh" mesh="payload_band"
                                      quat="0.707107 0 0.707107 0" rgba="0.95 0.75 0.12 0.0" contype="0" conaffinity="0"/>
                            </body>
                        </body>
                    </body>

                    <!-- Branch B (-135 deg, Fixed): J4 -> J5 -->
                    <body name="armB_l1" pos="{-p:.6f} {-p:.6f} 0" quat="{s22:.6f} 0 0 {-c22:.6f}">
                        <joint name="j4" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                        <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                        <geom type="mesh" mesh="xbranch_upper_24" material="arm_cobalt" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="xbranch_upper_24_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                        <geom type="mesh" mesh="xbranch_upper_24_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                        <body name="armB_l2" pos="0.24 0 0">
                            <joint name="j5" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                            <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                            <geom type="mesh" mesh="xbranch_forearm_22" material="brushed_alu" contype="0" conaffinity="0"/>
                            <geom type="mesh" mesh="xbranch_forearm_22_cap" material="ur_blue_cap" contype="0" conaffinity="0"/>
                            <geom type="mesh" mesh="xbranch_forearm_22_trim" material="elastomer_dark" contype="0" conaffinity="0"/>
                            <geom name="ee_tip_1" type="sphere" pos="0.22 0 0" size="0.014" material="coupler_cyan" contype="0" conaffinity="0"/>
                        </body>
                    </body>
                </body>
            </body>
        </body>

        <!-- Branch C (-45 deg, Dockable Module 0): starts on Staging Table Cradle 0 -->
        <body name="mod_0_base" pos="{m0_pos[0]:.6f} {m0_pos[1]:.6f} {m0_pos[2]:.6f}"
              quat="{m0_q[0]:.6f} {m0_q[1]:.6f} {m0_q[2]:.6f} {m0_q[3]:.6f}">
            <freejoint name="mod_0_free"/>
            <inertial pos="0 0 0" mass="0.6" diaginertia="0.002 0.002 0.002"/>
            <geom type="mesh" mesh="coupler_ring" quat="0.707107 0 -0.707107 0" material="coupler_cyan" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="coupler_core" quat="0.707107 0 -0.707107 0" material="elastomer_dark" contype="0" conaffinity="0"/>

            <body name="armC_l1" pos="0 0 0">
                <joint name="j6" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                <geom type="mesh" mesh="xbranch_upper_24" material="mod_gold" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="xbranch_upper_24_cap" material="brushed_alu" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="xbranch_upper_24_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                <body name="armC_l2" pos="0.24 0 0">
                    <joint name="j7" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                    <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                    <geom type="mesh" mesh="xbranch_forearm_22" material="mod_emerald" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="xbranch_forearm_22_cap" material="brushed_alu" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="xbranch_forearm_22_trim" material="elastomer_dark" contype="0" conaffinity="0"/>
                    <geom name="ee_tip_2" type="sphere" pos="0.22 0 0" size="0.014" material="coupler_cyan" contype="0" conaffinity="0"/>

                    <!-- Payload on Arm C Tip (when Branch C docked) -->
                    <body name="payload_docked" pos="0.22 0 0">
                        <inertial pos="0 0 0" mass="1e-6" diaginertia="1e-8 1e-8 1e-8"/>
                        <geom name="payload_docked_geom" type="mesh" mesh="payload_canister"
                              quat="0.707107 0 0.707107 0" rgba="0.82 0.16 0.20 0.0" contype="0" conaffinity="0"/>
                        <geom name="payload_docked_band" type="mesh" mesh="payload_band"
                              quat="0.707107 0 0.707107 0" rgba="0.95 0.75 0.12 0.0" contype="0" conaffinity="0"/>
                    </body>
                </body>
            </body>
        </body>

        <!-- Branch D (+135 deg, Dockable Module 1): starts on Staging Table Cradle 1 -->
        <body name="mod_1_base" pos="{m1_pos[0]:.6f} {m1_pos[1]:.6f} {m1_pos[2]:.6f}"
              quat="{m1_q[0]:.6f} {m1_q[1]:.6f} {m1_q[2]:.6f} {m1_q[3]:.6f}">
            <freejoint name="mod_1_free"/>
            <inertial pos="0 0 0" mass="0.6" diaginertia="0.002 0.002 0.002"/>
            <geom type="mesh" mesh="coupler_ring" quat="0.707107 0 -0.707107 0" material="coupler_cyan" contype="0" conaffinity="0"/>
            <geom type="mesh" mesh="coupler_core" quat="0.707107 0 -0.707107 0" material="elastomer_dark" contype="0" conaffinity="0"/>

            <body name="armD_l1" pos="0 0 0">
                <joint name="j8" type="hinge" axis="0 1 0" armature="0.020" damping="0.10"/>
                <inertial pos="0.12 0 0" mass="1.8" diaginertia="0.005 0.014 0.014"/>
                <geom type="mesh" mesh="xbranch_upper_24" material="mod_purple" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="xbranch_upper_24_cap" material="brushed_alu" contype="0" conaffinity="0"/>
                <geom type="mesh" mesh="xbranch_upper_24_trim" material="elastomer_dark" contype="0" conaffinity="0"/>

                <body name="armD_l2" pos="0.24 0 0">
                    <joint name="j9" type="hinge" axis="0 1 0" armature="0.015" damping="0.08"/>
                    <inertial pos="0.11 0 0" mass="1.2" diaginertia="0.003 0.009 0.009"/>
                    <geom type="mesh" mesh="xbranch_forearm_22" material="mod_emerald" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="xbranch_forearm_22_cap" material="brushed_alu" contype="0" conaffinity="0"/>
                    <geom type="mesh" mesh="xbranch_forearm_22_trim" material="elastomer_dark" contype="0" conaffinity="0"/>
                    <geom name="ee_tip_3" type="sphere" pos="0.22 0 0" size="0.014" material="coupler_cyan" contype="0" conaffinity="0"/>
                </body>
            </body>
        </body>
    </worldbody>

    <equality>
        <weld name="dock_weld_0" body1="hub_pitch_body" body2="mod_0_base"
              relpose="{p:.6f} {-p:.6f} 0 {c22:.6f} 0 0 {-s22:.6f}" active="false"
              solref="0.0025 1.0" solimp="0.95 0.99 0.001"/>
        <weld name="dock_weld_1" body1="hub_pitch_body" body2="mod_1_base"
              relpose="{-p:.6f} {p:.6f} 0 {s22:.6f} 0 0 {c22:.6f}" active="false"
              solref="0.0025 1.0" solimp="0.95 0.99 0.001"/>
        {_carrier_and_rack_welds_xml(specs)}
        <joint name="lock_fault" joint1="j3" polycoef="0 0 0 0 0" active="false"
               solref="0.002 1.0" solimp="0.98 0.995 0.0005"/>
    </equality>
</mujoco>
"""


def build_scene_xml(scene_id: int, gravity_z: float = -9.81) -> str:
    if scene_id == SCENE_DUAL_BRANCH:
        return build_dual_branch_mjcf_xml(gravity_z)
    if scene_id == SCENE_X_QUAD_BRANCH:
        return build_x_quad_branch_mjcf_xml(gravity_z)
    return build_ur_serial_mjcf_xml(gravity_z)
