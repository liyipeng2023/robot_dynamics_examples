#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
carrier_controller.py
Heavy-Duty 6-DOF Industrial Assembly Manipulator (Carrier Robot) IK Solver,
Gripper Controller, and Multi-Module Pick-and-Place State Machine.

Coordinates physical grasping from the industrial parts staging table,
coaxial precision assembly/disassembly onto the target modular robot, and
clean zero-impulse weld handoffs (rack_hold <-> carrier_grasp <-> dock_weld).
"""

import math
from typing import Callable, Dict, List, Optional, Tuple

import mujoco
import numpy as np


def _min_jerk(s: float) -> Tuple[float, float]:
    s = float(np.clip(s, 0.0, 1.0))
    s2 = s * s
    s3 = s2 * s
    s4 = s3 * s
    s5 = s4 * s
    pos = 10.0 * s3 - 15.0 * s4 + 6.0 * s5
    vel = 30.0 * s2 - 60.0 * s3 + 30.0 * s4
    return pos, vel


def _rot_err_world(R_cur: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """Computes world-frame orientation error vector driving R_cur -> R_des."""
    R_e = R_des @ R_cur.T
    # Skew-symmetric extraction (exact for small/moderate angles, robust up to pi)
    err = 0.5 * np.array([
        R_e[2, 1] - R_e[1, 2],
        R_e[0, 2] - R_e[2, 0],
        R_e[1, 0] - R_e[0, 1],
    ], dtype=np.float64)
    tr = float(np.clip((np.trace(R_e) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(tr)
    norm_e = float(np.linalg.norm(err))
    if norm_e > 1e-8 and angle > 1e-6:
        err = err * (angle / norm_e)
    return err


def _slerp_rot(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two 3x3 rotation matrices."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    R_rel = R0.T @ R1
    tr = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-6:
        return R0.copy()
    axis = np.array([
        R_rel[2, 1] - R_rel[1, 2],
        R_rel[0, 2] - R_rel[2, 0],
        R_rel[1, 0] - R_rel[0, 1],
    ], dtype=np.float64)
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return R1.copy() if alpha > 0.5 else R0.copy()
    axis /= n
    a = alpha * theta
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    R_step = np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K)
    return R0 @ R_step


class CarrierAssemblyController:
    """
    Controls the large 6-DOF industrial carrier arm & parallel servo gripper.
    Executes multi-step Pick -> Carry -> Coaxial Insert -> Release -> Park
    and reverse Disassembly sequences for all dockable modules in the scene.
    """

    # Commanding elbow-up standby park posture (facing the workcell from rear-left)
    Q_PARK = np.array([-0.52, -0.22, 0.42, 0.0, 1.15, 0.0], dtype=np.float64)
    Q_PREF = np.array([-0.40, 0.25, 0.55, 0.0, 0.85, 0.0], dtype=np.float64)

    KP_ARM = np.array([3200.0, 3800.0, 2800.0, 1600.0, 1200.0, 750.0], dtype=np.float64)
    KD_ARM = np.array([260.0,  310.0,  220.0,  125.0,  95.0,   60.0], dtype=np.float64)
    KP_FINGER = 650.0
    KD_FINGER = 48.0

    def __init__(self, model: mujoco.MjModel, specs: List[Dict]):
        self.model = model
        self.specs = specs
        self.ik_data = mujoco.MjData(model)

        self.jnt_names = [f"carrier_j{i}" for i in range(1, 7)]
        self.qpos_ids = [int(model.joint(n).qposadr[0]) for n in self.jnt_names]
        self.dof_ids = [int(model.joint(n).dofadr[0]) for n in self.jnt_names]
        self.jnt_limits = np.array([model.jnt_range[model.joint(n).id] for n in self.jnt_names], dtype=np.float64)

        self.fl_qpos = int(model.joint("carrier_finger_l_jnt").qposadr[0])
        self.fr_qpos = int(model.joint("carrier_finger_r_jnt").qposadr[0])
        self.fl_dof = int(model.joint("carrier_finger_l_jnt").dofadr[0])
        self.fr_dof = int(model.joint("carrier_finger_r_jnt").dofadr[0])

        self.tcp_site_id = int(model.site("carrier_tcp").id)
        self.led_geom_id = int(model.geom("carrier_status_led").id)

        # Resolve module weld & body IDs
        self.mod_info = []
        for sp in specs:
            self.mod_info.append({
                "spec": sp,
                "parent_bid": int(model.body(sp["parent_body"]).id),
                "mod_bid": int(model.body(sp["mod_body"]).id),
                "free_qpos": int(model.joint(sp["free_joint"]).qposadr[0]),
                "free_dof": int(model.joint(sp["free_joint"]).dofadr[0]),
                "dock_wid": int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), sp["dock_weld"])),
                "grasp_wid": int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), sp["grasp_weld"])),
                "rack_wid": int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), sp["rack_weld"])),
            })

        # State machine queue: each task is (action_type, mod_idx) where action_type in {"assemble", "disassemble"}
        self.task_queue: List[Tuple[str, int]] = []
        self.active_task: Optional[Tuple[str, int]] = None
        self.stage: str = "IDLE"
        self.stage_t: float = 0.0
        self.stage_dur: float = 1.0
        self.seg_waypoints: Optional[np.ndarray] = None  # shape (K, 6)
        self.finger_start: float = 0.072
        self.finger_end: float = 0.072
        self.q_des: np.ndarray = self.Q_PARK.copy()
        self.qd_des: np.ndarray = np.zeros(6, dtype=np.float64)
        self.finger_des: float = 0.072
        self.held_mod_idx: Optional[int] = None
        self.status_text: str = "Carrier Standby (Parked)"

    def reset(self, data: mujoco.MjData):
        """Resets carrier arm to commanding park pose and secures all modules on staging cradles."""
        for i, qid in enumerate(self.qpos_ids):
            data.qpos[qid] = self.Q_PARK[i]
        for did in self.dof_ids:
            data.qvel[did] = 0.0
        data.qpos[self.fl_qpos] = 0.072
        data.qpos[self.fr_qpos] = 0.072
        data.qvel[self.fl_dof] = 0.0
        data.qvel[self.fr_dof] = 0.0

        for info in self.mod_info:
            sp = info["spec"]
            fq = info["free_qpos"]
            fd = info["free_dof"]
            data.qpos[fq:fq + 3] = sp["rack_world_pos"]
            data.qpos[fq + 3:fq + 7] = sp["rack_world_quat"]
            data.qvel[fd:fd + 6] = 0.0
            data.eq_active[info["dock_wid"]] = 0
            data.eq_active[info["grasp_wid"]] = 0
            data.eq_active[info["rack_wid"]] = 1

        self.task_queue.clear()
        self.active_task = None
        self.stage = "IDLE"
        self.stage_t = 0.0
        self.seg_waypoints = None
        self.q_des = self.Q_PARK.copy()
        self.qd_des = np.zeros(6, dtype=np.float64)
        self.finger_des = 0.072
        self.held_mod_idx = None
        self.status_text = "Carrier Standby (Parked)"
        self.model.geom_rgba[self.led_geom_id] = [0.06, 0.80, 0.90, 1.0]

    @property
    def is_busy(self) -> bool:
        return self.active_task is not None or len(self.task_queue) > 0 or self.stage != "IDLE"

    def queue_assemble_all(self, currently_docked: List[bool]):
        """Queues sequential assembly of all currently undocked modules (e.g. C then D)."""
        self.task_queue.clear()
        for idx, is_d in enumerate(currently_docked):
            if not is_d:
                self.task_queue.append(("assemble", idx))

    def queue_disassemble_all(self, currently_docked: List[bool]):
        """Queues sequential disassembly of all currently docked modules in reverse order (D then C)."""
        self.task_queue.clear()
        for idx in reversed(range(len(currently_docked))):
            if currently_docked[idx]:
                self.task_queue.append(("disassemble", idx))

    # ------------------------------------------------------------------
    # Exact Damped-Least-Squares 6-DOF Inverse Kinematics
    # ------------------------------------------------------------------
    def solve_ik(self, p_target: np.ndarray, R_target: np.ndarray,
                 q_seed: np.ndarray, max_iter: int = 45) -> np.ndarray:
        """
        Solves exact 6-DOF TCP IK using MuJoCo's analytical site Jacobian on `self.ik_data`.
        """
        q = q_seed.copy()
        jacp = np.zeros((3, int(self.model.nv)), dtype=np.float64)
        jacr = np.zeros((3, int(self.model.nv)), dtype=np.float64)

        for _ in range(max_iter):
            for i, qid in enumerate(self.qpos_ids):
                self.ik_data.qpos[qid] = q[i]
            mujoco.mj_kinematics(self.model, self.ik_data)
            mujoco.mj_comPos(self.model, self.ik_data)

            p_cur = self.ik_data.site_xpos[self.tcp_site_id]
            R_cur = self.ik_data.site_xmat[self.tcp_site_id].reshape(3, 3)

            e_p = p_target - p_cur
            e_r = _rot_err_world(R_cur, R_target)
            if float(np.linalg.norm(e_p)) < 2e-4 and float(np.linalg.norm(e_r)) < 5e-4:
                break

            mujoco.mj_jacSite(self.model, self.ik_data, jacp, jacr, self.tcp_site_id)
            J = np.vstack([jacp[:, self.dof_ids], jacr[:, self.dof_ids]])  # (6, 6)
            err = np.concatenate([e_p, 0.80 * e_r])

            lam = 0.020
            A = J @ J.T + (lam * lam) * np.eye(6)
            dq = J.T @ np.linalg.solve(A, err)

            step_norm = float(np.linalg.norm(dq))
            if step_norm > 0.35:
                dq *= 0.35 / step_norm
            q = np.clip(q + dq, self.jnt_limits[:, 0] + 0.03, self.jnt_limits[:, 1] - 0.03)

        return q

    def _compute_tcp_from_mod_pose(self, sp: Dict, p_mod: np.ndarray, R_mod: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p_tcp = p_mod + R_mod @ sp["p_grasp_in_mod"]
        R_tcp = R_mod @ sp["R_ee_in_mod"]
        return p_tcp, R_tcp

    def _live_dock_pose(self, data: mujoco.MjData, info: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """Returns exact live world pose of target robot's docking port."""
        sp = info["spec"]
        pbid = info["parent_bid"]
        p_par = data.xpos[pbid]
        R_par = data.xmat[pbid].reshape(3, 3)
        p_dock = p_par + R_par @ sp["dock_rel_pos"]
        R_dock = R_par @ sp["dock_rel_rot"]
        return p_dock, R_dock

    def _plan_cartesian_segment(self, q_start: np.ndarray,
                                p0: np.ndarray, R0: np.ndarray,
                                p1: np.ndarray, R1: np.ndarray,
                                n_pts: int = 12) -> np.ndarray:
        """Generates a smooth joint-space waypoint table tracking an exact Cartesian straight line."""
        wps = np.zeros((n_pts, 6), dtype=np.float64)
        q_prev = q_start.copy()
        for k in range(n_pts):
            u = k / float(n_pts - 1)
            p_u = (1.0 - u) * p0 + u * p1
            R_u = _slerp_rot(R0, R1, u)
            q_prev = self.solve_ik(p_u, R_u, q_prev, max_iter=60 if k == 0 else 25)
            wps[k] = q_prev
        return wps

    def _plan_elevated_arc(self, q_start: np.ndarray,
                           p_start: np.ndarray, R_start: np.ndarray,
                           p_end: np.ndarray, R_end: np.ndarray,
                           arc_z: float = 0.94, n_pts: int = 14) -> np.ndarray:
        """Generates a smooth elevated transit arc clearing all obstacles between rack and target."""
        wps = np.zeros((n_pts, 6), dtype=np.float64)
        q_prev = q_start.copy()
        z_lift = max(arc_z, max(p_start[2], p_end[2]) + 0.14)
        for k in range(n_pts):
            u = k / float(n_pts - 1)
            p_u = (1.0 - u) * p_start + u * p_end
            # Smooth sinusoidal arch bump peaking at u=0.5
            bump = math.sin(math.pi * u) ** 2
            p_u[2] = max(p_u[2], (1.0 - bump) * p_u[2] + bump * z_lift)
            R_u = _slerp_rot(R_start, R_end, u)
            q_prev = self.solve_ik(p_u, R_u, q_prev, max_iter=60 if k == 0 else 28)
            wps[k] = q_prev
        return wps

    def _get_current_tcp(self, q_arm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        for i, qid in enumerate(self.qpos_ids):
            self.ik_data.qpos[qid] = q_arm[i]
        mujoco.mj_kinematics(self.model, self.ik_data)
        return (
            self.ik_data.site_xpos[self.tcp_site_id].copy(),
            self.ik_data.site_xmat[self.tcp_site_id].reshape(3, 3).copy(),
        )

    def _eval_waypoints(self, s: float, ds_dt: float) -> Tuple[np.ndarray, np.ndarray]:
        wps = self.seg_waypoints
        n = len(wps)
        if n == 1:
            return wps[0].copy(), np.zeros(6, dtype=np.float64)
        f = float(np.clip(s, 0.0, 1.0)) * (n - 1)
        idx = min(n - 2, int(math.floor(f)))
        frac = f - idx
        q = (1.0 - frac) * wps[idx] + frac * wps[idx + 1]
        qd = (wps[idx + 1] - wps[idx]) * (n - 1) * ds_dt
        return q, qd

    # ------------------------------------------------------------------
    # Stage Transitions
    # ------------------------------------------------------------------
    def _enter_stage(self, stage: str, dur: float, data: mujoco.MjData,
                     on_dock_change: Callable[[int, bool], None]):
        self.stage = stage
        self.stage_t = 0.0
        self.stage_dur = max(0.05, float(dur))

        q_now = self.q_des.copy()
        p_now, R_now = self._get_current_tcp(q_now)

        if stage == "IDLE":
            self.active_task = None
            self.seg_waypoints = None
            self.status_text = "Carrier Standby (Parked)"
            self.model.geom_rgba[self.led_geom_id] = [0.06, 0.80, 0.90, 1.0]
            return

        if stage == "RETURN_PARK":
            self.seg_waypoints = np.vstack([q_now, self.Q_PARK])
            self.finger_start = self.finger_des
            self.finger_end = 0.072
            self.status_text = "Carrier Returning to Standby Park"
            self.model.geom_rgba[self.led_geom_id] = [0.06, 0.80, 0.90, 1.0]
            return

        assert self.active_task is not None
        action, m_idx = self.active_task
        info = self.mod_info[m_idx]
        sp = info["spec"]
        m_name = sp["name"]

        p_rack_tcp, R_rack_tcp = self._compute_tcp_from_mod_pose(sp, sp["rack_world_pos"], sp["rack_world_rot"])
        p_rack_above = p_rack_tcp + np.array([0.0, 0.0, 0.20])

        p_dock_mod, R_dock_mod = self._live_dock_pose(data, info)
        p_dock_tcp, R_dock_tcp = self._compute_tcp_from_mod_pose(sp, p_dock_mod, R_dock_mod)
        p_predock_tcp = p_dock_tcp + sp["pre_dock_offset_world"]
        p_dock_above = p_dock_tcp + np.array([0.0, 0.0, 0.22])

        # ---- ASSEMBLE STAGES ----
        if stage == "MOVE_TO_PRE_PICK":
            self.seg_waypoints = self._plan_elevated_arc(q_now, p_now, R_now, p_rack_above, R_rack_tcp, arc_z=0.92)
            self.finger_start, self.finger_end = self.finger_des, sp["finger_open_q"]
            self.status_text = f"Carrier -> Staging Rack ({m_name})"
            self.model.geom_rgba[self.led_geom_id] = [0.06, 0.80, 0.90, 1.0]

        elif stage == "DESCEND_PICK":
            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_rack_tcp, R_rack_tcp, n_pts=10)
            self.finger_start = self.finger_end = sp["finger_open_q"]
            self.status_text = f"Carrier Aligning Gripper on {m_name}"

        elif stage == "GRASP_CLOSE":
            self.seg_waypoints = np.vstack([q_now, q_now])
            self.finger_start, self.finger_end = sp["finger_open_q"], sp["finger_close_q"]
            self.status_text = f"Carrier Grasping {m_name}"
            self.model.geom_rgba[self.led_geom_id] = [0.98, 0.68, 0.08, 1.0]

        elif stage == "LIFT_PICK":
            # Handoff: release rack fixture weld, lock gripper grasp weld!
            data.eq_active[info["rack_wid"]] = 0
            data.eq_active[info["grasp_wid"]] = 1
            self.held_mod_idx = m_idx
            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_rack_above, R_rack_tcp, n_pts=10)
            self.finger_start = self.finger_end = sp["finger_close_q"]
            self.status_text = f"Carrier Lifting {m_name}"

        elif stage == "TRANSIT_TO_DOCK":
            self.seg_waypoints = self._plan_elevated_arc(q_now, p_now, R_now, p_predock_tcp, R_dock_tcp, arc_z=0.96)
            self.finger_start = self.finger_end = sp["finger_close_q"]
            self.status_text = f"Carrier Transporting {m_name} to Target"

        elif stage == "INSERT_DOCK":
            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_dock_tcp, R_dock_tcp, n_pts=12)
            self.finger_start = self.finger_end = sp["finger_close_q"]
            self.status_text = f"Carrier Coaxial Assembly: {m_name}"

        elif stage == "RELEASE_DOCK":
            # Precision lock onto target docking coupler -> trigger RDL topology rebuild!
            fq = info["free_qpos"]
            fd = info["free_dof"]
            q_dock_wxyz = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(q_dock_wxyz, R_dock_mod.ravel())
            data.qpos[fq:fq + 3] = p_dock_mod
            data.qpos[fq + 3:fq + 7] = q_dock_wxyz
            data.qvel[fd:fd + 6] = 0.0
            data.eq_active[info["grasp_wid"]] = 0
            data.eq_active[info["dock_wid"]] = 1
            self.held_mod_idx = None
            mujoco.mj_forward(self.model, data)
            on_dock_change(m_idx, True)

            self.seg_waypoints = np.vstack([q_now, q_now])
            self.finger_start, self.finger_end = sp["finger_close_q"], sp["finger_open_q"]
            self.status_text = f"LOCKED {m_name} -> RDL Reconstructed!"
            self.model.geom_rgba[self.led_geom_id] = [0.10, 0.88, 0.46, 1.0]

        elif stage == "RETRACT_DOCK":
            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_dock_above, R_dock_tcp, n_pts=10)
            self.finger_start = self.finger_end = sp["finger_open_q"]
            self.status_text = f"Carrier Clearing {m_name}"

        # ---- DISASSEMBLE STAGES ----
        elif stage == "MOVE_TO_PRE_UNPICK":
            self.seg_waypoints = self._plan_elevated_arc(q_now, p_now, R_now, p_dock_above, R_dock_tcp, arc_z=0.96)
            self.finger_start, self.finger_end = self.finger_des, sp["finger_open_q"]
            self.status_text = f"Carrier Approaching {m_name} for Undock"
            self.model.geom_rgba[self.led_geom_id] = [0.06, 0.80, 0.90, 1.0]

        elif stage == "DESCEND_UNPICK":
            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_dock_tcp, R_dock_tcp, n_pts=10)
            self.finger_start = self.finger_end = sp["finger_open_q"]
            self.status_text = f"Carrier Engaging Gripper on {m_name}"

        elif stage == "UNPICK_CLOSE":
            self.seg_waypoints = np.vstack([q_now, q_now])
            self.finger_start, self.finger_end = sp["finger_open_q"], sp["finger_close_q"]
            self.status_text = f"Carrier Clamping {m_name}"
            self.model.geom_rgba[self.led_geom_id] = [0.98, 0.68, 0.08, 1.0]

        elif stage == "EXTRACT_DOCK":
            # Release target docking coupler -> trigger RDL graph prune!
            data.eq_active[info["dock_wid"]] = 0
            data.eq_active[info["grasp_wid"]] = 1
            self.held_mod_idx = m_idx
            on_dock_change(m_idx, False)

            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_predock_tcp, R_dock_tcp, n_pts=12)
            self.finger_start = self.finger_end = sp["finger_close_q"]
            self.status_text = f"UNDOCKED {m_name} -> RDL Pruned!"

        elif stage == "TRANSIT_TO_RACK":
            self.seg_waypoints = self._plan_elevated_arc(q_now, p_now, R_now, p_rack_above, R_rack_tcp, arc_z=0.96)
            self.finger_start = self.finger_end = sp["finger_close_q"]
            self.status_text = f"Carrier Returning {m_name} to Rack"

        elif stage == "PLACE_RACK":
            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_rack_tcp, R_rack_tcp, n_pts=10)
            self.finger_start = self.finger_end = sp["finger_close_q"]
            self.status_text = f"Carrier Placing {m_name} in Cradle"

        elif stage == "RELEASE_RACK":
            fq = info["free_qpos"]
            fd = info["free_dof"]
            data.qpos[fq:fq + 3] = sp["rack_world_pos"]
            data.qpos[fq + 3:fq + 7] = sp["rack_world_quat"]
            data.qvel[fd:fd + 6] = 0.0
            data.eq_active[info["grasp_wid"]] = 0
            data.eq_active[info["rack_wid"]] = 1
            self.held_mod_idx = None
            mujoco.mj_forward(self.model, data)

            self.seg_waypoints = np.vstack([q_now, q_now])
            self.finger_start, self.finger_end = sp["finger_close_q"], sp["finger_open_q"]
            self.status_text = f"Carrier Released {m_name} on Rack"
            self.model.geom_rgba[self.led_geom_id] = [0.06, 0.80, 0.90, 1.0]

        elif stage == "LIFT_EMPTY":
            self.seg_waypoints = self._plan_cartesian_segment(q_now, p_now, R_now, p_rack_above, R_rack_tcp, n_pts=10)
            self.finger_start = self.finger_end = sp["finger_open_q"]
            self.status_text = f"Carrier Retracting from Rack"

    def _advance_stage(self, data: mujoco.MjData, on_dock_change: Callable[[int, bool], None]):
        assemble_seq = [
            ("MOVE_TO_PRE_PICK", 1.15),
            ("DESCEND_PICK",     0.60),
            ("GRASP_CLOSE",      0.32),
            ("LIFT_PICK",        0.55),
            ("TRANSIT_TO_DOCK",  1.25),
            ("INSERT_DOCK",      0.75),
            ("RELEASE_DOCK",     0.36),
            ("RETRACT_DOCK",     0.55),
        ]
        disassemble_seq = [
            ("MOVE_TO_PRE_UNPICK", 1.15),
            ("DESCEND_UNPICK",     0.60),
            ("UNPICK_CLOSE",       0.32),
            ("EXTRACT_DOCK",       0.75),
            ("TRANSIT_TO_RACK",    1.25),
            ("PLACE_RACK",         0.65),
            ("RELEASE_RACK",       0.34),
            ("LIFT_EMPTY",         0.50),
        ]

        if self.stage == "RETURN_PARK":
            self._enter_stage("IDLE", 0.1, data, on_dock_change)
            return

        if self.active_task is not None:
            action, _ = self.active_task
            seq = assemble_seq if action == "assemble" else disassemble_seq
            names = [s[0] for s in seq]
            if self.stage in names:
                idx = names.index(self.stage)
                if idx + 1 < len(seq):
                    nxt, dur = seq[idx + 1]
                    self._enter_stage(nxt, dur, data, on_dock_change)
                    return

            # Current module finished; check if another module is queued!
            self.active_task = None
            if self.task_queue:
                self.active_task = self.task_queue.pop(0)
                nxt_seq = assemble_seq if self.active_task[0] == "assemble" else disassemble_seq
                self._enter_stage(nxt_seq[0][0], nxt_seq[0][1], data, on_dock_change)
            else:
                self._enter_stage("RETURN_PARK", 1.05, data, on_dock_change)
            return

        # Idle: start next task if available
        if self.task_queue:
            self.active_task = self.task_queue.pop(0)
            nxt_seq = assemble_seq if self.active_task[0] == "assemble" else disassemble_seq
            self._enter_stage(nxt_seq[0][0], nxt_seq[0][1], data, on_dock_change)

    # ------------------------------------------------------------------
    # Real-Time Control Update (Called Each Sim Step)
    # ------------------------------------------------------------------
    def step_and_apply_control(self, data: mujoco.MjData, dt: float,
                               on_dock_change: Callable[[int, bool], None]):
        """
        Advances the assembly state machine by `dt` seconds and applies gravity-compensated
        PD torques to the large carrier robot joints & parallel gripper fingers in `data.qfrc_applied`.
        """
        if self.stage == "IDLE" and self.task_queue:
            self._advance_stage(data, on_dock_change)

        if self.stage != "IDLE":
            self.stage_t += dt
            u = min(1.0, self.stage_t / self.stage_dur)
            s, vs = _min_jerk(u)
            ds_dt = vs / self.stage_dur

            if self.seg_waypoints is not None:
                self.q_des, self.qd_des = self._eval_waypoints(s, ds_dt)
            self.finger_des = self.finger_start + s * (self.finger_end - self.finger_start)

            if self.stage_t >= self.stage_dur:
                self._advance_stage(data, on_dock_change)
        else:
            self.qd_des[:] = 0.0

        # Apply exact gravity/Coriolis-compensated PD to carrier arm DOFs
        q_cur = np.array([data.qpos[qid] for qid in self.qpos_ids], dtype=np.float64)
        qd_cur = np.array([data.qvel[did] for did in self.dof_ids], dtype=np.float64)
        tau_arm = (
            data.qfrc_bias[self.dof_ids]
            + self.KP_ARM * (self.q_des - q_cur)
            + self.KD_ARM * (self.qd_des - qd_cur)
        )

        # Feedforward gravity compensation for held module mass via TCP Jacobian -> zero droop!
        if self.held_mod_idx is not None:
            grav = np.array(self.model.opt.gravity, dtype=np.float64)
            if np.linalg.norm(grav) > 1e-6:
                m_held = 4.2  # Approximate module mass (kg)
                jacp = np.zeros((3, int(self.model.nv)), dtype=np.float64)
                mujoco.mj_jacSite(self.model, data, jacp, None, self.tcp_site_id)
                J_p = jacp[:, self.dof_ids]
                tau_arm -= J_p.T @ (m_held * grav)

        for i, did in enumerate(self.dof_ids):
            data.qfrc_applied[did] = float(np.clip(tau_arm[i], -1200.0, 1200.0))

        # Apply parallel gripper finger control
        fl_err = self.finger_des - float(data.qpos[self.fl_qpos])
        fr_err = self.finger_des - float(data.qpos[self.fr_qpos])
        data.qfrc_applied[self.fl_dof] = (
            float(data.qfrc_bias[self.fl_dof]) + self.KP_FINGER * fl_err - self.KD_FINGER * float(data.qvel[self.fl_dof])
        )
        data.qfrc_applied[self.fr_dof] = (
            float(data.qfrc_bias[self.fr_dof]) + self.KP_FINGER * fr_err - self.KD_FINGER * float(data.qvel[self.fr_dof])
        )
