"""Scripted IK expert that reproduces the released demos' time-scripted pick-and-place.

Reverse-engineered from piper_data (see docs/CONSTRAINTS.md section E and tools/inspect_demos.py):
  one pick-place = 187 control steps (task 4 = two of them back to back):
    t   0- 38  approach: start pose -> above the source block (z=Z_HIGH), orientation -> top-down, yaw psi
    t  38- 64  descend to the block centre
    t  64- 75  hold, gripper close ramp (CLOSE_RAMP, identical in every demo)
    t  75-101  lift to Z_HIGH
    t 101-136  move above the destination
    t 136-156  descend to destination rest height + PLACE_DROP
    t 156-166  hold, gripper open ramp (OPEN_RAMP)
    t 166-186  retreat up to Z_HIGH
  Cartesian smoothstep interpolation of the grasp site + quaternion slerp, solved per step by damped
  least squares IK (warm-started, joint-limit clipped, orientation weight 0.015 so that position wins
  where joint 5 saturates at the high waypoints, like the original).
  Fidelity on the 9 reproducible seed-0 scenes (task 4 ep0 is not seed 0): 9/9 success, first success
  at step 161 as in the demos, grasp/place points within 0.1 mm, mean site deviation ~4 mm,
  mean joint deviation 0.018 rad (the demos' own tracking error is 0.02 rad).
  Gripper x-axis yaw psi = block yaw shifted by k*pi/2 into [3pi/4, 5pi/4).

Usage (library):
    ex = ScriptedExpert(task); ex.reset()            # after task.reset(rng)
    for t in range(ex.T): a = ex.act(t, task.state()); task.step(a[:6], a[6])
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco
import numpy as np

import env

CLOSE_RAMP = np.array([1.0000000e+00, 9.8032409e-01, 9.0770745e-01, 7.6587820e-01, 5.6731719e-01,
                       3.5391662e-01, 1.7695831e-01, 6.6564180e-02, 1.7257379e-02, 2.6964655e-03,
                       1.9973819e-04, 3.9300339e-06], dtype=np.float32)          # t = 64..75
OPEN_RAMP = np.array([0.0, 0.028, 0.129088, 0.31720498, 0.5575488, 0.77877444, 0.9221286,
                      0.98317975, 0.9982507, 0.999951], dtype=np.float32)          # t = 156..165
Z_HIGH = 0.15
Z_HIGH_STACK = 0.20      # task 9 carries/retreats higher above the yellow block (measured 0.203 in the demos)
PLACE_DROP = 0.03
EP_LEN = 187
# (start, end, kind) segments of one pick-place; action[t] for t in (start, end] follows the segment
SEGMENTS = [(0, 38, "approach"), (38, 64, "descend"), (64, 75, "close"), (75, 101, "lift"),
            (101, 136, "move"), (136, 156, "place_descend"), (156, 166, "open"), (166, 186, "retreat")]


def smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def mat2quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def quat2mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def slerp(q0, q1, s):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(np.clip(d, -1, 1))
    return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


def topdown_R(psi):
    """Site frame with z pointing down and x-axis at world yaw psi."""
    x = np.array([np.cos(psi), np.sin(psi), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def block_yaw(qpos7):
    w, x, y, z = qpos7[3:7]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def grip_yaw(theta):
    """Block yaw -> gripper x-axis yaw in [3pi/4, 5pi/4) (cube symmetry pi/2)."""
    lo = 0.75 * np.pi
    return lo + np.mod(theta - lo, 0.5 * np.pi)


class IK:
    def __init__(self, task, w_ori=0.3, damping=1e-4, iters=60, tol=1e-6, point_offset=0.0):
        """point_offset: IK position point = grasp site moved this far *up* the site z-axis
        (0 = grasp site, 0.12 = link6 origin). Targets are converted consistently."""
        self.off = point_offset
        self.m = task.m
        self.d = mujoco.MjData(task.m)
        self.qadr, self.dadr, self.site = task.arm_qadr, task.arm_dadr, task.site
        self.lo, self.hi = task.arm_range[:, 0], task.arm_range[:, 1]
        self.w, self.lam, self.iters, self.tol = w_ori, damping, iters, tol
        self.body = self.m.site_bodyid[self.site]
        self.jp = np.zeros((3, self.m.nv))
        self.jr = np.zeros((3, self.m.nv))

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, q0, p_t, R_t, w=None):
        w = self.w if w is None else w
        q = np.clip(np.asarray(q0, dtype=np.float64).copy(), self.lo, self.hi)
        for _ in range(self.iters):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            R = self.d.site_xmat[self.site].reshape(3, 3)
            p = self.d.site_xpos[self.site] - self.off * R[:, 2]
            ep = (p_t - self.off * R_t[:, 2]) - p
            eo = 0.5 * (np.cross(R[:, 0], R_t[:, 0]) + np.cross(R[:, 1], R_t[:, 1]) + np.cross(R[:, 2], R_t[:, 2]))
            mujoco.mj_jac(self.m, self.d, self.jp, self.jr, p, self.body)
            J = np.vstack([self.jp[:, self.dadr], w * self.jr[:, self.dadr]])
            e = np.concatenate([ep, w * eo])
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam * np.eye(6), e)
            q_new = np.clip(q + dq, self.lo, self.hi)
            if np.abs(q_new - q).max() < self.tol:
                q = q_new
                break
            q = q_new
        return q


class ScriptedExpert:
    def __init__(self, task, start_from="command", w_ori=0.015, w_ori_low=0.001, point_offset=0.0,
                 z_high_stack=Z_HIGH_STACK, yaw_shift=0.0):
        """w_ori_low: orientation weight reached at the bottom of the descend / place_descend segments
        (and kept during the gripper holds), so the grasp/place *position* is met exactly even where
        joint 5 saturates (far reach). yaw_shift: added to the yaw rule (fallback strategy pi/2)."""
        self.task = task
        self.w_hi, self.w_lo = w_ori, w_ori_low
        self.yaw_shift = yaw_shift
        self.ik = IK(task, w_ori=w_ori, point_offset=point_offset)
        self.z_high_stack = z_high_stack
        self.start_from = start_from
        self.n_pp = 2 if task.task_id == 4 else 1
        self.T = EP_LEN * self.n_pp

    # ---- scene queries (current poses) ----
    def _pairs(self):
        return self.task.source_dest_list()

    def _dest_target(self, dest_kind):
        t, d = self.task, self.task.d
        if dest_kind == "basket":
            xy = d.qpos[t.basket_qadr:t.basket_qadr + 2].copy()
            z = env.BASKET_T + env.CUBE_HALF + PLACE_DROP
        elif dest_kind == "plate":
            xy = d.qpos[t.plate_qadr:t.plate_qadr + 2].copy()
            z = env.PLATE_T + env.CUBE_HALF + PLACE_DROP
        elif dest_kind == "stack_on_yellow":
            pos = d.qpos[t.yellow_qadr:t.yellow_qadr + 3]
            xy = pos[:2].copy()
            z = float(pos[2]) + 2 * env.CUBE_HALF + PLACE_DROP
        else:
            raise ValueError(dest_kind)
        return np.array([xy[0], xy[1], z])

    def reset(self):
        self.q_prev = None
        self.seg = None          # (k_pp, seg_idx)
        self.pairs = self._pairs()
        self.psi = None

    def _seg_end_pose(self, k, kind):
        qadr, _dadr, _bid, dest_kind = self.pairs[k]
        d = self.task.d
        blk = d.qpos[qadr:qadr + 7].copy()
        if kind in ("approach", "descend"):
            if kind == "approach" or self.psi is None:
                self.psi = grip_yaw(block_yaw(blk)) + self.yaw_shift
            self.grasp = blk[:3].copy()
            p = self.grasp.copy()
            if kind == "approach":
                p[2] = Z_HIGH
            return p, topdown_R(self.psi)
        if kind == "close":
            return self.grasp.copy(), topdown_R(self.psi)
        if kind == "lift":
            return np.array([self.grasp[0], self.grasp[1], Z_HIGH]), topdown_R(self.psi)
        zh = self.z_high_stack if (dest_kind == "stack_on_yellow" and self.z_high_stack) else Z_HIGH
        if kind in ("move", "place_descend"):
            self.place = self._dest_target(dest_kind)
            p = self.place.copy()
            if kind == "move":
                p[2] = zh
            return p, topdown_R(self.psi)
        if kind == "open":
            return self.place.copy(), topdown_R(self.psi)
        if kind == "retreat":
            return np.array([self.place[0], self.place[1], zh]), topdown_R(self.psi)
        raise ValueError(kind)

    def grip(self, t):
        tl = t % EP_LEN
        if tl <= 64:
            return 1.0
        if tl <= 75:
            return float(CLOSE_RAMP[tl - 64])
        if tl < 156:
            return 0.0
        if tl <= 165:
            return float(OPEN_RAMP[tl - 156])
        return 1.0

    def act(self, t, state):
        """Expert action (7,) for control step t given the current measured state (7,)."""
        k, tl = divmod(t, EP_LEN)
        q_meas = np.asarray(state[:6], dtype=np.float64)
        if self.q_prev is None:
            self.q_prev = q_meas.copy()
        # which segment: action[t] for t in (s, e] belongs to segment (s, e]; t=0 belongs to the first
        si = 0
        for i, (s, e, _) in enumerate(SEGMENTS):
            if tl > s:
                si = i
        s, e, kind = SEGMENTS[si]
        if self.seg != (k, si):
            self.seg = (k, si)
            if self.start_from == "actual" or self.q_prev is None:
                self.p0, self.R0 = self.ik.fk(q_meas)
            else:
                self.p0, self.R0 = self.ik.fk(self.q_prev)
            self.p1, self.R1 = self._seg_end_pose(k, kind)
            self.q0q, self.q1q = mat2quat(self.R0), mat2quat(self.R1)
        u = 1.0 if e == s else (tl - s) / (e - s)
        if tl == 0:
            u = 0.0
        sv = smoothstep(u)
        p = self.p0 + sv * (self.p1 - self.p0)
        R = quat2mat(slerp(self.q0q, self.q1q, sv))
        if kind in ("descend", "place_descend"):
            w = self.w_hi + sv * (self.w_lo - self.w_hi)
        elif kind in ("close", "open"):
            w = self.w_lo
        elif kind in ("lift", "retreat"):
            w = self.w_lo + sv * (self.w_hi - self.w_lo)
        else:
            w = self.w_hi
        q = self.ik.solve(self.q_prev, p, R, w=w)
        self.q_prev = q
        return np.concatenate([q, [self.grip(t)]]).astype(np.float32)


# ---------------------------------------------------------------------------------------------------
# PlanExpert: (re)plans the remaining pick-place(s) from the *current* measured state.
# Used for recovery data (tools/gen_recovery.py): the scene is first corrupted (pushed arm, missed
# grasp, dropped block ...), then the remaining task is planned as a queue of the same segment kinds as
# the nominal timeline. Segments starting at a nominal waypoint get the nominal duration (descend from
# Z_HIGH = 26 steps etc.), others a duration proportional to the distance / rotation to cover.
# ---------------------------------------------------------------------------------------------------
NOM_DUR = {"approach": 38, "descend": 26, "close": 11, "lift": 26, "move": 35, "place_descend": 20,
           "open": 10, "retreat": 20, "rise": 26}
# metres per step such that a nominal-length move takes ~ its nominal duration (ceil(d/v) + 4 steps)
SPEED = {"approach": 0.0075, "move": 0.0075, "descend": 0.125 / 22, "lift": 0.125 / 22, "rise": 0.125 / 22,
         "place_descend": 0.089 / 16, "retreat": 0.089 / 16}
ROT_SPEED = 0.05   # rad per step


def block_face_yaw(qpos7):
    """Yaw of the cube's most horizontal local axis (= block_yaw for an upright cube; also correct for a
    cube resting on a side face, where the local x axis may be vertical)."""
    R = quat2mat(np.asarray(qpos7[3:7], dtype=np.float64))
    i = int(np.argmin(np.abs(R[2, :])))
    return float(np.arctan2(R[1, i], R[0, i]))


def site_yaw(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def rot_angle(R0, R1):
    c = (np.trace(R0.T @ R1) - 1.0) / 2.0
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


class PlanExpert:
    def __init__(self, task, w_ori=0.015, w_ori_low=0.001, z_high_stack=Z_HIGH_STACK, yaw_shift=0.0):
        self.task = task
        self.w_hi, self.w_lo = w_ori, w_ori_low
        self.ik = IK(task, w_ori=w_ori)
        self.z_high_stack = z_high_stack
        self.yaw_shift = yaw_shift
        self.pairs = task.source_dest_list()
        self.queue = []
        self.cur = None
        self.q_prev = None
        self.psi = None
        self.grasp = None
        self.place = None
        self.k = 0

    # ---- helpers
    def _zh(self, k):
        return self.z_high_stack if (self.pairs[k][3] == "stack_on_yellow" and self.z_high_stack) else Z_HIGH

    def _block(self, k):
        qadr = self.pairs[k][0]
        return self.task.d.qpos[qadr:qadr + 7].copy()

    def _dest(self, k):
        return ScriptedExpert._dest_target(self, self.pairs[k][3])

    # ---- planning
    def plan(self, state, k, stage):
        """stage: 'pick' (block k not in hand), 'carry' (block k in hand), 'done' (block k placed).
        Builds the queue for pair k and all following pairs."""
        q = np.asarray(state[:6], dtype=np.float64)
        g = float(state[6])
        self.q_prev = q.copy()
        p, R = self.ik.fk(q)
        self.queue = []
        self.k = k
        if stage == "carry":
            self.psi = site_yaw(R)
            dest = self._dest(k)
            if np.hypot(*(p[:2] - dest[:2])) < 0.02 and p[2] < self._zh(k):
                # already descending onto the destination: continue the place (as the nominal demos do)
                self.queue += [("place_descend", k), ("open", k), ("retreat", k)]
            else:
                if p[2] < self._zh(k) - 0.02:
                    self.queue.append(("rise_carry", k))
                self.queue += [("move", k), ("place_descend", k), ("open", k), ("retreat", k)]
        elif stage == "done":
            self.psi = site_yaw(R)
            self.place = p.copy()
            if p[2] < self._zh(k) - 0.02:
                self.queue.append(("retreat_here", k))
        else:  # pick
            if g < 0.9:
                self.queue.append(("open_hold", k))
            blk = self._block(k)
            low = p[2] < 0.08
            # aligned = above the block (xy) AND already at the grasp yaw (a large wrist rotation next to the
            # block could knock it; rotate at Z_HIGH instead)
            psi_t = grip_yaw(block_face_yaw(blk)) + self.yaw_shift
            dpsi = abs((psi_t - site_yaw(R) + np.pi) % (2 * np.pi) - np.pi)
            # ... and not hanging at the wrist-joint-4 limit: from there the clipped IK stalls exactly like the
            # policy does (far-reach scenes), so go back up and redo the nominal Z_HIGH -> descend path
            lo4, hi4 = self.task.arm_range[4]
            m4 = min(q[4] - lo4, hi4 - q[4])
            aligned = np.hypot(*(p[:2] - blk[:2])) < 0.012 and dpsi < 0.35 and m4 > 0.02
            if low and not aligned:
                self.queue.append(("rise", k))
            if low and aligned:
                self.queue += [("descend", k)]
            else:
                self.queue += [("approach", k), ("descend", k)]
            self.queue += [("close", k), ("lift", k), ("move", k), ("place_descend", k), ("open", k),
                           ("retreat", k)]
        for kk in range(k + 1, len(self.pairs)):
            self.queue += [("approach", kk), ("descend", kk), ("close", kk), ("lift", kk), ("move", kk),
                           ("place_descend", kk), ("open", kk), ("retreat", kk)]
        self.g_start = g
        self.carrying = stage == "carry"
        self.cur = None
        self.prev_name = None

    def _target(self, name, k, p0, R0):
        """(kind, p1, R1) for the segment starting now (scene read at segment start, like ScriptedExpert)."""
        if name == "open_hold":
            return "open", p0.copy(), R0.copy()
        if name == "rise":
            return "rise", np.array([p0[0], p0[1], Z_HIGH]), topdown_R(site_yaw(R0))
        if name == "rise_carry":
            return "lift", np.array([p0[0], p0[1], self._zh(k)]), topdown_R(self.psi)
        if name == "retreat_here":
            return "retreat", np.array([p0[0], p0[1], self._zh(k)]), topdown_R(self.psi)
        if name in ("approach", "descend"):
            blk = self._block(k)
            if name == "approach" or self.psi is None or self.grasp_k != k:
                self.psi = grip_yaw(block_face_yaw(blk)) + self.yaw_shift
            self.grasp, self.grasp_k = blk[:3].copy(), k
            pp = self.grasp.copy()
            if name == "approach":
                pp[2] = Z_HIGH
            return name, pp, topdown_R(self.psi)
        if name == "close":
            return "close", self.grasp.copy(), topdown_R(self.psi)
        if name == "lift":
            return "lift", np.array([self.grasp[0], self.grasp[1], Z_HIGH]), topdown_R(self.psi)
        zh = self._zh(k)
        if name in ("move", "place_descend"):
            self.place = self._dest(k)
            pp = self.place.copy()
            if name == "move":
                pp[2] = zh
            return name, pp, topdown_R(self.psi)
        if name == "open":
            return "open", self.place.copy(), topdown_R(self.psi)
        if name == "retreat":
            return "retreat", np.array([self.place[0], self.place[1], zh]), topdown_R(self.psi)
        raise ValueError(name)

    grasp_k = -1
    prev_name = None
    # (previous queue item, this queue item) pairs that are consecutive in the nominal timeline: such a
    # segment starts at its nominal waypoint and gets exactly the nominal duration (same labels as the
    # released demos from the same state). Only segments starting from a corrupted state are sized by
    # distance / rotation.
    NOMINAL_FOLLOW = {("close", "lift"), ("lift", "move"), ("move", "place_descend"), ("open", "retreat"),
                      ("approach", "descend"), ("retreat", "approach")}

    def _duration(self, name, kind, p0, p1, R0, R1):
        if kind in ("close", "open"):
            return NOM_DUR[kind]
        if (self.prev_name, name) in self.NOMINAL_FOLLOW:
            return NOM_DUR[kind]
        d = max(np.linalg.norm(p1 - p0) / SPEED[kind], rot_angle(R0, R1) / ROT_SPEED)
        return int(np.clip(np.ceil(d - 1e-3) + 4, 8, NOM_DUR[kind] + 12))

    @property
    def done(self):
        return self.cur is None and not self.queue

    def act(self, state):
        """Next action (7,) or None when the plan is finished. Also sets self.seg_info=(kind, i, dur)."""
        if self.cur is None or self.cur["i"] >= self.cur["dur"]:
            if self.cur is not None:
                self._finish(self.cur)
            if not self.queue:
                self.cur = None
                return None
            name, k = self.queue.pop(0)
            p0, R0 = self.ik.fk(self.q_prev)
            kind, p1, R1 = self._target(name, k, p0, R0)
            dur = self._duration(name, kind, p0, p1, R0, R1)
            self.prev_name = name
            g0 = float(state[6]) if name == "open_hold" else (1.0 if kind == "open" else 0.0)
            self.cur = dict(name=name, kind=kind, k=k, p0=p0, p1=p1, q0=mat2quat(R0), q1=mat2quat(R1),
                            dur=dur, i=0, g0=g0)
        c = self.cur
        c["i"] += 1
        u = c["i"] / c["dur"]
        sv = smoothstep(u)
        p = c["p0"] + sv * (c["p1"] - c["p0"])
        R = quat2mat(slerp(c["q0"], c["q1"], sv))
        kind = c["kind"]
        if kind in ("descend", "place_descend"):
            w = self.w_hi + sv * (self.w_lo - self.w_hi)
        elif kind in ("close", "open"):
            w = self.w_lo if c["name"] != "open_hold" else self.w_hi
        elif kind in ("lift", "retreat"):
            w = self.w_lo + sv * (self.w_hi - self.w_lo)
        else:
            w = self.w_hi
        q = self.ik.solve(self.q_prev, p, R, w=w)
        self.q_prev = q
        self.seg_info = (kind, c["i"], c["dur"], c["name"])
        return np.concatenate([q, [self._grip(c)]]).astype(np.float32)

    def _grip(self, c):
        i, kind, name = c["i"], c["kind"], c["name"]
        if kind == "close":
            return float(CLOSE_RAMP[i]) if i < len(CLOSE_RAMP) else 0.0
        if kind == "open":
            r = float(OPEN_RAMP[i]) if i < len(OPEN_RAMP) else 1.0
            g0 = c["g0"] if name == "open_hold" else 0.0
            return g0 + (1.0 - g0) * r
        if self.carrying:
            return 0.0
        return 1.0

    def _finish(self, c):
        if c["kind"] == "close":
            self.carrying = True
        elif c["kind"] == "open" and c["name"] != "open_hold":
            self.carrying = False


# ---------------------------------------------------------------------------------------------------
# TILT-R (task-4 far-reach fix, 2026-11-30). Analysis: every task-4 failure of S7 stalls with a finger on
# the block top ~4 cm above the grasp point, wrist joint 4 saturated: the canonical top-down descend has no
# joint-4 margin at far reach (the clipped DLS trades orientation for position), so tiny policy errors jam,
# and the old PlanExpert rule (rise to Z_HIGH when the margin is <= 0.02) labelled near-identical states
# 'up' while the nominal data says 'down' -> oscillation. Fix: tilt the tool about the finger-closing axis
# (site y), leaning outward, by the smallest beta that restores a joint-4 margin >= m_req during the
# descend. beta = 0 exactly where the canonical descend already keeps the margin (labels bit-identical).
# ---------------------------------------------------------------------------------------------------
TILT_Z_CHK = 0.10      # the margin is required below this height
TILT_M_REQ = 0.08
TILT_BETA_MAX = 0.4


def Ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def R_tilt(psi, beta, p):
    """top-down frame at yaw psi tilted by beta about its own y axis (finger closing axis), with the tool
    z axis leaning radially outward (away from the robot base) at position p."""
    R = topdown_R(psi)
    if beta == 0:
        return R
    rad = np.array([p[0], p[1], 0.0]) / max(1e-9, np.hypot(p[0], p[1]))
    Rp, Rm = R @ Ry(beta), R @ Ry(-beta)
    return Rp if Rp[:, 2] @ rad >= Rm[:, 2] @ rad else Rm


def _descend_margin(ik, task, q, p0, R0, p1, R1, n, w_hi, w_lo):
    """Perfect-tracking dry run of a smoothstep descend p0->p1 (n steps, w schedule w_hi->w_lo):
    min joint-4 margin below TILT_Z_CHK, or -1 if the end point is missed by > 2 mm."""
    lo4, hi4 = task.arm_range[4]
    q0q, q1q = mat2quat(R0), mat2quat(R1)
    m = 9.0
    for i in range(1, n + 1):
        sv = smoothstep(i / n)
        p = p0 + sv * (p1 - p0)
        q = ik.solve(q, p, quat2mat(slerp(q0q, q1q, sv)), w=w_hi + sv * (w_lo - w_hi))
        if p[2] < TILT_Z_CHK:
            m = min(m, min(q[4] - lo4, hi4 - q[4]))
    pf, _ = ik.fk(q)
    return m if np.linalg.norm(pf - p1) <= 2e-3 else -1.0


def _bisect_beta(f, beta_max, m_req):
    """smallest beta in [0, beta_max] with f(beta) >= m_req (7-step bisection); beta_max if none."""
    if f(0.0) >= m_req:
        return 0.0
    a, b = 0.0, beta_max
    if f(b) < m_req:
        return b
    for _ in range(7):
        c = 0.5 * (a + b)
        if f(c) >= m_req:
            b = c
        else:
            a = c
    return b


def scene_beta(ik, task, q, blk, psi, w_hi, w_lo, beta_max=TILT_BETA_MAX, m_req=TILT_M_REQ):
    """beta* for grasping block blk at yaw psi: kinematic dry run of the nominal approach (38 steps from q to
    Z_HIGH above the block, top-down) followed by the 26-step descend; smallest tilt whose descend keeps a
    joint-4 margin >= m_req below TILT_Z_CHK. The approach end pose barely depends on q, so beta* is
    (nearly) a function of the scene only."""
    q = np.asarray(q, dtype=np.float64).copy()
    p_hi = blk[:3].copy()
    p_hi[2] = Z_HIGH
    p0, R0 = ik.fk(q)
    q0q, q1q = mat2quat(R0), mat2quat(topdown_R(psi))
    for i in range(1, 39):
        sv = smoothstep(i / 38)
        q = ik.solve(q, p0 + sv * (p_hi - p0), quat2mat(slerp(q0q, q1q, sv)), w=w_hi)
    pa, Ra = ik.fk(q)
    f = lambda b: _descend_margin(ik, task, q.copy(), pa, Ra, blk[:3].copy(), R_tilt(psi, b, blk), 26, w_hi, w_lo)
    return _bisect_beta(f, beta_max, m_req)


class TiltGraspExpert(ScriptedExpert):
    """ScriptedExpert whose descend/close orientation is tilted by beta* (chosen at the approach start from a
    kinematic dry run of approach(38) + descend(26) from the current command). Approach, lift, move, place,
    retreat stay top-down; grasp yaw always canonical (no pi/2 fallback)."""

    def __init__(self, task, m_req=TILT_M_REQ, beta_max=TILT_BETA_MAX, **kw):
        super().__init__(task, **kw)
        self.m_req, self.beta_max = m_req, beta_max
        self.kik = IK(task, w_ori=self.w_hi)
        self.betas = []

    def _choose_beta(self, blk):
        return scene_beta(self.kik, self.task, self.q_prev.copy(), blk, self.psi, self.w_hi, self.w_lo,
                          self.beta_max, self.m_req)

    def _seg_end_pose(self, k, kind):
        p, R = super()._seg_end_pose(k, kind)
        if kind == "approach":
            qadr = self.pairs[k][0]
            self.blk = self.task.d.qpos[qadr:qadr + 7].copy()
            self.beta = self._choose_beta(self.blk)
            self.betas.append((k, float(self.beta)))
        elif kind in ("descend", "close"):
            R = R_tilt(self.psi, self.beta, self.blk)
        return p, R


class TiltPlanExpert(PlanExpert):
    """PlanExpert for TILT-R labels: (i) pick stage, low (< Z_HIGH - 0.01), within 4 cm of the block and
    within 0.35 rad of the grasp yaw -> a single direct descend (>= 16 steps; no rise / re-approach, no
    joint-4 rule), (ii) an air grasp (gripper closed on nothing) -> open_hold then (i); every descend/close
    uses R_tilt with the scene's beta* (scene_beta, identical to TiltGraspExpert's choice)."""
    XY_FUNNEL = 0.04

    def __init__(self, task, m_req=TILT_M_REQ, beta_max=TILT_BETA_MAX, **kw):
        super().__init__(task, **kw)
        self.m_req, self.beta_max = m_req, beta_max
        self.kik = IK(task, w_ori=self.w_hi)
        self.beta, self.blkt = 0.0, None
        self.betas = []

    def plan(self, state, k, stage):
        super().plan(state, k, stage)
        self.rule = "default"
        if stage != "pick" or not self.queue:
            return
        q = np.asarray(state[:6], dtype=np.float64)
        p, R = self.ik.fk(q)
        blk = self._block(k)
        psi_t = grip_yaw(block_face_yaw(blk)) + self.yaw_shift
        dpsi = abs((psi_t - site_yaw(R) + np.pi) % (2 * np.pi) - np.pi)
        if p[2] < Z_HIGH - 0.01 and np.hypot(*(p[:2] - blk[:2])) < self.XY_FUNNEL and dpsi < 0.35:
            i = 1 if self.queue[0][0] == "open_hold" else 0
            j = i
            while j < len(self.queue) and self.queue[j][0] in ("rise", "approach", "descend"):
                j += 1
            self.queue = self.queue[:i] + [("descend", k)] + self.queue[j:]
            self.rule = "direct"

    def _target(self, name, k, p0, R0):
        kind, p1, R1 = super()._target(name, k, p0, R0)
        if name == "descend":
            blk = self._block(k)
            self.blkt = blk
            # beta* is a function of the scene (block pose + grasp yaw), computed exactly as TiltGraspExpert
            # does (dry run: approach to Z_HIGH above the block, then the 26-step descend) -- NOT from the
            # current, possibly saturated low configuration (that made every low re-plan pick beta_max).
            self.beta = scene_beta(self.kik, self.task, self.q_prev.copy(), blk, self.psi, self.w_hi, self.w_lo,
                                   self.beta_max, self.m_req)
            self.betas.append((k, float(self.beta)))
            R1 = R_tilt(self.psi, self.beta, blk)
        elif name == "close" and self.blkt is not None:
            R1 = R_tilt(self.psi, self.beta, self.blkt)
        return kind, p1, R1

    def _duration(self, name, kind, p0, p1, R0, R1):
        d = super()._duration(name, kind, p0, p1, R0, R1)
        if name == "descend" and self.prev_name in (None, "open_hold"):
            d = max(d, 16)
        return d
