"""
Piper multi-task simulation environment: scene construction (build_model),
per-task initial layouts (MultiTask.reset), and success check (task_success).
The 10 task sentences (TASKS) live in tasks.py and are re-exported here.
"""
import os

import gl_select 
import mujoco
import numpy as np

from tasks import TASKS  

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCENE = os.path.join(BASE_DIR, "agilex_piper", "scene.xml")

# ===================== Config =====================
EE_BODY = "link6"                       # last link, carries the gripper
GRASP_SITE_OFFSET = [0.0, 0.0, 0.12]    # offset from link6 to the point between the fingers (IK target)
N_ARM = 6                               # first 6 actuators are the arm joints
GRIPPER_OPEN_IS_HIGH = True             # gripper is open at the high end of its ctrlrange

CONTROL_HZ = 20
IMG_H, IMG_W = 240, 320

CUBE_HALF = 0.025                       # 5 cm cube
CUBE_X_RANGE = (0.18, 0.42)             # x range where IK converges reliably

BASKET_L, BASKET_W, BASKET_H, BASKET_T = 0.26, 0.17, 0.08, 0.008
BASKET_MASS = 0.3
BASKET_POS = (0.28, -0.12)
BASKET_YAW = np.pi / 2                  # long side along world y
BASKET_RGBA = [0.72, 0.58, 0.36, 1]

PLATE_D, PLATE_T = 0.15, 0.006          # diameter, thickness
PLATE_MASS = 0.1
PLATE_POS = (0.28, 0.15)
PLATE_RGBA = [0.10, 0.55, 0.25, 1]

YELLOW_POS = (0.20, 0.33)
YELLOW_RGBA = [0.95, 0.80, 0.10, 1]


def build_model(include_basket=True, include_plate=True):
    spec = mujoco.MjSpec.from_file(SCENE)
    world = spec.worldbody

    world.add_body(name="workspace", pos=[0.30, 0.0, 0.0])

    cube = world.add_body(name="cube", pos=[0.30, -0.08, CUBE_HALF])
    cube.add_freejoint(name="cube_joint")
    cube.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF] * 3,
        rgba=[0.9, 0.1, 0.1, 1],
        mass=0.05,
        friction=[1.5, 0.01, 0.001],
    )

    yellow = world.add_body(name="yellow_cube", pos=[YELLOW_POS[0], YELLOW_POS[1], CUBE_HALF])
    yellow.add_freejoint(name="yellow_cube_joint")
    yellow.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF] * 3,
        rgba=YELLOW_RGBA,
        mass=0.05,
        friction=[1.5, 0.01, 0.001],
    )

    bq = [np.cos(BASKET_YAW / 2), 0, 0, np.sin(BASKET_YAW / 2)]
    if include_basket:
        basket = world.add_body(name="basket", pos=[BASKET_POS[0], BASKET_POS[1], 0], quat=bq)
        basket.add_freejoint(name="basket_joint")
        hx, hy, ht, hh = BASKET_L / 2, BASKET_W / 2, BASKET_T / 2, BASKET_H / 2
        # Floor + 4 walls; the y-walls are shortened so the walls don't overlap at the corners.
        basket_walls = [
            ("bottom", [hx, hy, ht], [0, 0, ht]),
            ("wall_px", [ht, hy, hh], [hx - ht, 0, hh]),
            ("wall_nx", [ht, hy, hh], [-hx + ht, 0, hh]),
            ("wall_py", [hx - 2 * ht, ht, hh], [0, hy - ht, hh]),
            ("wall_ny", [hx - 2 * ht, ht, hh], [0, -hy + ht, hh]),
        ]
        for wname, size, pos in basket_walls:
            basket.add_geom(
                name=f"basket_{wname}", type=mujoco.mjtGeom.mjGEOM_BOX,
                size=size, pos=pos, rgba=BASKET_RGBA,
                friction=[1.0, 0.005, 0.0001], mass=BASKET_MASS / len(basket_walls),
            )

    if include_plate:
        plate = world.add_body(name="plate", pos=[PLATE_POS[0], PLATE_POS[1], 0])
        plate.add_freejoint(name="plate_joint")
        plate.add_geom(
            name="plate_base", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[PLATE_D / 2, PLATE_T / 2, 0], pos=[0, 0, PLATE_T / 2],
            rgba=PLATE_RGBA, mass=PLATE_MASS,
        )

    # fovy matches the vertical FOV of the real camera (D435i).
    world.add_camera(
        name="front_cam",
        pos=[1.1, 0.0, 0.55],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="workspace",
        fovy=43,
    )

    # Wrist camera, tilted ~25 deg down from the gripper axis so the gripper body doesn't occlude blocks.
    ee = spec.body(EE_BODY)
    ee.add_camera(
        name="wrist_cam",
        pos=[-0.0527, 0.0, 0.0279],
        xyaxes=[0, -1, 0, -0.9063, 0, 0.4226],
        fovy=43,
    )
    ee.add_site(name="grasp_site", pos=GRASP_SITE_OFFSET, size=[0.006] * 3, rgba=[0, 1, 0, 1])

    # Extend the "home" keyframe qpos to cover the added freejoints (7 dof each),
    # in the same order they were added; otherwise compile fails with "invalid qpos size".
    home_key = spec.key("home")
    if home_key is not None:
        extra_qpos0 = [
            [0.30, -0.08, CUBE_HALF, 1, 0, 0, 0],                       # cube
            [YELLOW_POS[0], YELLOW_POS[1], CUBE_HALF, 1, 0, 0, 0],      # yellow_cube
        ]
        if include_basket:
            extra_qpos0.append([BASKET_POS[0], BASKET_POS[1], 0] + bq)
        if include_plate:
            extra_qpos0.append([PLATE_POS[0], PLATE_POS[1], 0, 1, 0, 0, 0])
        home_key.qpos = np.concatenate([home_key.qpos] + extra_qpos0)

    return spec.compile()


NO_CONTAINER_TASKS = {9}  # the stacking task has no basket/plate in the scene


def build_model_for_task(task_id):
    has_containers = task_id not in NO_CONTAINER_TASKS
    return build_model(include_basket=has_containers, include_plate=has_containers)


# ===================== Layout sampling =====================
OPEN_X_RANGE = CUBE_X_RANGE
OPEN_Y_RANGE = (-0.28, 0.28)

BASKET_CENTER = (0.30, 0.0)
BASKET_JITTER = 0.03
BLOCK_MIN_SEP = 0.07           # min center distance between blocks
ON_SURFACE_EXCLUDE = 0.06      # exclusion radius around a block already on the plate/basket

# Extra clearance so the open gripper (max width 7.5 cm) doesn't hit basket walls / plate edge.
BLOCK_BASKET_CLEARANCE = 0.09
BLOCK_PLATE_CLEARANCE = 0.05
PLATE_BASKET_CLEARANCE = PLATE_D / 2 + 0.03


def _basket_half_extent():
    # Basket is rotated 90 deg: world-x width = BASKET_W, world-y width = BASKET_L.
    return BASKET_W / 2, BASKET_L / 2


def _clear_of_basket(x, y, bx, by, margin):
    hx, hy = _basket_half_extent()
    return abs(x - bx) > hx + margin or abs(y - by) > hy + margin


def _clear_of_plate(x, y, px, py, margin):
    return np.hypot(x - px, y - py) > PLATE_D / 2 + margin


class SceneSamplingError(Exception):
    """Sampling failed within max_tries; MultiTask.reset() re-draws the whole scene."""


def sample_plate_xy_free(rng, basket_xy, max_tries=200):
    """Sample a plate position anywhere in range that does not overlap the basket."""
    bx, by = basket_xy
    for _ in range(max_tries):
        x = rng.uniform(*OPEN_X_RANGE)
        y = rng.uniform(*OPEN_Y_RANGE)
        if _clear_of_basket(x, y, bx, by, PLATE_BASKET_CLEARANCE):
            return x, y
    raise SceneSamplingError(
        f"sample_plate_xy_free: no plate position clear of basket {basket_xy} "
        f"after {max_tries} tries")


def sample_open_xy(rng, basket_xy, plate_xy, extra_exclude=(), max_tries=200):
    """Sample a free block position. basket_xy/plate_xy may be None (object absent from the scene)."""
    for _ in range(max_tries):
        x = rng.uniform(*OPEN_X_RANGE)
        y = rng.uniform(*OPEN_Y_RANGE)
        if basket_xy is not None and not _clear_of_basket(x, y, *basket_xy, BLOCK_BASKET_CLEARANCE):
            continue
        if plate_xy is not None and not _clear_of_plate(x, y, *plate_xy, BLOCK_PLATE_CLEARANCE):
            continue
        if any(np.hypot(x - ex, y - ey) < rad for (ex, ey), rad in extra_exclude):
            continue
        return x, y
    raise SceneSamplingError(
        f"sample_open_xy: no free position after {max_tries} tries "
        f"(basket_xy={basket_xy}, plate_xy={plate_xy}, extra_exclude={extra_exclude})")


class PiperEnv:
    """Minimal robot + scene wrapper: control stepping, state readout, gripper 0~1 mapping."""

    def __init__(self, model):
        self.m = model
        self.d = mujoco.MjData(model)

        jids = [model.actuator_trnid[i, 0] for i in range(N_ARM)]
        self.arm_qadr = np.array([model.jnt_qposadr[j] for j in jids])
        self.arm_dadr = np.array([model.jnt_dofadr[j] for j in jids])
        # Joint range equals actuator ctrlrange here (arm actuators have gear=1);
        # they may differ for a robot with gear != 1.
        self.arm_range = np.array([model.jnt_range[j] for j in jids])
        self.arm_limited = np.array([model.jnt_limited[j] for j in jids], dtype=bool)

        self.grip_acts = list(range(N_ARM, model.nu))
        lo, hi = model.actuator_ctrlrange[N_ARM]
        self.grip_lo, self.grip_hi = lo, hi

        self.site = model.site("grasp_site").id
        self.cube_qadr = model.jnt_qposadr[model.joint("cube_joint").id]
        self.cube_body_id = model.body("cube").id
        self.n_sub = max(1, round(1.0 / CONTROL_HZ / model.opt.timestep))

    def grip_to_ctrl(self, g):
        """Map gripper value in [0, 1] (1 = open) to the actuator ctrl value."""
        if not GRIPPER_OPEN_IS_HIGH:
            g = 1.0 - g
        return self.grip_lo + g * (self.grip_hi - self.grip_lo)

    def grip_state(self):
        g = (self.d.actuator_length[N_ARM] - self.grip_lo) / (self.grip_hi - self.grip_lo)
        g = float(np.clip(g, 0.0, 1.0))
        return g if GRIPPER_OPEN_IS_HIGH else 1.0 - g

    def step(self, q_cmd, grip):
        self.q_cmd = q_cmd
        self.d.ctrl[:N_ARM] = q_cmd
        self.d.ctrl[self.grip_acts] = self.grip_to_ctrl(grip)
        for _ in range(self.n_sub):
            mujoco.mj_step(self.m, self.d)

    def state(self):
        return np.concatenate([self.d.qpos[self.arm_qadr], [self.grip_state()]]).astype(np.float32)


class MultiTask(PiperEnv):
    def __init__(self, model, task_id):
        super().__init__(model)
        self.task_id = task_id
        self.yellow_qadr = model.jnt_qposadr[model.joint("yellow_cube_joint").id]
        self.yellow_body_id = model.body("yellow_cube").id
        self.cube_dadr = model.jnt_dofadr[model.joint("cube_joint").id]
        self.yellow_dadr = model.jnt_dofadr[model.joint("yellow_cube_joint").id]
        # Basket/plate are absent from the model for the stacking task.
        try:
            self.basket_qadr = model.jnt_qposadr[model.joint("basket_joint").id]
        except KeyError:
            self.basket_qadr = None
        try:
            self.plate_qadr = model.jnt_qposadr[model.joint("plate_joint").id]
        except KeyError:
            self.plate_qadr = None

    def _place(self, qadr, x, y, z, yaw=0.0):
        q = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.d.qpos[qadr:qadr + 3] = [x, y, z]
        self.d.qpos[qadr + 3:qadr + 7] = q

    def body_xy(self, qadr):
        return self.d.qpos[qadr:qadr + 2].copy()

    MAX_SCENE_RETRIES = 20

    def reset(self, rng):
        """Re-draw the whole scene on SceneSamplingError (a new basket/plate pose may free up space);
        the last attempt propagates the exception."""
        for _ in range(self.MAX_SCENE_RETRIES):
            try:
                return self._reset_once(rng)
            except SceneSamplingError:
                continue
        return self._reset_once(rng)

    def _reset_once(self, rng):
        m, d = self.m, self.d
        if m.nkey > 0:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        else:
            mujoco.mj_resetData(m, d)

        if self.basket_qadr is not None:
            bx = BASKET_CENTER[0] + rng.uniform(-BASKET_JITTER, BASKET_JITTER)
            by = BASKET_CENTER[1] + rng.uniform(-BASKET_JITTER, BASKET_JITTER)
            self._place(self.basket_qadr, bx, by, 0.0, yaw=BASKET_YAW)
            basket_xy = (bx, by)
        else:
            basket_xy = None

        tid = self.task_id
        if self.plate_qadr is not None:
            px, py = sample_plate_xy_free(rng, basket_xy)
            self._place(self.plate_qadr, px, py, 0.0, yaw=0.0)
            plate_xy = (px, py)
        else:
            plate_xy = None

        red_yaw = rng.uniform(0, 2 * np.pi)
        # In the stacking task the yellow cube is the base, so keep it axis-aligned.
        yellow_yaw = 0.0 if tid == 9 else rng.uniform(0, 2 * np.pi)
        plate_z = PLATE_T + CUBE_HALF
        basket_z = BASKET_T + CUBE_HALF

        self._plate_block = None
        self._basket_block = None

        if tid in (5, 6):  # one block starts on the plate
            chosen = "red" if rng.uniform() < 0.5 else "yellow"
            ox, oy = sample_open_xy(rng, basket_xy, plate_xy,
                                     extra_exclude=[(plate_xy, ON_SURFACE_EXCLUDE)])
            if chosen == "red":
                self._place(self.cube_qadr, px, py, plate_z, yaw=red_yaw)
                self._place(self.yellow_qadr, ox, oy, CUBE_HALF, yaw=yellow_yaw)
            else:
                self._place(self.yellow_qadr, px, py, plate_z, yaw=yellow_yaw)
                self._place(self.cube_qadr, ox, oy, CUBE_HALF, yaw=red_yaw)
            self._plate_block = chosen
        elif tid in (7, 8):  # one block starts in the basket
            chosen = "red" if rng.uniform() < 0.5 else "yellow"
            ox, oy = sample_open_xy(rng, basket_xy, plate_xy,
                                     extra_exclude=[(basket_xy, ON_SURFACE_EXCLUDE)])
            if chosen == "red":
                self._place(self.cube_qadr, bx, by, basket_z, yaw=red_yaw)
                self._place(self.yellow_qadr, ox, oy, CUBE_HALF, yaw=yellow_yaw)
            else:
                self._place(self.yellow_qadr, bx, by, basket_z, yaw=yellow_yaw)
                self._place(self.cube_qadr, ox, oy, CUBE_HALF, yaw=red_yaw)
            self._basket_block = chosen
        else:
            rx, ry = sample_open_xy(rng, basket_xy, plate_xy)
            yx, yy = sample_open_xy(rng, basket_xy, plate_xy,
                                     extra_exclude=[((rx, ry), BLOCK_MIN_SEP)])
            self._place(self.cube_qadr, rx, ry, CUBE_HALF, yaw=red_yaw)
            self._place(self.yellow_qadr, yx, yy, CUBE_HALF, yaw=yellow_yaw)

        d.ctrl[:N_ARM] = d.qpos[self.arm_qadr]
        d.ctrl[self.grip_acts] = self.grip_to_ctrl(1.0)
        mujoco.mj_forward(m, d)
        self.q_cmd = d.qpos[self.arm_qadr].copy()
        self.basket_xy = np.array(basket_xy) if basket_xy is not None else None
        self.plate_xy = np.array(plate_xy) if plate_xy is not None else None

    def source_dest_list(self):
        """Return [(qadr, dadr, body_id, dest_kind), ...] for this episode.

        Destinations are given as a kind (basket / plate / stack_on_yellow), not coordinates:
        they can be pushed by the arm, so task_success reads their *current* pose.
        """
        tid = self.task_id
        red = (self.cube_qadr, self.cube_dadr, self.cube_body_id)
        yellow = (self.yellow_qadr, self.yellow_dadr, self.yellow_body_id)

        if tid == 0:
            return [(*red, "basket")]
        if tid == 1:
            return [(*yellow, "plate")]
        if tid == 2:
            return [(*red, "plate")]
        if tid == 3:
            return [(*yellow, "basket")]
        if tid == 4:
            return [(*red, "basket"), (*yellow, "plate")]
        if tid in (5, 6):
            on_plate = red if self._plate_block == "red" else yellow
            other = yellow if self._plate_block == "red" else red
            src = on_plate if tid == 5 else other
            return [(*src, "basket")]
        if tid in (7, 8):
            in_basket = red if self._basket_block == "red" else yellow
            other = yellow if self._basket_block == "red" else red
            src = in_basket if tid == 7 else other
            return [(*src, "plate")]
        if tid == 9:
            return [(*red, "stack_on_yellow")]
        raise ValueError(f"unknown task_id {tid}")


# Height bounds for a block resting at its destination (the floor bound filters out clipping glitches).
HEIGHT_FLOOR = -0.02
HEIGHT_CEIL = 0.05


def _dest_pos(task, dest_kind):
    """Return the destination's current (xy, reference_z); reference_z is only used for stacking."""
    if dest_kind == "basket":
        return task.d.qpos[task.basket_qadr:task.basket_qadr + 2], None
    if dest_kind == "plate":
        return task.d.qpos[task.plate_qadr:task.plate_qadr + 2], None
    if dest_kind == "stack_on_yellow":
        pos = task.d.qpos[task.yellow_qadr:task.yellow_qadr + 3]
        return pos[:2], pos[2] + 2 * CUBE_HALF  # current yellow-cube height + one cube height
    raise ValueError(f"unknown dest_kind {dest_kind}")


def _dest_ok(dest_kind, pos, dest_xy, dest_z):
    dx, dy = pos[0] - dest_xy[0], pos[1] - dest_xy[1]
    if dest_kind == "basket":
        hx, hy = _basket_half_extent()
        return abs(dx) < hx - 0.01 and abs(dy) < hy - 0.01 and HEIGHT_FLOOR < pos[2] < HEIGHT_CEIL
    if dest_kind == "plate":
        return np.hypot(dx, dy) < PLATE_D / 2 - 0.015 and HEIGHT_FLOOR < pos[2] < HEIGHT_CEIL
    if dest_kind == "stack_on_yellow":
        # Within one cube side horizontally: resting on the edge still counts.
        return np.hypot(dx, dy) < 2 * CUBE_HALF and abs(pos[2] - dest_z) < 0.015
    raise ValueError(f"unknown dest_kind {dest_kind}")


def task_success(task, src_dest_list):
    """True if the gripper is open and every moved block is at its destination right now.

    Only the final position matters (carried or pushed). The caller
    (evaluate_multitask.py) requires this to hold for several consecutive steps.
    """
    if task.grip_state() <= 0.5:
        return False
    for qadr, _dadr, _bid, dest_kind in src_dest_list:
        pos = task.d.qpos[qadr:qadr + 3]
        dest_xy, dest_z = _dest_pos(task, dest_kind)
        if not _dest_ok(dest_kind, pos, dest_xy, dest_z):
            return False
    return True