"""Seeing walker (v65, 2026-12-09): the walking brain also gets the head's 8x8 distance sensor, and learns to walk
around furniture without touching it. Owner's wish: "it should continuously walk round without bumping into things",
inside the walking brain itself (a separate test brain first).

Task Mjlab-Wander-MicroDuck = Mjlab-VelocityBack-MicroDuck (train_walk_back.py, same env vars) plus:
  * a furniture field (8 x 8 m, walls round it; chairs, tables, stools, boxes, bins, wall pieces on a jittered 1 m
    grid, ~25% empty cells) next to an open floor area (30% of ducks start there, so ordinary walking is kept);
    all ducks share it in separate physics worlds (they never touch each other);
  * ACTOR INPUT +16 after the usual 61: distance sensor (VL53L5CX-like 8x8, 45 deg, on the 'tof' head site),
    min over the top 4 rows and the bottom 4 rows for each of the 8 columns (left -> right), metres, capped at 2.0
    ("nothing there" = 2.0). Updated at 15 Hz like the real sensor, with noise and 2% dropped zones.
    -> the exported ONNX takes [1, 77]: 0..60 exactly as today, 61..76 the sensor. NOT loadable by the stock daemon.
  * rewards: furn_touch (any part of the duck touching furniture, WANDER_TOUCH_W, default -20 per s),
    furn_near (closer than WANDER_NEAR_D, default 40 cm, ahead; v66 turn_away pays turning to the open side, WANDER_NEAR_W, default -3), and when the way ahead is blocked
    (< 60 cm) the speed/turn tracking rewards are faded out and replaced by "keep moving" (any direction),
    so obeying "walk forward" never means walking into a chair.
Keep WALK_ROUGH=0 (flat floor: every duck shares one room at the origin, env_spacing 0).
Warm start: grow a walk checkpoint with grow_inputs.py (adds 16 zero-weight inputs) and --agent.resume it.

Extra entry point, the room test (no training):
  python train_seeing_wander.py --eval <brain77.onnx> <label> [--room field|apartment|open] [--seed 2] [--ducks 64]
         [--secs 180] [--cmd 0.2,0,0] [--video 40]
  field = a NEW random furniture layout (seed 2 by default; training used seed 1); apartment = the static furniture
  of Pollen's apartment.xml (floors/rugs/stairs left out); open = empty floor (flat-walking check).
  Prints bumps per duck-minute, ducks never bumping, falls, metres walked, forward speed, stuck windows.
"""
import copy, math, os, sys
import numpy as np
import torch
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_walk_back as wb  # noqa: E402  (registers Mjlab-VelocityBack-MicroDuck, gives _make/_RL)

from mjlab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg  # noqa: E402
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul  # noqa: E402
from mjlab_microduck.tasks import MicroduckOnPolicyRunner  # noqa: E402

FURN_GROUP = 5
MAXD = 2.0
TOF_ROWS = TOF_COLS = 8
TOF_SUB = int(os.getenv("WANDER_TOF_SUB", "4"))   # v65d: SUB x SUB rays per zone, nearest kept (like the real zone; one ray per zone missed thin chair legs)
N_TOF_FEATS = 2 * TOF_COLS
FIELD_HALF = 4.0
OPEN_CENTRE = (30.0, 0.0)
OPEN_FRAC = float(os.getenv("WANDER_OPEN_FRAC", "0.3"))
APARTMENT_XML = os.path.expanduser("~/microduck_rl/src/mjlab_microduck/robot/microduck/apartment.xml")


# ------------------------------------------------------------------ furniture
def build_field(seed: int):
    """Returns a list of geoms: dict(name, type 'box'|'cylinder', pos, size, yaw)."""
    rng = np.random.default_rng(seed)
    G = []
    def box(n, x, y, z, hx, hy, hz, yaw=0.0): G.append(dict(name=n, type="box", pos=(x, y, z), size=(hx, hy, hz), yaw=yaw))
    def cyl(n, x, y, z, r, hz): G.append(dict(name=n, type="cylinder", pos=(x, y, z), size=(r, hz, 0.0), yaw=0.0))
    L = FIELD_HALF
    for n, (x, y, hx, hy) in {"wall_n": (0, L + .025, L + .05, .025), "wall_s": (0, -L - .025, L + .05, .025),
                              "wall_e": (L + .025, 0, .025, L + .05), "wall_w": (-L - .025, 0, .025, L + .05)}.items():
        box(n, x, y, .2, hx, hy, .2)
    k = 0
    for i in range(8):
        for j in range(8):
            cx, cy = -L + .5 + i + rng.uniform(-.15, .15), -L + .5 + j + rng.uniform(-.15, .15)
            kind = rng.choice(["empty", "chair", "stool", "box", "bin", "wall", "table"], p=[.25, .25, .1, .15, .1, .1, .05])
            yaw = rng.uniform(-math.pi, math.pi); c, s = math.cos(yaw), math.sin(yaw)
            def rot(dx, dy): return cx + c * dx - s * dy, cy + s * dx + c * dy
            k += 1; p = f"o{k}_"
            if kind == "chair":
                h, sh, lr = rng.uniform(.17, .23), rng.uniform(.40, .48), rng.uniform(.0125, .02)   # legs >= 2.5 cm (v65b)
                for m, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                    x, y = rot(sx * (h - lr), sy * (h - lr)); box(p + f"leg{m}", x, y, sh / 2, lr, lr, sh / 2, yaw)
                box(p + "seat", cx, cy, sh + .015, h, h, .015, yaw)
                x, y = rot(-h + .01, 0); box(p + "back", x, y, sh + .22, .01, h, .2, yaw)
            elif kind == "table":
                hw, hd, th = .45, .3, rng.uniform(.6, .75)
                for m, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
                    x, y = rot(sx * (hw - .03), sy * (hd - .03)); box(p + f"leg{m}", x, y, th / 2, .02, .02, th / 2, yaw)
                box(p + "top", cx, cy, th - .015, hw, hd, .015, yaw)
            elif kind == "stool":
                sh = rng.uniform(.35, .6); cyl(p + "pole", cx, cy, sh / 2, rng.uniform(.02, .03), sh / 2); cyl(p + "seat", cx, cy, sh + .02, .16, .02)
            elif kind == "box":
                hx, hy, hz = rng.uniform(.1, .3), rng.uniform(.1, .3), rng.uniform(.1, .3); box(p + "box", cx, cy, hz, hx, hy, hz, yaw)
            elif kind == "bin":
                r, hz = rng.uniform(.06, .18), rng.uniform(.1, .25); cyl(p + "bin", cx, cy, hz, r, hz)
            elif kind == "wall":
                hl = rng.uniform(.25, .4); box(p + "wall", cx, cy, .2, hl, .025, .2, yaw)
    for g in G: g["name"] = "furn_" + g["name"]
    return G


def apartment_geoms():
    """Static furniture of Pollen's apartment.xml (world-body geoms only; floors, rugs and stairs left out)."""
    import xml.etree.ElementTree as ET
    root = ET.parse(APARTMENT_XML).getroot()
    wbody = root.find("worldbody")
    G = []
    for i, g in enumerate(wbody.findall("geom")):
        name = g.get("name", f"g{i}")
        if name.startswith(("floor", "rug", "stair")): continue
        t = g.get("type", "sphere")
        if t not in ("box", "cylinder", "capsule", "sphere", "ellipsoid"): continue
        size = [float(v) for v in g.get("size", "0.01").split()] + [0.0, 0.0]
        pos = [float(v) for v in g.get("pos", "0 0 0").split()]
        yaw = 0.0
        comp = root.find("compiler")
        radian = comp is not None and comp.get("angle") == "radian"
        if g.get("euler"):
            ez = float(g.get("euler").split()[2]); yaw = ez if radian else math.radians(ez)
        if g.get("quat"):
            w, x, y, z = [float(v) for v in g.get("quat").split()]; yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        G.append(dict(name="furn_" + name, type=t, pos=tuple(pos), size=tuple(size[:3]), yaw=yaw))
    return G


def add_geoms(spec, G):
    # one static body for all furniture: mjlab 1.3.0's contact sensor takes a single secondary name
    wb_ = spec.worldbody.add_body(name="furniture")
    types = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
             "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID}
    for g in G:
        geom = wb_.add_geom()
        geom.name = g["name"]; geom.type = types[g["type"]]; geom.size = list(g["size"]); geom.pos = list(g["pos"])
        geom.quat = [math.cos(g["yaw"] / 2), 0.0, 0.0, math.sin(g["yaw"] / 2)]
        geom.contype = 3; geom.conaffinity = 3; geom.group = FURN_GROUP
        # v65b: softer contacts, same as Pollen's _soften_terrain_contacts (v65 crashed on NaN after 80 rounds)
        geom.solref = [0.04, 1.0]; geom.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]
        geom.rgba = [.8, .8, .75, 1] if "wall" in g["name"] else [.55, .4, .25, 1]


def free_spots(G, lo, hi, n, margin, seed=0):
    """n random floor points in the box lo..hi that are at least `margin` from every geom the duck could hit
    (anything whose bottom is below 30 cm: legs, walls, boxes; not table tops or chair seats)."""
    rng = np.random.default_rng(seed)
    P = rng.uniform(lo, hi, size=(n * 6, 2)); ok = np.ones(len(P), bool)
    for g in G:
        zlow = g["pos"][2] - (g["size"][2] if g["type"] == "box" else g["size"][1] if g["type"] in ("cylinder", "capsule") else g["size"][0])
        if zlow > .30: continue
        d = P - np.array(g["pos"][:2]); c, s = math.cos(-g["yaw"]), math.sin(-g["yaw"])
        lx, ly = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
        if g["type"] == "box":
            ok &= ~((np.abs(lx) < g["size"][0] + margin) & (np.abs(ly) < g["size"][1] + margin))
        else:
            ok &= np.hypot(lx, ly) >= g["size"][0] + margin
    P = P[ok]
    if len(P) < n: raise SystemExit(f"only {len(P)} free spots found")
    return P[:n]


# ------------------------------------------------------------------ sensor
class TofPatternCfg:
    """8x8 fan of rays in the 'tof' site frame (+x = looking direction, +y = left, +z = up; checked: at the STAND
    keyframe the site axes equal the world axes with the duck facing +x; same convention as Pollen's sim/tof.py), row 0 = top,
    column 0 = left, ray index = row * 8 + col."""
    def __init__(self, rows=TOF_ROWS, cols=TOF_COLS, fov_deg=45.0, sub=TOF_SUB):
        self.rows, self.cols, self.fov = rows * sub, cols * sub, math.radians(fov_deg)

    def generate_rays(self, mj_model, device):
        dirs = []
        for r in range(self.rows):
            e = self.fov / 2 - (r + .5) * self.fov / self.rows
            for c in range(self.cols):
                a = self.fov / 2 - (c + .5) * self.fov / self.cols
                dirs.append((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))
        d = torch.tensor(dirs, dtype=torch.float32, device=device)
        return torch.zeros_like(d), d / d.norm(dim=1, keepdim=True)


def _st(env):
    if not hasattr(env, "_wander_state"):
        env._wander_state = dict(k=0, cache=None, phase=torch.randint(0, 3, (env.num_envs,), device=env.device))
    return env._wander_state


def _true_dist(env):
    d = torch.nan_to_num(env.scene["tof"].data.distances, nan=MAXD, posinf=MAXD, neginf=MAXD)
    d = torch.where(d < 0, torch.full_like(d, MAXD), d).clamp(max=MAXD)
    return d.view(env.num_envs, TOF_ROWS, TOF_SUB, TOF_COLS, TOF_SUB).amin(dim=(2, 4))


def tof_obs(env):
    st = _st(env); st["k"] += 1
    d = _true_dist(env)
    d = d + torch.randn_like(d) * (0.005 + 0.01 * d)
    d = torch.where(torch.rand_like(d) < 0.02, torch.full_like(d, MAXD), d).clamp(0.05, MAXD)
    feats = torch.cat([d[:, :4].amin(1), d[:, 4:].amin(1)], dim=1)             # [B, 16]
    if st["cache"] is None or st["cache"].shape != feats.shape:
        st["cache"] = feats.clone()
    upd = ((st["phase"] + st["k"]) % 3 == 0)[:, None]                         # 50 Hz loop, ~15 Hz sensor
    st["cache"] = torch.nan_to_num(torch.where(upd, feats, st["cache"]), nan=MAXD)
    return st["cache"]


def tof_obs_critic(env):
    """Critic: same 16 features, exact and every step (no noise, no 15 Hz hold)."""
    d = _true_dist(env).clamp(0.05, MAXD)
    return torch.nan_to_num(torch.cat([d[:, :4].amin(1), d[:, 4:].amin(1)], dim=1), nan=MAXD)


def front_dist(env):
    return _true_dist(env)[:, :, 2:6].amin(dim=(1, 2))


# ------------------------------------------------------------------ rewards
def furn_touch(env):
    f = env.scene["furn_touch"].data.found
    return (f.view(env.num_envs, -1).sum(1) > 0).float()


NEAR_D = float(os.getenv("WANDER_NEAR_D", "0.40"))   # v66: penalty starts 40 cm out (was 25 cm)
TURN_D = float(os.getenv("WANDER_TURN_D", "0.60"))   # v66: turn-away pay starts 60 cm out


def furn_near(env):
    return ((NEAR_D - front_dist(env)) / NEAR_D).clamp(0.0, 1.0)


def turn_away(env):
    """v66: when something is ahead (< TURN_D), pay for turning toward the more open side.
    Columns 0-3 look left (+y), 4-7 look right. Pays yaw rate (rad/s, capped at 1.5) in the open direction,
    scaled by how close the obstacle is; zero when the way is clear."""
    d = _true_dist(env)
    left, right = d[:, :, :4].amin(dim=(1, 2)), d[:, :, 4:].amin(dim=(1, 2))
    away = torch.where(left < right, -1.0, 1.0)            # obstacle on the left -> turn right (negative yaw)
    yaw = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    close = ((TURN_D - front_dist(env)) / (TURN_D - 0.10)).clamp(0.0, 1.0)
    return torch.nan_to_num((away * yaw).clamp(0.0, 1.5) * close, nan=0.0, posinf=0.0, neginf=0.0)


def _clear(env):
    return ((front_dist(env) - 0.25) / 0.35).clamp(0.0, 1.0)


def _gated(base_func):
    def f(env, **kw):
        return torch.nan_to_num(base_func(env, **kw) * _clear(env), nan=0.0, posinf=0.0, neginf=0.0)
    return f


def keep_moving(env):
    """Paid only where the way ahead is blocked: share of the asked speed achieved in ANY direction."""
    cmd = env.command_manager.get_command("twist")
    v = env.scene["robot"].data.root_link_lin_vel_b[:, :2].norm(dim=1)
    ask = cmd[:, :2].norm(dim=1)
    frac = (v / ask.clamp(min=0.1)).clamp(0.0, 1.0)
    return torch.nan_to_num((ask > 0.05).float() * frac * (1.0 - _clear(env)), nan=0.0, posinf=0.0, neginf=0.0)


# ------------------------------------------------------------------ reset onto free floor
def reset_on_free_floor(env, env_ids, field_bank=None, open_bank=None, open_frac: float = 0.0):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, "_wander_banks"):
        env._wander_banks = (torch.tensor(np.asarray(field_bank), dtype=torch.float32, device=env.device),
                             torch.tensor(np.asarray(open_bank), dtype=torch.float32, device=env.device))
    fb, ob = env._wander_banks
    n = len(env_ids)
    use_open = torch.rand(n, device=env.device) < open_frac
    xy = torch.where(use_open[:, None], ob[torch.randint(0, len(ob), (n,), device=env.device)],
                     fb[torch.randint(0, len(fb), (n,), device=env.device)])
    asset = env.scene["robot"]
    # v65c: start from the DEFAULT standing pose (re-using the current pose respawned fallen ducks lying down)
    pose = asset.data.default_root_state[env_ids, 0:7].clone()
    pose[:, 2] += env.scene.env_origins[env_ids, 2]
    pose[:, 0:2] = xy
    yaw = torch.rand(n, device=env.device) * 2 * math.pi - math.pi
    z = torch.zeros_like(yaw)
    pose[:, 3:7] = quat_mul(quat_from_euler_xyz(z, z, yaw), pose[:, 3:7])
    asset.write_root_link_pose_to_sim(pose, env_ids=env_ids)
    asset.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)


# ------------------------------------------------------------------ the task
def make_wander(play: bool, room: str = "field", seed: int = 1):
    cfg = wb._make(play)
    G = build_field(seed) if room == "field" else apartment_geoms() if room == "apartment" else []
    cfg.scene.env_spacing = 0.0
    old_fn = cfg.scene.spec_fn
    def spec_fn(spec):
        if old_fn is not None: old_fn(spec)
        add_geoms(spec, G)
    cfg.scene.spec_fn = spec_fn
    tof = RayCastSensorCfg(name="tof", frame=ObjRef(type="site", name="tof", entity="robot"), pattern=TofPatternCfg(),
                           ray_alignment="base", max_distance=4.0, exclude_parent_body=True, include_geom_groups=(FURN_GROUP,))
    sensors = [tof]
    if G:
        sensors.append(ContactSensorCfg(name="furn_touch",
                                        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
                                        secondary=ContactMatch(mode="body", pattern="furniture"),
                                        fields=("found",), reduce="none", num_slots=1))
    cfg.scene.sensors = tuple(cfg.scene.sensors) + tuple(sensors)
    cfg.observations["actor"].terms["tof"] = ObservationTermCfg(func=tof_obs)
    cfg.observations["critic"].terms["tof"] = ObservationTermCfg(func=tof_obs_critic)
    if G:
        cfg.rewards["furn_touch"] = RewardTermCfg(func=furn_touch, weight=float(os.getenv("WANDER_TOUCH_W", "-20.0")))
    cfg.rewards["furn_near"] = RewardTermCfg(func=furn_near, weight=float(os.getenv("WANDER_NEAR_W", "-3.0")))
    for k in ("track_linear_velocity", "track_angular_velocity"):
        f = cfg.rewards[k].func
        if isinstance(f, type):
            print(f"[wander] WARNING: {k} is a class term, not gated")
        else:
            cfg.rewards[k].func = _gated(f)
    cfg.rewards["keep_moving"] = RewardTermCfg(func=keep_moving, weight=float(os.getenv("WANDER_MOVE_W", "1.5")))
    cfg.rewards["turn_away"] = RewardTermCfg(func=turn_away, weight=float(os.getenv("WANDER_TURN_W", "1.0")))
    # Spawn banks: field (room) floor + open floor far away. Stored on the env at startup.
    if room == "field":
        lo, hi = (-FIELD_HALF + .35,) * 2, (FIELD_HALF - .35,) * 2
    elif room == "apartment":
        xs = [g["pos"][0] for g in G]; ys = [g["pos"][1] for g in G]; lo, hi = (min(xs), min(ys)), (max(xs), max(ys))
    else:
        lo, hi = (-2, -2), (2, 2)
    field_bank = free_spots(G, lo, hi, 4000, .30, seed=seed + 100) if G else free_spots([], lo, hi, 4000, .3)
    open_bank = free_spots([], (OPEN_CENTRE[0] - 3, -3), (OPEN_CENTRE[0] + 3, 3), 2000, .3)
    cfg.events["wander_spawn"] = EventTermCfg(func=reset_on_free_floor, mode="reset",
                                              params=dict(field_bank=field_bank.tolist(), open_bank=open_bank.tolist(),
                                                          open_frac=0.0 if (play or room != "field") else OPEN_FRAC))
    cfg._wander_geoms = G
    return cfg


_RL = copy.deepcopy(wb._RL)
register_mjlab_task(task_id="Mjlab-Wander-MicroDuck", env_cfg=make_wander(False), play_env_cfg=make_wander(True),
                    rl_cfg=_RL, runner_cls=MicroduckOnPolicyRunner)


# ------------------------------------------------------------------ room test
def run_eval(argv):
    import onnxruntime as ort
    from mjlab.envs import ManagerBasedRlEnv
    def arg(k, d): return type(d)(argv[argv.index(k) + 1]) if k in argv else d
    i = argv.index("--eval"); path, lab = argv[i + 1], argv[i + 2]
    room = arg("--room", "field"); seed = arg("--seed", 2); N = arg("--ducks", 64); secs = arg("--secs", 180.0)
    cmd = [float(x) for x in arg("--cmd", "0.2,0,0").split(",")]; vid = arg("--video", 40.0)
    cfg = make_wander(True, room=room, seed=seed); cfg.scene.num_envs = N
    if "push_robot" in cfg.events: cfg.events.pop("push_robot")
    cfg.episode_length_s = secs + 30
    for k in list(cfg.terminations.keys()):
        if k not in ("time_out", "nan_state"): cfg.terminations.pop(k)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0"); robot = env.scene["robot"]; env.reset()
    org = env.scene.terrain.env_origins
    assert float(org[:, :2].abs().max()) < 1e-6, "duck origins are not all at 0 (env_spacing)"
    S = ort.InferenceSession(path); nm = S.get_inputs()[0].name; width = S.get_inputs()[0].shape[1]
    # self-check: sensor rays must look the way the duck faces
    print(f"[eval] {room} seed {seed}: {len(cfg._wander_geoms)} furniture geoms, brain input {width}", flush=True)
    DT = env.step_dt; steps = int(secs / DT)
    fell = torch.zeros(N, dtype=torch.bool, device="cuda:0"); bumps = torch.zeros(N, device="cuda:0")
    touching = torch.zeros(N, dtype=torch.bool, device="cuda:0"); free_for = torch.zeros(N, device="cuda:0")
    dist = torch.zeros(N, device="cuda:0"); last = robot.data.root_link_pos_w[:, :2].clone(); win = last.clone()
    stuck = torch.zeros(N, device="cuda:0"); vx_sum = torch.zeros(N, device="cuda:0")
    frames = []; mm = env.sim.mj_model
    if vid > 0:
        mm.vis.global_.offwidth = 640; mm.vis.global_.offheight = 480
        rend = mujoco.Renderer(mm, 480, 640); dv = mujoco.MjData(mm); opt = mujoco.MjvOption(); opt.geomgroup[:] = 1
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE; cam.distance = 1.6; cam.elevation = -55; cam.azimuth = 135
    for k in range(steps):
        o = env.observation_manager.compute()["actor"].cpu().numpy().astype(np.float32)
        o[:, 48:61] = 0.0; o[:, 48:51] = cmd
        if width == 61: o = o[:, :61]          # blind brains: same room, no sensor
        act = np.concatenate([S.run(None, {nm: o[j:j + 1]})[0] for j in range(N)])
        env.step(torch.as_tensor(act, device="cuda:0"))
        fell |= (-robot.data.projected_gravity_b[:, 2]) < 0.3
        if cfg._wander_geoms:
            hit = env.scene["furn_touch"].data.found.view(N, -1).sum(1) > 0
            bumps += (hit & ~touching & (free_for >= 0.5) & ~fell).float()
            free_for = torch.where(hit, torch.zeros_like(free_for), free_for + DT); touching = hit
        p = robot.data.root_link_pos_w[:, :2]; dist += torch.where(fell, 0.0, (p - last).norm(dim=1)); last = p.clone()
        vx_sum += robot.data.root_link_lin_vel_b[:, 0]
        if k % 500 == 499:
            stuck += (((p - win).norm(dim=1) < .15) & ~fell).float(); win = p.clone()
        if vid > 0 and k * DT < vid and k % 3 == 0:
            dv.qpos[:] = env.sim.data.qpos[0].cpu().numpy(); mujoco.mj_forward(mm, dv)
            cam.lookat[:] = [dv.qpos[0], dv.qpos[1], 0.1]; rend.update_scene(dv, cam, scene_option=opt); frames.append(rend.render().copy())
    mins = secs / 60
    print(f"WANDER {lab} [{room} seed {seed}, cmd {cmd}] {N} ducks x {secs:.0f}s: bumps {int(bumps.sum())} "
          f"({float(bumps.sum()) / N / mins:.2f} per duck-minute), ducks never bumping {int((bumps == 0).sum())}/{N} | "
          f"fell {int(fell.sum())}/{N} | walked median {float(dist.median()):.1f} m | forward speed median "
          f"{float((vx_sum / steps).median()):.3f} m/s | stuck 10s-windows {int(stuck.sum())}", flush=True)
    if frames:
        out = f"/mnt/d/AI/Claude/MicroDuck Training/wander_{lab}_{room}.mp4"
        try:
            import mediapy; mediapy.write_video(out, frames, fps=int(round(1 / (3 * DT))))
        except Exception:
            import imageio.v2 as iio; iio.mimwrite(out, frames, fps=int(round(1 / (3 * DT))))
        print("video", out, flush=True)


if __name__ == "__main__":
    if "--eval" in sys.argv:
        run_eval(sys.argv)
    else:
        from mjlab.scripts.train import main
        main()
