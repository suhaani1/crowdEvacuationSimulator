"""
Animated mixed crowd for the stadium evacuation simulation.

Sex, age and disability come from the model results CSV. Shirt colour shows the
assigned gate, exited people are hidden below ground, and the whole crowd stays
in ONE mesh. The looks do not change anyone's path or speed.
"""
import csv
import math
import os
import numpy as np

try:
    import bpy
except ImportError:
    bpy = None

# ------------------------------ SETTINGS -----------------------------------
NPZ_PATH = r"C:\Users\Suyash Choudhary\Downloads\crowdEvacuationSimulator-main\crowdEvacuationSimulator-main\crowd_out_yourmodel\crowd_positions3.npz"
CSV_PATH = os.path.join(os.path.dirname(NPZ_PATH), "your_model_results3.csv")
SPEED_UP = 10.0
FPS = 24
HIDE_Z = -50.0
DETAIL = "auto"                 # "high" = rounded, "low" = faster, "auto" = by crowd size
SEED = 7                        # same seed = same people every run

# The CSV only says Yes/No for disability, not which kind, so the look is our
# choice. Disabled people take these in turn (CSV order).
DISABILITY_LOOKS = ["wheelchair", "crutches"]
GREY_HAIR_AGE = 60
CANE_AGE = 70                   # walking stick from this age
CHILD_AGE = 13                  # younger than this = child (boy / girl)

GATE_COLOURS = [
    (0.90, 0.20, 0.20), (0.95, 0.60, 0.10), (0.95, 0.90, 0.15),
    (0.30, 0.75, 0.30), (0.20, 0.70, 0.85), (0.25, 0.35, 0.90),
    (0.60, 0.30, 0.80), (0.90, 0.40, 0.70)
]
SKIN = [(0.72, 0.48, 0.32), (0.55, 0.33, 0.20), (0.40, 0.23, 0.13), (0.82, 0.60, 0.45)]
HAIR = [(0.015, 0.010, 0.008), (0.075, 0.045, 0.025), (0.22, 0.11, 0.04), (0.55, 0.55, 0.55)]
# Trousers, skirts and shorts: first 4 for males, last 4 for females
BOTTOMS = [(0.03, 0.05, 0.20), (0.03, 0.03, 0.035), (0.50, 0.36, 0.16), (0.04, 0.22, 0.10),
           (0.90, 0.05, 0.35), (0.45, 0.04, 0.65), (0.00, 0.55, 0.55), (0.95, 0.95, 0.92)]
ACCENT = [(1.00, 0.10, 0.55), (0.05, 0.25, 0.95)]   # girls'/women's hair tie, boys' cap
OTHER = [(0.025, 0.025, 0.03), (0.55, 0.57, 0.60), (0.04, 0.05, 0.07)]  # shoes, metal, chair

# Material slot numbers
M_SKIN, M_HAIR, M_BOTTOM = 0, len(SKIN), len(SKIN) + len(HAIR)
M_SHOE = M_BOTTOM + len(BOTTOMS)
M_METAL, M_CHAIR = M_SHOE + 1, M_SHOE + 2
M_TIE, M_CAP = M_CHAIR + 1, M_CHAIR + 2
M_GATE = M_CAP + 1

MALE, FEMALE, CANE, CRUTCHES, WHEELCHAIR = range(5)

# Body parts (every person has all slots; unused ones have zero size)
(TORSO, PELVIS, HEAD, HAIRCAP, PONYTAIL, NECK,
 UARM_L, UARM_R, FARM_L, FARM_R, HAND_L, HAND_R,
 THIGH_L, THIGH_R, SHIN_L, SHIN_R, SHOE_L, SHOE_R,
 STICK_L, STICK_R, SEAT, BACKREST, CASTER_L, CASTER_R, HAIRTIE, CAP, PEAK) = range(27)
PARTS = 27


# ------------------------------ SHAPES -------------------------------------
def make_ellipsoid(sides, rings):
    """Unit sphere. sides=4, rings=1 gives an octahedron."""
    verts = [(0.0, 0.0, -1.0)]
    for r in range(1, rings + 1):
        lat = -math.pi / 2 + math.pi * r / (rings + 1)
        for s in range(sides):
            a = 2 * math.pi * s / sides
            verts.append((math.cos(lat) * math.cos(a), math.cos(lat) * math.sin(a), math.sin(lat)))
    verts.append((0.0, 0.0, 1.0))
    top = len(verts) - 1
    ring = lambda r, s: 1 + r * sides + s % sides
    faces = []
    for s in range(sides):
        faces.append((0, ring(0, s + 1), ring(0, s)))
        for r in range(rings - 1):
            faces.append((ring(r, s), ring(r, s + 1), ring(r + 1, s + 1), ring(r + 1, s)))
        faces.append((top, ring(rings - 1, s), ring(rings - 1, s + 1)))
    return np.array(verts, dtype=np.float32), faces


def make_wheel(radius=0.30, tube=0.024, major=14):
    """Tyre ring with three spokes, lying in the Y-Z plane (axle along X)."""
    verts, faces = [], []
    for i in range(major):
        a = 2 * math.pi * i / major
        for dx, dr in [(tube, 0), (0, tube), (-tube, 0), (0, -tube)]:
            verts.append((dx, (radius + dr) * math.cos(a), (radius + dr) * math.sin(a)))
    for i in range(major):
        j = (i + 1) % major
        for k in range(4):
            m = (k + 1) % 4
            faces.append((i * 4 + k, j * 4 + k, j * 4 + m, i * 4 + m))
    octa, octa_faces = make_ellipsoid(4, 1)
    for s in range(3):
        a = math.pi * s / 3
        base = len(verts)
        for x, y, z in octa:
            u, v = y * radius, z * 0.014
            verts.append((x * 0.012, u * math.cos(a) - v * math.sin(a),
                          u * math.sin(a) + v * math.cos(a)))
        faces.extend(tuple(base + i for i in f) for f in octa_faces)
    return np.array(verts, dtype=np.float32), faces


# ------------------------------ DATA ---------------------------------------
def load_crowd(path):
    d = np.load(path)
    frames = d["frames"]
    times = d["times"].astype(np.float64)
    gate = d["gate"].astype(np.int64)
    if len(times) < 2:
        raise ValueError("crowd_positions.npz must contain at least two time samples.")
    return frames, times, gate


def positions_at(frames, times, sim_t):
    """Interpolate centimetre positions into metres; NaN marks exited people."""
    sim_t = min(max(float(sim_t), float(times[0])), float(times[-1]))
    k = int(np.searchsorted(times, sim_t, side="right") - 1)
    k = min(max(k, 0), len(times) - 2)
    w = (sim_t - times[k]) / (times[k + 1] - times[k])
    a = frames[k].astype(np.float32) / 100.0
    b = frames[k + 1].astype(np.float32) / 100.0
    gone_a = frames[k][:, 0] == -32768
    gone_b = frames[k + 1][:, 0] == -32768
    p = a * (1.0 - w) + b * w
    if w < 1.0:
        p[gone_b & ~gone_a] = a[gone_b & ~gone_a]
        p[gone_a] = np.nan
    else:
        p = b.copy()
        p[gone_b] = np.nan
    return p


def first_headings(frames):
    """Direction each person first moves in, so nobody starts facing oddly."""
    n = frames.shape[1]
    yaw = np.zeros(n, dtype=np.float32)
    found = np.zeros(n, dtype=bool)
    for k in range(len(frames) - 1):
        here = (frames[k][:, 0] != -32768) & (frames[k + 1][:, 0] != -32768)
        d = (frames[k + 1][:, :2].astype(np.float32) - frames[k][:, :2]) / 100.0
        first = ~found & here & (np.linalg.norm(d, axis=1) > 0.05)
        yaw[first] = np.arctan2(-d[first, 0], d[first, 1])
        found |= first
    return yaw


def load_people_rows(path, frames):
    """Read the CSV and put its rows in the same order as the NPZ people."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n = frames.shape[1]
    if len(rows) != n:
        raise ValueError("CSV has %d people but the NPZ has %d. Use files from the same run."
                         % (len(rows), n))
    # Match on starting position, so the row order does not matter.
    start = frames[0, :, :2].astype(np.float64) / 100.0
    xy = np.array([(float(r["x"]), float(r["y"])) for r in rows])
    dist = np.linalg.norm(start[:, None] - xy[None], axis=2)
    match = dist.argmin(axis=1)
    if len(set(match.tolist())) == n and dist[np.arange(n), match].max() < 2.0:
        return [rows[i] for i in match]
    print("WARNING: CSV start positions do not match the NPZ; using row order. "
          "Check that both files come from the same run.")
    return rows


def make_people(rows):
    """Type, size and colours of everyone."""
    n = len(rows)
    rng = np.random.default_rng(SEED)
    age = np.array([float(r["age"]) for r in rows])
    female = np.array([r["sex"].strip().lower() == "female" for r in rows])
    disabled = np.array([r["disability"].strip().lower() == "yes" for r in rows])
    kind = np.where(female, FEMALE, MALE)
    kind[age >= CANE_AGE] = CANE
    looks = {"wheelchair": WHEELCHAIR, "crutches": CRUTCHES, "cane": CANE}
    ids = sorted(np.flatnonzero(disabled), key=lambda i: rows[i]["id"])
    for turn, i in enumerate(ids):
        kind[i] = looks[DISABILITY_LOOKS[turn % len(DISABILITY_LOOKS)]]
    height = np.where(female, rng.normal(0.94, 0.03, n), rng.normal(1.01, 0.035, n))
    child = age < 18
    height[child] = np.interp(age[child], [5, 8, 11, 14, 18], [0.63, 0.73, 0.82, 0.92, 0.98])
    hair = rng.choice(3, n, p=[0.65, 0.25, 0.10])
    hair[age >= GREY_HAIR_AGE] = 3
    return dict(
        kind=kind, female=female, child=age < CHILD_AGE,
        height=height.astype(np.float32),
        width=np.clip(rng.normal(1.0, 0.07, n), 0.86, 1.18).astype(np.float32),
        skin=rng.integers(0, len(SKIN), n), hair=hair,
        bottom=rng.integers(0, 4, n) + np.where(female, 4, 0),
        skirt=female & (rng.random(n) < 0.6) & (kind != WHEELCHAIR),
        phase=(rng.random(n) * 2 * math.pi).astype(np.float32),
        cadence=rng.uniform(1.5, 1.9, n).astype(np.float32),
    )


# ------------------------------ POSE ---------------------------------------
def pose(people, speed, play_t):
    """Part centres, long-axis directions and radii in each person's local frame."""
    kind, female = people["kind"], people["female"]
    n = len(kind)
    C = np.zeros((n, PARTS, 3), dtype=np.float32)
    A = np.zeros_like(C)
    A[:, :, 2] = 1.0
    R = np.zeros_like(C)

    chair = kind == WHEELCHAIR
    crutch = kind == CRUTCHES
    cane = kind == CANE
    move = np.clip(speed / 0.4, 0.0, 1.0)          # 0 = standing still
    run = np.clip((speed - 1.8) / 1.4, 0.0, 1.0)
    run[chair | crutch | cane] = 0.0
    # Gait follows playback time, so legs do not strobe when SPEED_UP is large.
    ph = play_t * people["cadence"] * (1.0 + 0.35 * run) * 2 * math.pi + people["phase"]
    swing = np.sin(ph) * (0.34 + 0.25 * run) * move
    swing[cane] *= 0.55
    lift = np.maximum(0.0, np.cos(ph)) * (0.04 + 0.10 * run) * move

    def v(x, y, z):
        return np.stack(np.broadcast_arrays(x, y, z, np.zeros(n))[:3], axis=1).astype(np.float32)

    def blob(part, centre, rx, ry, rz):
        C[:, part] = centre
        R[:, part] = v(rx, ry, rz)

    def bone(part, p0, p1, radius, mask=None):
        d = p1 - p0
        C[:, part] = (p0 + p1) * 0.5
        A[:, part] = d
        R[:, part] = v(radius, radius, np.linalg.norm(d, axis=1) * 0.58)
        if mask is not None:
            R[~mask, part] = 0.0

    lean = np.select([cane, crutch, chair], [0.14, 0.07, 0.0], 0.10 * run)
    drop = np.where(chair, 0.36, 0.0)              # seated people sit lower
    shoulder_w = np.where(female, 0.175, 0.215)
    hip_w = np.where(female, 0.105, 0.095)

    blob(TORSO, v(0, lean * 0.6, 1.11 - drop),
         np.where(female, 0.165, 0.215), np.where(female, 0.12, 0.135), 0.29)
    skirt = people["skirt"]
    blob(PELVIS, v(0, 0, np.where(skirt, 0.74, 0.88) - drop),
         np.where(skirt, 0.23, np.where(female, 0.175, 0.16)),
         np.where(skirt, 0.18, 0.12), np.where(skirt, 0.26, 0.13))
    blob(NECK, v(0, lean * 0.85, 1.40 - drop), 0.05, 0.05, 0.08)
    blob(HEAD, v(0, lean, 1.53 - drop), 0.10, 0.105, 0.128)
    blob(HAIRCAP, v(0, lean - 0.022, 1.60 - drop), 0.112, 0.112, 0.078)
    # side ponytail for every female, cap for every boy
    tie = v(0.115, lean - 0.03, 1.60 - drop)
    bone(PONYTAIL, tie, v(0.25, lean - 0.05, 1.33 - drop), 0.058, female)
    blob(HAIRTIE, tie, 0.048, 0.048, 0.048)
    R[~female, HAIRTIE] = 0.0
    boy = people["child"] & ~female
    blob(CAP, v(0, lean, 1.645 - drop), 0.122, 0.122, 0.065)
    blob(PEAK, v(0, lean + 0.125, 1.625 - drop), 0.075, 0.085, 0.018)
    R[~boy, CAP] = 0.0
    R[~boy, PEAK] = 0.0
    # children have a bigger head for their body
    child = people["child"]
    for part in (HEAD, HAIRCAP, CAP, PEAK):
        R[child, part] *= 1.2

    for side, ua, fa, hand, thigh, shin, shoe, stick in [
            (-1, UARM_L, FARM_L, HAND_L, THIGH_L, SHIN_L, SHOE_L, STICK_L),
            (1, UARM_R, FARM_R, HAND_R, THIGH_R, SHIN_R, SHOE_R, STICK_R)]:
        s = swing * side                           # left and right are opposite
        up = lift if side > 0 else np.maximum(0.0, -np.cos(ph)) * (0.04 + 0.10 * run) * move

        # ---- arms
        shoulder = v(side * shoulder_w, lean * 0.8, 1.30 - drop)
        elbow = v(side * (shoulder_w + 0.06), lean * 0.6 - s * 0.14, 1.04 - drop)
        wrist = v(side * (shoulder_w + 0.08), lean * 0.6 - s * 0.26 + run * 0.12,
                  0.82 - drop + run * 0.16)
        # wheelchair: push the wheels
        push = np.sin(ph) * 0.13 * move
        elbow[chair] = v(side * 0.30, -0.14 + push * 0.4, 0.74)[chair]
        wrist[chair] = v(side * 0.32, -0.02 + push, 0.63)[chair]
        # crutches: both move together; cane: right hand only
        holds = crutch | (cane & (side > 0))
        reach = np.where(crutch, np.sin(ph) * 0.20 * move, swing * 0.6)
        elbow[holds] = v(side * 0.27, reach * 0.4, 1.06)[holds]
        wrist[holds] = v(side * 0.29, 0.08 + reach * 0.7, 0.86)[holds]
        bone(ua, shoulder, elbow, np.where(female, 0.05, 0.062))
        bone(fa, elbow, wrist, np.where(female, 0.038, 0.047))
        blob(hand, wrist, 0.042, 0.042, 0.055)
        tip = v(side * 0.33, 0.14 + reach, 0.02)
        top = np.where(crutch[:, None], v(side * 0.22, 0.02 + reach * 0.3, 1.18), wrist)
        bone(stick, tip, top, 0.022, holds)

        # ---- legs
        hip = v(side * hip_w, 0, 0.88 - drop)
        knee = v(side * 0.11, s * 0.16, 0.50 + up * 0.3)
        ankle = v(side * 0.11, s * 0.30, 0.10 + up)
        if side < 0:                               # injured leg held off the ground
            knee[crutch] = (side * 0.11, 0.06, 0.52)
            ankle[crutch] = (side * 0.11, -0.18, 0.28)
        else:
            knee[crutch] = (side * 0.11, 0.0, 0.50)
            ankle[crutch] = (side * 0.11, 0.0, 0.10)
        knee[chair] = (side * 0.13, 0.38, 0.55)
        ankle[chair] = (side * 0.13, 0.46, 0.17)
        bone(thigh, hip, knee, np.where(female, 0.078, 0.084))
        bone(shin, knee, ankle, np.where(female, 0.050, 0.060))
        blob(shoe, ankle + np.float32((0, 0.05, -0.04)), 0.062, 0.125, 0.048)

    for part, centre, radii in [
            (SEAT, (0, 0.05, 0.47), (0.25, 0.25, 0.04)),
            (BACKREST, (0, -0.17, 0.74), (0.24, 0.035, 0.28)),
            (CASTER_L, (-0.20, 0.38, 0.08), (0.03, 0.08, 0.08)),
            (CASTER_R, (0.20, 0.38, 0.08), (0.03, 0.08, 0.08))]:
        C[:, part] = centre
        R[chair, part] = radii
    return C, A, R


def part_materials(people, gate):
    """(n, PARTS) material slot for every part of every person."""
    n = len(gate)
    m = np.zeros((n, PARTS), dtype=np.int32)
    skin = M_SKIN + people["skin"]
    hair = M_HAIR + people["hair"]
    bottom = M_BOTTOM + people["bottom"]
    shirt = M_GATE + gate % len(GATE_COLOURS)
    for parts, value in [
            ((TORSO, UARM_L, UARM_R), shirt),
            ((HEAD, NECK, FARM_L, FARM_R, HAND_L, HAND_R), skin),
            ((HAIRCAP, PONYTAIL), hair),
            ((PELVIS, THIGH_L, THIGH_R), bottom),
            ((SHOE_L, SHOE_R), np.full(n, M_SHOE)),
            ((STICK_L, STICK_R), np.full(n, M_METAL)),
            ((SEAT, BACKREST, CASTER_L, CASTER_R), np.full(n, M_CHAIR)),
            ((HAIRTIE,), np.full(n, M_TIE)),
            ((CAP, PEAK), np.full(n, M_CAP))]:
        for p in parts:
            m[:, p] = value
    # skirts show bare legs
    bare = people["skirt"]
    m[bare, SHIN_L] = m[bare, SHIN_R] = skin[bare]
    m[bare, THIGH_L] = m[bare, THIGH_R] = skin[bare]
    m[~bare, SHIN_L] = m[~bare, SHIN_R] = bottom[~bare]
    # children wear shorts
    shorts = people["child"] & ~bare & (people["kind"] != WHEELCHAIR)
    m[shorts, SHIN_L] = m[shorts, SHIN_R] = skin[shorts]
    return m


# ------------------------------ GEOMETRY -----------------------------------
def to_world(local, yaw, pos):
    """local: (people, verts, 3)."""
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    x = local[..., 0] * c - local[..., 1] * s
    y = local[..., 0] * s + local[..., 1] * c
    world = np.stack((x + pos[:, None, 0], y + pos[:, None, 1],
                      local[..., 2] + pos[:, None, 2]), axis=-1)
    world[np.isnan(pos[:, 0])] = (0.0, 0.0, HIDE_Z)
    return world.astype(np.float32)


class Crowd:
    def __init__(self, frames, times, gate, rows):
        self.frames, self.times = frames, times
        self.yaw = first_headings(frames)
        self.people = make_people(rows)
        self.unit, self.unit_faces = make_ellipsoid(*((8, 3) if DETAIL == "high" or (DETAIL == "auto" and len(gate) <= 800) else (4, 1)))
        self.wheel, self.wheel_faces = make_wheel()
        self.chairs = np.flatnonzero(self.people["kind"] == WHEELCHAIR)
        self.gate = gate

    def vertices(self, sim_t, play_t):
        pos = positions_at(self.frames, self.times, sim_t)
        ahead = positions_at(self.frames, self.times, sim_t + 0.25)
        delta = np.nan_to_num(ahead - pos, nan=0.0)
        dt = max(min(sim_t + 0.25, self.times[-1]) - sim_t, 1e-3)
        speed = np.linalg.norm(delta[:, :2], axis=1) / dt
        moving = speed > 0.08                      # standing people keep facing
        self.yaw[moving] = np.arctan2(-delta[moving, 0], delta[moving, 1])

        C, A, R = pose(self.people, speed, play_t)
        axis = A / np.maximum(np.linalg.norm(A, axis=2, keepdims=True), 1e-6)
        ref = np.zeros_like(axis)
        ref[..., 1] = 1.0
        bx = np.cross(ref, axis)
        length = np.linalg.norm(bx, axis=2, keepdims=True)
        bx = np.where(length < 1e-4, np.float32((1, 0, 0)), bx / np.maximum(length, 1e-6))
        by = np.cross(axis, bx)
        u = self.unit[None, None, :, :]
        local = (C[:, :, None, :]
                 + bx[:, :, None, :] * (u[..., 0:1] * R[:, :, None, 0:1])
                 + by[:, :, None, :] * (u[..., 1:2] * R[:, :, None, 1:2])
                 + axis[:, :, None, :] * (u[..., 2:3] * R[:, :, None, 2:3]))

        height, width = self.people["height"], self.people["width"].copy()
        width[self.chairs] = 1.0
        scale = np.stack((width * height, height, height), axis=1)
        local = local.reshape(len(pos), -1, 3) * scale[:, None, :]
        body = to_world(local, self.yaw, pos).reshape(-1, 3)

        # wheels spin while the chair is moving
        m = len(self.chairs)
        spin = -play_t * 6.0 * (speed[self.chairs] > 0.08)
        c, s = np.cos(spin)[:, None], np.sin(spin)[:, None]
        w = np.repeat(self.wheel[None], m, axis=0)
        y, z = w[..., 1] * c - w[..., 2] * s, w[..., 1] * s + w[..., 2] * c
        pair = [np.stack((w[..., 0] + side * 0.31, y - 0.04, z + 0.325), axis=-1)
                for side in (-1, 1)]
        wheels = np.concatenate(pair, axis=1) * scale[self.chairs, None, :]
        wheels = to_world(wheels, self.yaw[self.chairs], pos[self.chairs]).reshape(-1, 3)
        return np.concatenate((body, wheels)).astype(np.float32)

    def faces(self):
        """All faces plus one material slot per face."""
        faces, mats = [], []
        part_mat = part_materials(self.people, self.gate)
        nv = len(self.unit)
        for person in range(len(self.gate)):
            for part in range(PARTS):
                base = (person * PARTS + part) * nv
                faces.extend(tuple(base + i for i in f) for f in self.unit_faces)
                mats.extend([int(part_mat[person, part])] * len(self.unit_faces))
        start = len(self.gate) * PARTS * nv
        for w in range(len(self.chairs) * 2):
            base = start + w * len(self.wheel)
            faces.extend(tuple(base + i for i in f) for f in self.wheel_faces)
            mats.extend([M_SHOE] * (len(self.wheel_faces) - 24) + [M_METAL] * 24)
        return faces, mats


# ------------------------------ BLENDER ------------------------------------
def make_material(name, rgb):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.0)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.82
    return mat


def build_crowd():
    frames, times, gate = load_crowd(NPZ_PATH)
    if len(gate) != frames.shape[1]:
        raise ValueError("The gate array length does not match the number of people.")
    crowd = Crowd(frames, times, gate, load_people_rows(CSV_PATH, frames))

    old = bpy.data.objects.get("Crowd")
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    for handler in list(bpy.app.handlers.frame_change_pre):
        if getattr(handler, "__name__", "") == "crowd_update":
            bpy.app.handlers.frame_change_pre.remove(handler)

    faces, mats = crowd.faces()
    mesh = bpy.data.meshes.new("HumanCrowdMesh")
    mesh.from_pydata(crowd.vertices(0.0, 0.0).tolist(), [], faces)
    mesh.update()
    palette = ([("Skin", c) for c in SKIN] + [("Hair", c) for c in HAIR]
               + [("Bottom", c) for c in BOTTOMS] + [("Other", c) for c in OTHER + ACCENT]
               + [("Gate", c) for c in GATE_COLOURS])
    for i, (name, rgb) in enumerate(palette):
        mesh.materials.append(make_material("Crowd_%s_%02d" % (name, i), rgb))
    mesh.polygons.foreach_set("material_index", np.asarray(mats, dtype=np.int32))

    obj = bpy.data.objects.new("Crowd", mesh)
    bpy.context.scene.collection.objects.link(obj)

    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = int(math.ceil(times[-1] / SPEED_UP * FPS)) + 1

    def crowd_update(scene, *args):
        play_t = (scene.frame_current - 1) / FPS
        sim_t = min(play_t * SPEED_UP, float(times[-1]))
        mesh.vertices.foreach_set("co", crowd.vertices(sim_t, play_t).ravel())
        mesh.update()

    crowd_update.__name__ = "crowd_update"
    bpy.app.handlers.frame_change_pre.append(crowd_update)
    scene.frame_set(1)
    p = crowd.people
    male, child = ~p["female"], p["child"]
    k = p["kind"]
    print("Crowd loaded: %d people (men %d, women %d, boys %d, girls %d; "
          "cane %d, crutches %d, wheelchair %d)"
          % (len(k), (male & ~child).sum(), (~male & ~child).sum(),
             (male & child).sum(), (~male & child).sum(),
             (k == CANE).sum(), (k == CRUTCHES).sum(), (k == WHEELCHAIR).sum()))


if bpy is not None:
    build_crowd()