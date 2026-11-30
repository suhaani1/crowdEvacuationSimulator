"""
10,000-Seat Cricket Stadium: Blender builder script
====================================================
HOW TO RUN
  1. Open Blender (3.6 or newer; 4.x works too).
  2. Go to the "Scripting" workspace, click "New", paste this whole file.
  3. Press "Run Script" (Alt+P). The stadium appears in a few seconds.
  4. Edit the PARAMETERS below and run again to change the design
     (the script clears the scene first when CLEAR_SCENE = True).

All values match the "Design Spec" sheet in Stadium_Design_Spec.xlsx.
Units are metres. +X = east, +Y = north. The pitch runs north-south.

WHAT IT BUILDS
  field + boundary rope + pitch, 12 stepped stand blocks (14 rows each,
  12 x 14 x 60 = 10,080 seats), 12 vomitory portals, a pavilion with roof,
  a 6 m concourse ring with an outer wall, 8 gates of 3.6 m, 4 floodlight
  towers of 45 m, 2 sight screens and 2 parking strips, plus camera and sun.
  Seats are shown as stepped terraces (not 10,080 separate seat objects).
"""
import math
import os

try:
    import bpy
    import bmesh
    from mathutils import Vector
except ImportError:          # lets the file be syntax-checked outside Blender
    bpy = None

# ----------------------------- PARAMETERS ---------------------------------
FIELD_L = 150.0          # boundary diameter, east-west (m)
FIELD_W = 130.0          # boundary diameter, north-south (m)
PITCH_L = 20.12          # 22 yards
PITCH_W = 3.05
GAP = 8.0                # boundary to first stand row (m)

NUM_BLOCKS = 12
ROWS = 14
SEATS_PER_ROW = 60
ROW_DEPTH = 0.8          # row spacing (m)
RISE = 0.4               # rise per row (m)
AISLE = 1.2              # gap between blocks (m)

NUM_GATES = 8
GATE_W = 3.6
CONCOURSE = 6.0
WALL_H = 4.0

NUM_TOWERS = 4
TOWER_H = 45.0

PLOT_L = 250.0
PLOT_W = 230.0

CLEAR_SCENE = True       # delete everything in the scene before building
RENDER_VIEWS = False     # True = also render 4 PNG views into RENDER_DIR
RENDER_DIR = os.path.join(os.path.expanduser("~"), "stadium_renders")

# ----------------------------- DERIVED ------------------------------------
A = FIELD_L / 2.0                      # boundary semi-axis, east-west
B = FIELD_W / 2.0                      # boundary semi-axis, north-south
STAND_BACK = GAP + ROWS * ROW_DEPTH    # 19.2 m from boundary
CONC_OUT = STAND_BACK + CONCOURSE      # 25.2 m from boundary
BACK_H = ROWS * RISE                   # 5.6 m
TOTAL_SEATS = NUM_BLOCKS * ROWS * SEATS_PER_ROW
TAU = 2.0 * math.pi


# ------------------------ PURE-PYTHON GEOMETRY ----------------------------
def ell(d, t):
    """Point on the boundary ellipse pushed outward by d metres, at angle t."""
    return (A + d) * math.cos(t), (B + d) * math.sin(t)


def normal_angle(d, t):
    """Outward-facing rotation (about Z) of the offset ellipse at angle t."""
    return math.atan2(math.sin(t) / (B + d), math.cos(t) / (A + d))


def add_ring_solid(V, F, d_in, d_out, t0, t1, z0, z1, segs, caps=True):
    """Curved slab between two offset ellipses, from angle t0 to t1."""
    n = segs + 1
    base = len(V)
    ts = [t0 + (t1 - t0) * i / segs for i in range(n)]
    for d, z in ((d_in, z0), (d_in, z1), (d_out, z0), (d_out, z1)):
        for t in ts:
            x, y = ell(d, t)
            V.append((x, y, z))
    ib, it, ob, ot = base, base + n, base + 2 * n, base + 3 * n
    for i in range(segs):
        F.append((it + i, it + i + 1, ot + i + 1, ot + i))   # top
        F.append((ib + i, ib + i + 1, it + i + 1, it + i))   # inner face
        F.append((ob + i, ob + i + 1, ot + i + 1, ot + i))   # outer face
        F.append((ib + i, ob + i, ob + i + 1, ib + i + 1))   # bottom
    if caps:
        F.append((ib, it, ot, ob))
        F.append((ib + segs, ob + segs, ot + segs, it + segs))


def add_box(V, F, cx, cy, cz, sx, sy, sz, rot=0.0):
    """Box centred at (cx,cy,cz), size sx*sy*sz, rotated 'rot' about Z."""
    base = len(V)
    c, s = math.cos(rot), math.sin(rot)
    for dx in (-0.5, 0.5):
        for dy in (-0.5, 0.5):
            for dz in (-0.5, 0.5):
                lx, ly = dx * sx, dy * sy
                V.append((cx + lx * c - ly * s, cy + lx * s + ly * c, cz + dz * sz))
    for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1),
              (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        F.append(tuple(base + i for i in q))


def add_prism(V, F, cx, cy, z0, z1, r, sides=16):
    base = len(V)
    for z in (z0, z1):
        for i in range(sides):
            a = TAU * i / sides
            V.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
    for i in range(sides):
        j = (i + 1) % sides
        F.append((base + i, base + j, base + sides + j, base + sides + i))
    F.append(tuple(base + sides + i for i in range(sides)))
    F.append(tuple(base + i for i in reversed(range(sides))))


def add_ellipse_disc(V, F, a, b, z, n=160):
    base = len(V)
    V.append((0.0, 0.0, z))
    for i in range(n):
        t = TAU * i / n
        V.append((a * math.cos(t), b * math.sin(t), z))
    for i in range(n):
        F.append((base, base + 1 + i, base + 1 + (i + 1) % n))


# --------------------------- BLENDER HELPERS ------------------------------
_collections = {}


def get_collection(name):
    if name not in _collections:
        coll = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(coll)
        _collections[name] = coll
    return _collections[name]


def make_material(name, rgb, emit=0.0, rough=0.8):
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (rgb[0], rgb[1], rgb[2], 1.0)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bsdf.inputs["Roughness"].default_value = rough
        if emit > 0:
            for key in ("Emission Color", "Emission"):      # name differs by version
                if key in bsdf.inputs:
                    bsdf.inputs[key].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
                    break
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = emit
    return mat


def build(name, V, F, rgb, coll_name, emit=0.0, rough=0.8):
    """Turn vertex/face lists into one mesh object with one material."""
    for f in F:
        assert all(0 <= i < len(V) for i in f), f"bad face index in {name}"
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(V, [], F)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)   # make all normals point outward
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(make_material(name.split("_")[0] + "_mat_" + "%02d%02d%02d" % tuple(int(c * 99) for c in rgb),
                                        rgb, emit, rough))
    obj = bpy.data.objects.new(name, mesh)
    get_collection(coll_name).objects.link(obj)
    return obj


def look_at(obj, loc, target):
    obj.location = loc
    direction = Vector(target) - Vector(loc)
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


# ------------------------------ BUILD -------------------------------------
def build_stadium():
    scene = bpy.context.scene
    if CLEAR_SCENE:
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        for c in list(bpy.data.collections):
            bpy.data.collections.remove(c)
    _collections.clear()

    # ---- ground, apron, field, boundary rope, pitch, sight screens ----
    V, F = [], []
    add_box(V, F, 0, 0, -0.1, PLOT_L, PLOT_W, 0.2)
    build("Ground", V, F, (0.45, 0.47, 0.42), "Site", rough=1.0)

    V, F = [], []
    add_ring_solid(V, F, 0.0, GAP, 0, TAU, 0.0, 0.02, 180, caps=False)
    build("Apron", V, F, (0.30, 0.55, 0.25), "Field", rough=1.0)

    V, F = [], []
    add_ellipse_disc(V, F, A, B, 0.03)
    build("Outfield", V, F, (0.18, 0.52, 0.18), "Field", rough=1.0)

    V, F = [], []
    add_ring_solid(V, F, -0.15, 0.15, 0, TAU, 0.0, 0.12, 180, caps=False)
    build("Boundary_Rope", V, F, (1.0, 1.0, 1.0), "Field")

    V, F = [], []
    add_box(V, F, 0, 0, 0.07, PITCH_W, PITCH_L, 0.06)
    build("Pitch", V, F, (0.75, 0.62, 0.38), "Field", rough=1.0)

    V, F = [], []
    for sign in (-1, 1):
        add_box(V, F, 0, sign * (B - 1.5), 3.0, 14.0, 0.3, 6.0)
    build("Sight_Screens", V, F, (0.95, 0.95, 0.95), "Field")

    # ---- 12 stand blocks (stepped terraces) + vomitory portals ----
    sector = TAU / NUM_BLOCKS
    aisle_ang = AISLE / ((A + B) / 2.0 + STAND_BACK)
    for k in range(NUM_BLOCKS):
        tc = k * sector                       # block 0 is centred on the east side
        t0 = tc - sector / 2 + aisle_ang / 2
        t1 = tc + sector / 2 - aisle_ang / 2
        V, F = [], []
        for r in range(ROWS):
            add_ring_solid(V, F, GAP + r * ROW_DEPTH, GAP + (r + 1) * ROW_DEPTH,
                           t0, t1, 0.0, (r + 1) * RISE, 8)
        if k == 0:
            colour, nm = (0.10, 0.25, 0.60), "Stand_Block_01_Pavilion"
        else:
            colour = (0.75, 0.10, 0.10) if k % 2 else (0.72, 0.72, 0.75)
            nm = "Stand_Block_%02d" % (k + 1)
        build(nm, V, F, colour, "Stands")

        x, y = ell(STAND_BACK, tc)
        rot = normal_angle(STAND_BACK, tc)
        V, F = [], []
        add_box(V, F, x + 0.2 * math.cos(rot), y + 0.2 * math.sin(rot),
                1.2, 0.6, 2.4, 2.4, rot)
        build("Vomitory_%02d" % (k + 1), V, F, (0.03, 0.03, 0.03), "Stands")

    # ---- concourse ring + outer wall with gate openings ----
    V, F = [], []
    add_ring_solid(V, F, STAND_BACK, CONC_OUT, 0, TAU, 0.0, 0.1, 180, caps=False)
    build("Concourse", V, F, (0.62, 0.62, 0.64), "Concourse", rough=1.0)

    r_mean = (A + B) / 2.0 + CONC_OUT
    half = (GATE_W / 2.0) / r_mean
    gate_t = [(k + 0.5) * TAU / NUM_GATES for k in range(NUM_GATES)]
    V, F = [], []
    for k in range(NUM_GATES):
        a0 = gate_t[k] + half
        a1 = gate_t[(k + 1) % NUM_GATES] + (TAU if k == NUM_GATES - 1 else 0.0) - half
        add_ring_solid(V, F, CONC_OUT - 0.4, CONC_OUT, a0, a1, 0.0, WALL_H, 24)
    build("Outer_Wall", V, F, (0.85, 0.82, 0.75), "Concourse")

    for k, tg in enumerate(gate_t):
        x, y = ell(CONC_OUT - 0.2, tg)
        rot = normal_angle(CONC_OUT, tg)
        tx, ty = -math.sin(rot), math.cos(rot)           # tangent (along the wall)
        off = GATE_W / 2.0 + 0.3
        V, F = [], []
        add_box(V, F, x, y, 0.13, 2.0, GATE_W, 0.06, rot)                      # floor marker
        add_box(V, F, x + tx * off, y + ty * off, (WALL_H + 1) / 2, 0.8, 0.6, WALL_H + 1, rot)
        add_box(V, F, x - tx * off, y - ty * off, (WALL_H + 1) / 2, 0.8, 0.6, WALL_H + 1, rot)
        add_box(V, F, x, y, WALL_H + 1.25, 0.8, GATE_W + 1.8, 0.5, rot)        # lintel
        build("Gate_%d" % (k + 1), V, F, (0.10, 0.65, 0.20), "Gates")

    # ---- pavilion building + roof (east side, over block 1) ----
    px = A + STAND_BACK + CONCOURSE / 2.0                  # centre of concourse depth
    V, F = [], []
    for sign in (-1, 1):                                   # two wings leave a gap for the vomitory
        add_box(V, F, px, sign * 11.0, 6.0, CONCOURSE, 14.0, 12.0)
    add_box(V, F, px, 0.0, 9.0, CONCOURSE, 36.0, 6.0)      # bridge above the gap
    build("Pavilion_Building", V, F, (0.92, 0.92, 0.95), "Pavilion")

    roof_x0, roof_x1 = A + GAP, A + CONC_OUT
    V, F = [], []
    add_box(V, F, (roof_x0 + roof_x1) / 2.0, 0.0, 12.3, roof_x1 - roof_x0, 44.0, 0.6)
    for sign in (-1, 1):
        add_box(V, F, roof_x0 + 1.0, sign * 20.0, 6.0, 0.6, 0.6, 12.0)   # front columns
    build("Pavilion_Roof", V, F, (0.20, 0.20, 0.25), "Pavilion")

    # ---- floodlight towers ----
    for i in range(NUM_TOWERS):
        t = math.radians(45.0) + TAU * i / NUM_TOWERS
        x, y = ell(CONC_OUT + 6.0, t)
        V, F = [], []
        add_prism(V, F, x, y, 0.0, TOWER_H, 0.7)
        build("Tower_%d_Pole" % (i + 1), V, F, (0.70, 0.70, 0.72), "Floodlights")
        V, F = [], []
        add_box(V, F, x, y, TOWER_H + 1.0, 0.8, 8.0, 5.0, math.atan2(-y, -x))   # lamp bank faces the pitch
        build("Tower_%d_Lights" % (i + 1), V, F, (1.0, 0.95, 0.75), "Floodlights", emit=8.0)

    # ---- parking strips ----
    V, F = [], []
    py = B + CONC_OUT + (PLOT_W / 2.0 - (B + CONC_OUT)) / 2.0
    for sign in (-1, 1):
        add_box(V, F, 0, sign * py, 0.05, 120.0, 15.0, 0.1)
    build("Parking", V, F, (0.25, 0.25, 0.27), "Site", rough=1.0)

    # ---- sun, sky, camera ----
    sun_data = bpy.data.lights.new("Sun", 'SUN')
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Sun", sun_data)
    sun.rotation_euler = (math.radians(50), 0.0, math.radians(-30))
    scene.collection.objects.link(sun)

    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.55, 0.70, 0.90, 1.0)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.clip_end = 2000.0
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    views = {
        "1_aerial": ((0, -270, 170), (0, 0, 0)),
        "2_field_level": ((0, -50, 1.7), (0, 95, 6)),
        "3_gate_area": (ell(CONC_OUT + 38, gate_t[1]) + (6,), ell(CONC_OUT, gate_t[1]) + (2,)),
        "4_pavilion": ((150, -55, 22), (95, 0, 6)),
    }
    look_at(cam, *views["1_aerial"])

    print("=" * 52)
    print("Stadium built")
    print("  Seats         : %d blocks x %d rows x %d = %d" % (NUM_BLOCKS, ROWS, SEATS_PER_ROW, TOTAL_SEATS))
    print("  Back-row top  : %.1f m" % BACK_H)
    print("  Gates         : %d x %.1f m = %.1f m total" % (NUM_GATES, GATE_W, NUM_GATES * GATE_W))
    print("  Towers        : %d x %.0f m" % (NUM_TOWERS, TOWER_H))
    print("  Outer extent  : %.0f m x %.0f m" % (2 * (A + CONC_OUT), 2 * (B + CONC_OUT)))
    print("=" * 52)

    if RENDER_VIEWS:
        os.makedirs(RENDER_DIR, exist_ok=True)
        for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):   # name depends on Blender version
            try:
                scene.render.engine = eng
                break
            except TypeError:
                continue
        scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
        for name, (loc, target) in views.items():
            look_at(cam, loc, target)
            scene.render.filepath = os.path.join(RENDER_DIR, name + ".png")
            bpy.ops.render.render(write_still=True)
        look_at(cam, *views["1_aerial"])
        print("Renders saved to", RENDER_DIR)


if bpy is None:
    raise SystemExit("This script must be run inside Blender (Scripting tab > Run Script).")
build_stadium()
