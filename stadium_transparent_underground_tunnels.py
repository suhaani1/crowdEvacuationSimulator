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
  a widened concourse deck, and 8 independent underground evacuation tunnels
  distributed around the stadium. Each route starts behind the seating,
  descends beneath the stands/concourse, and opens outside the stadium perimeter.
  The cricket outfield and boundary-rope apron remain clear. Also includes 4
  floodlight towers, 2 sight screens and parking strips.
  Seats are shown as stepped terraces (not 10,080 separate seat objects).

NEW FEATURES (all optional, see the FEATURES switches below)
  * block-wise seating: Blocks A..L, each with its own seat colour, a name board over its
    entrance (readable from the concourse and from the stands) and an accessible bay
  * accessible (wheelchair) bays: top row of every block, step-free through the entrance,
    plus accessible restrooms and a lift tower beside every gate
  * pavilion with players' balconies, home + away dressing rooms, media/commentary boxes
  * hospitality suites (corporate boxes) over the blocks next to the pavilion
  * dugouts, practice nets, giant screens, scoreboard, super sopper, rolled pitch cover
  * concourse: food stalls, restrooms, first-aid posts, merchandise shops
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

NUM_TUNNELS = 8
TUNNEL_START_ANGLE_DEG = 30.0  # first exit; remaining exits are spaced every 45 degrees
TUNNEL_W = 5.2                 # clear width of each underground evacuation tunnel (m)
TUNNEL_H = 3.0                 # clear internal height (m)
TUNNEL_FLOOR_Z = -3.2          # tunnel floor is fully below exterior ground level (m)
TUNNEL_CLEAR = 0.8             # extra clearance around each concourse stair opening (m)
TUNNEL_OUTSIDE_RUN = 18.0      # tunnel exits are located outside the stadium perimeter (m)
TUNNEL_EXIT_STAIR_RUN = 6.0    # final stair flight rises from tunnel level to exterior ground
CONCOURSE = 12.0               # widened concourse / exit-access zone (was 6 m)
WALL_H = 4.0

NUM_TOWERS = 4
TOWER_H = 45.0

PLOT_L = 290.0
PLOT_W = 270.0

# ---- feature switches (set False to leave a feature out) ----
F_BLOCK_SEATING = True      # coloured seats per block + name boards + accessible bays
F_PAVILION_DETAIL = True    # balconies, dressing rooms, media boxes
F_HOSPITALITY = True        # corporate suites
F_FIELD_EXTRAS = True       # dugouts, practice nets, super sopper, pitch cover
F_SCREENS = True            # giant screens + scoreboard
F_CONCOURSE_FACILITIES = True   # stalls, restrooms, first aid and shops
COVER_PITCH = False         # True = pitch cover is spread over the pitch (rain), False = rolled up
HOSPITALITY_BLOCKS = (11, 1)    # blocks either side of the pavilion
ACC_HALF = 6.0              # accessible bay = this many metres each side of the block entrance
BLOCK_NAMES = "ABCDEFGHIJKL"
BLOCK_COLOURS = [(0.10, 0.20, 0.60), (0.80, 0.12, 0.12), (0.95, 0.50, 0.10), (0.95, 0.85, 0.15),
                 (0.20, 0.65, 0.25), (0.10, 0.50, 0.45), (0.50, 0.25, 0.70), (0.90, 0.40, 0.65),
                 (0.50, 0.32, 0.18), (0.60, 0.80, 0.20), (0.45, 0.10, 0.20), (0.40, 0.50, 0.65)]
ACCESS_RGB = (0.0, 0.85, 0.95)

CLEAR_SCENE = True       # delete everything in the scene before building
RENDER_VIEWS = False     # True = also render 4 PNG views into RENDER_DIR
RENDER_DIR = os.path.join(os.path.expanduser("~"), "stadium_renders")

# ----------------------------- DERIVED ------------------------------------
A = FIELD_L / 2.0                      # boundary semi-axis, east-west
B = FIELD_W / 2.0                      # boundary semi-axis, north-south
STAND_BACK = GAP + ROWS * ROW_DEPTH    # 19.2 m from boundary
CONC_OUT = STAND_BACK + CONCOURSE      # 25.2 m from boundary
BACK_H = ROWS * RISE                   # 5.6 m
DECK_Z = BACK_H                        # concourse floor = top-row level, so people walk straight
                                       # out of the top of the stands (no drop through a solid wall)
VOM_W = 2.4                            # width of the opening (vomitory) in the rear wall of each block
BACK_WALL_H = 3.0                      # height of the rear wall above the deck
TOTAL_SEATS = NUM_BLOCKS * ROWS * SEATS_PER_ROW
TAU = 2.0 * math.pi


# ------------------------ PURE-PYTHON GEOMETRY ----------------------------
def ell(d, t):
    """Point on the boundary ellipse pushed outward by d metres, at angle t."""
    return (A + d) * math.cos(t), (B + d) * math.sin(t)


def normal_angle(d, t):
    """Outward-facing rotation (about Z) of the offset ellipse at angle t."""
    return math.atan2(math.sin(t) / (B + d), math.cos(t) / (A + d))


def tunnel_point(d, angle):
    """Point on an independent radial tunnel centreline at stadium angle 'angle'."""
    return ell(d, angle)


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


def add_cyl(V, F, cx, cy, cz, r, length, axis="x", sides=14):
    """Cylinder lying along the x or y axis, centred at (cx, cy, cz)."""
    base = len(V)
    for e in (-0.5, 0.5):
        for i in range(sides):
            a = TAU * i / sides
            u, w = r * math.cos(a), r * math.sin(a)
            V.append((cx + e * length, cy + u, cz + w) if axis == "x" else (cx + u, cy + e * length, cz + w))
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


def make_transparent_material(name, rgb, opacity=0.30, rough=0.85):
    """Create a translucent architectural material compatible with Blender 3.6-4.x."""
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (rgb[0], rgb[1], rgb[2], opacity)
    bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bsdf.inputs["Alpha"].default_value = opacity
        bsdf.inputs["Roughness"].default_value = rough
    # Blender 4.2+ uses surface_render_method; older releases use blend_method.
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = 'DITHERED'
        except Exception:
            pass
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = 'BLEND'
        except Exception:
            pass
    if hasattr(mat, "show_transparent_back"):
        mat.show_transparent_back = True
    return mat


def build_tunnel_mesh_with_transparent_sides(name, verts, faces, coll_name, rgb,
                                               floor_face_index=0, transparent_face_indices=()):
    """Build tunnel geometry with opaque walking floor and translucent walls/roof."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    solid = make_material(name + "_Floor_Mat", rgb)
    glass = make_transparent_material(name + "_Walls_Transparent_Mat", rgb, opacity=0.30)
    mesh.materials.append(solid)
    mesh.materials.append(glass)
    transparent_set = set(transparent_face_indices)
    for poly in mesh.polygons:
        poly.material_index = 1 if poly.index in transparent_set else 0

    obj = bpy.data.objects.new(name, mesh)
    get_collection(coll_name).objects.link(obj)
    return obj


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


def build_tunnel_tube(name, d0, d1, angle, floor_z0, floor_z1,
                      width=TUNNEL_W, height=TUNNEL_H, coll_name="Underground_Tunnels",
                      rgb=(0.28, 0.30, 0.33)):
    """Build an open-ended rectangular tunnel section between two stadium offsets.

    d0/d1 are offsets from the cricket boundary ellipse. The tube follows a straight
    chord between the two offset-ellipse points and can slope vertically between ends.
    """
    x0, y0 = tunnel_point(d0, angle)
    x1, y1 = tunnel_point(d1, angle)
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return
    # Unit vector across the tunnel (perpendicular to its centreline).
    lx, ly = -dy / length, dx / length
    hw = width / 2.0
    verts = [
        (x0 + lx * hw, y0 + ly * hw, floor_z0),
        (x0 - lx * hw, y0 - ly * hw, floor_z0),
        (x1 + lx * hw, y1 + ly * hw, floor_z1),
        (x1 - lx * hw, y1 - ly * hw, floor_z1),
        (x0 + lx * hw, y0 + ly * hw, floor_z0 + height),
        (x0 - lx * hw, y0 - ly * hw, floor_z0 + height),
        (x1 + lx * hw, y1 + ly * hw, floor_z1 + height),
        (x1 - lx * hw, y1 - ly * hw, floor_z1 + height),
    ]
    faces = [
        (0, 2, 3, 1),  # floor
        (4, 5, 7, 6),  # roof
        (0, 4, 6, 2),  # left wall
        (1, 3, 7, 5),  # right wall
    ]
    # Face 0 is the walking floor (opaque); roof and both side walls are translucent.
    return build_tunnel_mesh_with_transparent_sides(
        name, verts, faces, coll_name, rgb,
        floor_face_index=0, transparent_face_indices=(1, 2, 3)
    )


def build_open_stairwell(name, d0, d1, angle, floor_z0, floor_z1,
                         width=TUNNEL_W, wall_height=2.4):
    """Build an open-top stairwell: floor and side walls, with no roof over the stairs."""
    x0, y0 = tunnel_point(d0, angle)
    x1, y1 = tunnel_point(d1, angle)
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return
    lx, ly = -dy / length, dx / length
    hw = width / 2.0
    verts = [
        (x0 + lx * hw, y0 + ly * hw, floor_z0),
        (x0 - lx * hw, y0 - ly * hw, floor_z0),
        (x1 + lx * hw, y1 + ly * hw, floor_z1),
        (x1 - lx * hw, y1 - ly * hw, floor_z1),
        (x0 + lx * hw, y0 + ly * hw, floor_z0 + wall_height),
        (x0 - lx * hw, y0 - ly * hw, floor_z0 + wall_height),
        (x1 + lx * hw, y1 + ly * hw, floor_z1 + wall_height),
        (x1 - lx * hw, y1 - ly * hw, floor_z1 + wall_height),
    ]
    faces = [(0, 2, 3, 1), (0, 4, 6, 2), (1, 3, 7, 5)]
    # Keep stair treads/floor fully visible while making both retaining walls translucent.
    return build_tunnel_mesh_with_transparent_sides(
        name, verts, faces, "Underground_Tunnels", (0.42, 0.43, 0.45),
        floor_face_index=0, transparent_face_indices=(1, 2)
    )


def build_underground_tunnels(tunnel_angles):
    """Build eight independent evacuation routes from the seating concourse to outside.

    Each route descends from the rear seating area, runs below the stands and concourse,
    passes through the outer perimeter wall, and rises to a separate exterior exit.
    No tunnel opens onto the cricket field or boundary-rope apron.
    """
    step_v, step_f = [], []
    exit_step_v, exit_step_f = [], []
    portal_v, portal_f = [], []

    d_entry = STAND_BACK - 0.35
    d_stair_end = CONC_OUT - 0.65
    d_outer_stair_start = CONC_OUT + TUNNEL_OUTSIDE_RUN - TUNNEL_EXIT_STAIR_RUN
    d_exit = CONC_OUT + TUNNEL_OUTSIDE_RUN
    floor_z = TUNNEL_FLOOR_Z

    for idx, ang in enumerate(tunnel_angles, start=1):
        # Main access stair from the rear seating/vomitory level down to the buried tunnel.
        build_open_stairwell(
            "Tunnel_%02d_Seating_Access" % idx,
            d_entry, d_stair_end, ang, DECK_Z, floor_z,
            width=TUNNEL_W, wall_height=2.5
        )

        x0, y0 = ell(d_entry, ang)
        x1, y1 = ell(d_stair_end, ang)
        dx, dy = x1 - x0, y1 - y0
        run = math.hypot(dx, dy)
        rot = math.atan2(dy, dx)
        total_drop = DECK_Z - floor_z
        n_steps = max(1, int(round(total_drop / 0.17)))
        riser = total_drop / n_steps
        tread = run / n_steps
        for i in range(n_steps):
            f = (i + 0.5) / n_steps
            cx, cy = x0 + dx * f, y0 + dy * f
            top_z = DECK_Z - (i + 1) * riser
            add_box(step_v, step_f, cx, cy, top_z - riser / 2.0,
                    tread + 0.05, TUNNEL_W - 0.55, riser, rot)

        # Buried level passage beneath the concourse and through the outer wall.
        build_tunnel_tube(
            "Tunnel_%02d_Underground_Passage" % idx,
            d_stair_end, d_outer_stair_start, ang, floor_z, floor_z,
            width=TUNNEL_W, height=TUNNEL_H,
            coll_name="Underground_Tunnels", rgb=(0.25, 0.27, 0.30)
        )

        # Final exterior stair flight rises from the underground passage to outside ground.
        build_open_stairwell(
            "Tunnel_%02d_Exterior_Exit_Stairs" % idx,
            d_outer_stair_start, d_exit, ang, floor_z, 0.0,
            width=TUNNEL_W, wall_height=2.5
        )
        sx0, sy0 = ell(d_outer_stair_start, ang)
        sx1, sy1 = ell(d_exit, ang)
        sdx, sdy = sx1 - sx0, sy1 - sy0
        srun = math.hypot(sdx, sdy)
        srot = math.atan2(sdy, sdx)
        rise = -floor_z
        n_exit_steps = max(1, int(round(rise / 0.16)))
        exit_riser = rise / n_exit_steps
        exit_tread = srun / n_exit_steps
        for i in range(n_exit_steps):
            f = (i + 0.5) / n_exit_steps
            cx, cy = sx0 + sdx * f, sy0 + sdy * f
            top_z = floor_z + (i + 1) * exit_riser
            add_box(exit_step_v, exit_step_f, cx, cy, top_z - exit_riser / 2.0,
                    exit_tread + 0.05, TUNNEL_W - 0.55, exit_riser, srot)

        # Exterior portal frame: open centre, no gate leaf or barrier.
        px, py = ell(d_exit, ang)
        rot_out = normal_angle(d_exit, ang)
        tx, ty = -math.sin(rot_out), math.cos(rot_out)
        side = TUNNEL_W / 2.0 + 0.30
        jamb_h = TUNNEL_H + 0.15
        add_box(portal_v, portal_f, px + tx * side, py + ty * side,
                jamb_h / 2.0, 0.55, 0.55, jamb_h, rot_out)
        add_box(portal_v, portal_f, px - tx * side, py - ty * side,
                jamb_h / 2.0, 0.55, 0.55, jamb_h, rot_out)
        add_box(portal_v, portal_f, px, py, TUNNEL_H + 0.10,
                0.55, TUNNEL_W + 1.10, 0.45, rot_out)
        add_label("Outside_Exit_Label_%02d" % idx, "EXIT %02d" % idx,
                  px, py, 2.2, rot_out, 0.9, (1.0, 1.0, 1.0), "Exit_Signs")

    if step_v:
        build("Seating_Access_Stair_Treads", step_v, step_f,
              (0.48, 0.49, 0.51), "Underground_Tunnels", rough=1.0)
    if exit_step_v:
        build("Exterior_Exit_Stair_Treads", exit_step_v, exit_step_f,
              (0.48, 0.49, 0.51), "Outside_Exits", rough=1.0)
    if portal_v:
        build("Outside_Exit_Portal_Frames", portal_v, portal_f,
              (0.58, 0.58, 0.60), "Outside_Exits", rough=0.95)


def add_label(name, text, x, y, z, facing, size, rgb, coll_name):
    """Upright text at (x,y,z) whose front faces the direction 'facing' (radians about Z)."""
    cu = bpy.data.curves.new(name, 'FONT')
    cu.body = text
    cu.size = size
    cu.align_x = 'CENTER'
    cu.align_y = 'CENTER'
    cu.extrude = 0.01
    cu.materials.append(make_material("Label_%02d%02d%02d" % tuple(int(c * 99) for c in rgb), rgb))
    ob = bpy.data.objects.new(name, cu)
    ob.location = (x, y, z)
    ob.rotation_euler = (math.pi / 2.0, 0.0, facing + math.pi / 2.0)
    get_collection(coll_name).objects.link(ob)
    return ob


def look_at(obj, loc, target):
    obj.location = loc
    direction = Vector(target) - Vector(loc)
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


# ------------------------------ EXTRA FEATURES ----------------------------
def tangent(rot):
    return -math.sin(rot), math.cos(rot)


def add_features(sector, tunnel_t):
    r_mean = (A + B) / 2.0 + CONC_OUT
    counts = {}

    # ===== block name boards over every entrance (vomitory) =====
    if F_BLOCK_SEATING:
        V, F = [], []
        for k in range(NUM_BLOCKS):               # lintel over the opening: a real doorway, 2.6 m clear
            x, y = ell(STAND_BACK, k * sector)
            add_box(V, F, x, y, DECK_Z + BACK_WALL_H - 0.2, 0.8, VOM_W + 0.4, 0.4, normal_angle(STAND_BACK, k * sector))
        build("Vomitory_Lintels", V, F, (0.80, 0.78, 0.72), "Stands")
        for k in range(NUM_BLOCKS):
            tc = k * sector
            rot = normal_angle(STAND_BACK, tc)
            x, y = ell(STAND_BACK, tc)
            V, F = [], []
            add_box(V, F, x, y, DECK_Z + BACK_WALL_H + 0.45, 0.3, 4.4, 0.9, rot)
            build("BlockSign_" + BLOCK_NAMES[k], V, F, BLOCK_COLOURS[k], "Seating")
            text = "BLOCK " + BLOCK_NAMES[k]
            for side, facing in (("concourse", rot), ("stands", rot + math.pi)):
                dd = STAND_BACK + (0.22 if side == "concourse" else -0.22)
                lx, ly = ell(dd, tc)
                add_label("Label_%s_%s" % (BLOCK_NAMES[k], side), text, lx, ly,
                          DECK_Z + BACK_WALL_H + 0.45, facing, 0.55, (1, 1, 1), "Seating")
        counts["block signs"] = NUM_BLOCKS

    # ===== pavilion detail: players' balconies, dressing rooms, media boxes =====
    if F_PAVILION_DETAIL:
        bx = A + STAND_BACK                          # field-side face of the pavilion building
        zb = DECK_Z + WALL_H + 1.6                   # balcony floor level
        V, F = [], []
        for i in range(8):                           # 8 private balconies
            yc = -14.0 + i * 4.0
            add_box(V, F, bx - 1.2, yc, zb, 2.4, 3.2, 0.2)             # slab
            add_box(V, F, bx - 2.3, yc, zb + 0.55, 0.08, 3.2, 0.9)     # front rail panel
        build("Pavilion_Balconies", V, F, (0.85, 0.85, 0.90), "Pavilion")
        V, F = [], []
        for sign in (-1, 1):                         # home + away dressing rooms, outside the outer wall
            add_box(V, F, A + CONC_OUT + 9.0, sign * 13.0, 2.1, 13.0, 10.0, 4.2)
            add_box(V, F, A + CONC_OUT + 9.0, sign * 13.0, 4.45, 13.6, 10.6, 0.3)   # roof slab
        build("Dressing_Rooms", V, F, (0.88, 0.82, 0.70), "Pavilion")
        V, F = [], []
        add_box(V, F, A + CONC_OUT + 1.6, 0.0, 1.5, 3.2, 3.0, 3.0)      # players' entrance lobby between the two rooms
        build("Players_Lobby", V, F, (0.60, 0.65, 0.75), "Pavilion")
        roof_top = 12.6
        V, F, VG, FG = [], [], [], []
        for yc in (-10.0, 0.0, 10.0):                # 3 elevated media / commentary boxes on the roof
            add_box(V, F, A + 14.0, yc, roof_top + 1.6, 4.6, 7.0, 3.2)
            add_box(VG, FG, A + 14.0 - 2.35, yc, roof_top + 1.9, 0.08, 6.4, 1.6)    # big glass front
        build("Media_Commentary_Boxes", V, F, (0.25, 0.28, 0.35), "Media")
        build("Media_Glass", VG, FG, (0.35, 0.65, 0.95), "Media", emit=0.6, rough=0.1)
        counts["balconies"], counts["media boxes"] = 8, 3

    # ===== hospitality suites =====
    if F_HOSPITALITY:
        V, F, VG, FG = [], [], [], []
        for k in HOSPITALITY_BLOCKS:
            tc = k * sector
            span = sector - 2.0 * (AISLE / r_mean) - 0.01
            n = 8
            for j in range(n):
                a0 = tc - span / 2 + span * j / n + 0.003
                a1 = tc - span / 2 + span * (j + 1) / n - 0.003
                add_ring_solid(V, F, STAND_BACK - 0.2, STAND_BACK + 3.2, a0, a1,
                               DECK_Z + BACK_WALL_H, DECK_Z + BACK_WALL_H + 3.0, 4)
                add_ring_solid(VG, FG, STAND_BACK - 0.32, STAND_BACK - 0.2, a0 + 0.002, a1 - 0.002,
                               DECK_Z + BACK_WALL_H + 0.5, DECK_Z + BACK_WALL_H + 2.5, 4)
        build("Hospitality_Suites", V, F, (0.93, 0.90, 0.82), "Hospitality")
        build("Suite_Glass", VG, FG, (0.30, 0.55, 0.80), "Hospitality", rough=0.1)
        counts["hospitality suites"] = 8 * len(HOSPITALITY_BLOCKS)

    # ===== dugouts, practice nets, super sopper, pitch cover =====
    if F_FIELD_EXTRAS:
        V, F = [], []
        for sign in (-1, 1):
            add_box(V, F, A - 4.5, sign * 16.0, 0.6, 2.4, 7.0, 1.2)              # sunken-look bench box
            add_box(V, F, A - 4.5, sign * 16.0, 1.75, 3.0, 7.6, 0.12)            # canopy
        build("Dugouts", V, F, (0.20, 0.30, 0.55), "Field")
        # practice nets: 4 lanes west of the stadium, outside the main ground
        V, F, VP, FP = [], [], [], []
        nx = -(A + CONC_OUT + 10.0)
        for lane in range(4):
            cx = nx - lane * 3.8
            add_box(VP, FP, cx, 0.0, 0.03, 3.0, 22.0, 0.06)                      # the lane's pitch strip
            for yy in (-11.0, -5.5, 0.0, 5.5, 11.0):                             # posts
                for xx in (-1.6, 1.6):
                    add_box(V, F, cx + xx, yy, 1.8, 0.1, 0.1, 3.6)
            for z in (1.2, 2.4, 3.55):                                           # rails = the net's wire
                for xx in (-1.6, 1.6):
                    add_box(V, F, cx + xx, 0.0, z, 0.04, 22.0, 0.04)
                for yy in (-11.0, 11.0):
                    add_box(V, F, cx, yy, z, 3.2, 0.04, 0.04)
            add_box(V, F, cx, 0.0, 3.6, 3.2, 22.0, 0.04)                          # roof wire
        build("Practice_Nets", V, F, (0.15, 0.15, 0.18), "Practice")
        build("Practice_Pitches", VP, FP, (0.75, 0.62, 0.38), "Practice", rough=1.0)
        # super sopper (rain-water machine) + pitch cover
        V, F = [], []
        add_box(V, F, -16.0, -9.0, 0.75, 2.6, 1.5, 1.0)
        add_cyl(V, F, -16.0 + 1.5, -9.0, 0.4, 0.4, 1.6, axis="y")
        add_box(V, F, -16.0 - 0.9, -9.0, 1.55, 0.2, 0.2, 0.7)
        build("Super_Sopper", V, F, (0.95, 0.80, 0.10), "Field")
        V, F = [], []
        if COVER_PITCH:
            add_box(V, F, 0.0, 0.0, 0.14, 6.0, 26.0, 0.06)
        else:
            add_cyl(V, F, PITCH_W + 3.0, -14.0, 0.45, 0.45, 6.0, axis="x")
        build("Pitch_Cover", V, F, (0.10, 0.35, 0.75), "Field")
        counts["practice lanes"] = 4

    # ===== giant screens + scoreboard on the stand back wall =====
    if F_SCREENS:
        VB, FB, VS, FS = [], [], [], []
        for k, w, h in ((3, 16.0, 6.0), (9, 16.0, 6.0), (6, 22.0, 5.0)):         # N, S screens; W scoreboard
            tc = k * sector
            rot = normal_angle(STAND_BACK, tc)
            tx, ty = tangent(rot)
            x, y = ell(STAND_BACK, tc)
            zc = DECK_Z + BACK_WALL_H + 2.0 + h / 2.0
            add_box(VB, FB, x, y, zc, 0.7, w + 0.6, h + 0.6, rot)                   # frame
            nx_, ny_ = math.cos(rot), math.sin(rot)
            add_box(VS, FS, x - nx_ * 0.4, y - ny_ * 0.4, zc, 0.1, w, h, rot)        # lit face, toward the field
            for sgn in (-1, 1):                                                       # two legs
                add_box(VB, FB, x + tx * sgn * (w / 2 - 1.0), y + ty * sgn * (w / 2 - 1.0),
                        DECK_Z + BACK_WALL_H + 1.0, 0.5, 0.5, 2.0, rot)
        build("Screen_Frames", VB, FB, (0.10, 0.10, 0.12), "Screens")
        build("Giant_Screens_and_Scoreboard", VS, FS, (0.15, 0.35, 0.95), "Screens", emit=3.0)
        counts["screens"] = 3

    # ===== concourse facilities + accessible lifts =====
    if F_CONCOURSE_FACILITIES:
        kinds = ["Food_Stall", "Merch_Shop", "Food_Stall", "Restroom", "Food_Stall",
                 "First_Aid", "Merch_Shop", "Accessible_Restroom"]
        rgbs = {"Food_Stall": (0.95, 0.55, 0.10), "Merch_Shop": (0.75, 0.20, 0.70), "Restroom": (0.25, 0.55, 0.85),
                "First_Aid": (0.95, 0.95, 0.95), "Accessible_Restroom": ACCESS_RGB}
        geo = {k: ([], []) for k in rgbs}
        VR, FR = [], []                                   # red-cross roofs for first aid
        n_by = {k: 0 for k in rgbs}
        step = 7.0
        clear = 8.0                                        # keep clear zones beside tunnel access points
        for g in range(NUM_TUNNELS):
            ta = tunnel_t[g] + clear / r_mean
            tb = tunnel_t[(g + 1) % NUM_TUNNELS] + (TAU if g == NUM_TUNNELS - 1 else 0.0) - clear / r_mean
            i = 0
            t = ta + 2.5 / r_mean
            while t < tb - 2.5 / r_mean:
                kind = kinds[i % len(kinds)]
                x, y = ell(CONC_OUT - 0.4 - 0.55, t)
                rot = normal_angle(CONC_OUT, t)
                V, F = geo[kind]
                add_box(V, F, x, y, DECK_Z + 1.5, 1.1, 5.0, 3.0, rot)
                if kind == "First_Aid":
                    add_box(VR, FR, x - math.cos(rot) * 0.6, y - math.sin(rot) * 0.6, DECK_Z + 2.0, 0.05, 1.6, 0.4, rot)
                    add_box(VR, FR, x - math.cos(rot) * 0.6, y - math.sin(rot) * 0.6, DECK_Z + 2.0, 0.05, 0.4, 1.6, rot)
                n_by[kind] += 1
                i += 1
                t += step / r_mean
        for kind, (V, F) in geo.items():
            if V:
                build("Facility_" + kind, V, F, rgbs[kind], "Facilities")
        build("First_Aid_Crosses", VR, FR, (0.85, 0.05, 0.05), "Facilities")
        counts.update({k.lower(): v for k, v in n_by.items()})

    print("  Extras        : " + ", ".join("%s %d" % (k, v) for k, v in counts.items()))


# ------------------------------ BUILD -------------------------------------
def build_stadium():
    scene = bpy.context.scene
    if CLEAR_SCENE:
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        for c in list(bpy.data.collections):
            bpy.data.collections.remove(c)
    _collections.clear()

    # Eight independent evacuation routes distributed around the full stadium perimeter.
    # The 30-degree starting offset avoids placing a tunnel on the main pavilion axis.
    start_angle = math.radians(TUNNEL_START_ANGLE_DEG)
    tunnel_t = [start_angle + k * TAU / NUM_TUNNELS for k in range(NUM_TUNNELS)]

    # ---- ground, apron, field, boundary rope, pitch, sight screens ----
    # Exterior site ground is a surface mesh with eight openings for the outside
    # stairwells. A solid ground box would cap the stair exits and hide the route.
    GV, GF = [], []
    nx = int(PLOT_L)
    ny = int(PLOT_W)
    x0, y0 = -PLOT_L / 2.0, -PLOT_W / 2.0
    for j in range(ny + 1):
        for i in range(nx + 1):
            GV.append((x0 + i, y0 + j, -0.10))

    def is_exit_stairwell_cell(cx, cy):
        for ang in tunnel_t:
            d_mid = CONC_OUT + TUNNEL_OUTSIDE_RUN - TUNNEL_EXIT_STAIR_RUN / 2.0
            ex, ey = ell(d_mid, ang)
            rot = normal_angle(d_mid, ang)
            rx, ry = math.cos(rot), math.sin(rot)
            tx, ty = -ry, rx
            dx, dy = cx - ex, cy - ey
            along = dx * rx + dy * ry
            across = dx * tx + dy * ty
            if (abs(along) <= TUNNEL_EXIT_STAIR_RUN / 2.0 + 0.6 and
                    abs(across) <= TUNNEL_W / 2.0 + 0.7):
                return True
        return False

    row = nx + 1
    for j in range(ny):
        for i in range(nx):
            cx, cy = x0 + i + 0.5, y0 + j + 0.5
            if is_exit_stairwell_cell(cx, cy):
                continue
            a = j * row + i
            GF.append((a, a + 1, a + row + 1, a + row))
    build("Exterior_Ground_With_Eight_Exit_Openings", GV, GF,
          (0.45, 0.47, 0.42), "Site", rough=1.0)

    V, F = [], []
    add_ring_solid(V, F, 0.0, GAP, 0, TAU, 0.0, 0.02, 180, caps=False)
    build("Apron", V, F, (0.30, 0.55, 0.25), "Field", rough=1.0)

    V, F = [], []
    add_ellipse_disc(V, F, A, B, 0.03)
    build("Continuous_Uninterrupted_Outfield", V, F,
          (0.18, 0.52, 0.18), "Field", rough=1.0)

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
        nm = "Stand_Block_%02d" % (k + 1) + ("_Pavilion" if k == 0 else "")
        if F_BLOCK_SEATING:
            build(nm, V, F, (0.60, 0.60, 0.62), "Stands")
            # thin coloured seat strips on every row, in this block's colour
            VS, FS, VA, FA = [], [], [], []
            half_acc = ACC_HALF / ((A + B) / 2.0 + STAND_BACK)
            for r in range(ROWS):
                d0, d1 = GAP + r * ROW_DEPTH + 0.12, GAP + (r + 1) * ROW_DEPTH - 0.12
                z0, z1 = (r + 1) * RISE, (r + 1) * RISE + 0.04
                ta, tb = t0 + 0.002, t1 - 0.002
                if r == ROWS - 1:                  # top row: wheelchair bay in the middle, level with the deck
                    add_ring_solid(VS, FS, d0, d1, ta, tc - half_acc, z0, z1, 6)
                    add_ring_solid(VS, FS, d0, d1, tc + half_acc, tb, z0, z1, 6)
                    add_ring_solid(VA, FA, d0 - 0.1, d1 + 0.05, tc - half_acc, tc + half_acc, z0, z1 + 0.01, 8)
                else:
                    add_ring_solid(VS, FS, d0, d1, ta, tb, z0, z1, 8)
            build("Seats_Block_" + BLOCK_NAMES[k], VS, FS, BLOCK_COLOURS[k], "Seating")
            build("Accessible_Bay_Block_" + BLOCK_NAMES[k], VA, FA, ACCESS_RGB, "Accessible")
        else:
            colour = (0.10, 0.25, 0.60) if k == 0 else ((0.75, 0.10, 0.10) if k % 2 else (0.72, 0.72, 0.75))
            build(nm, V, F, colour, "Stands")

    # ---- rear wall: standard block vomitories plus eight distributed emergency passages ----
    V, F = [], []
    wall_radius = (A + B) / 2.0 + STAND_BACK
    opening_intervals = []
    for k in range(NUM_BLOCKS):
        ang = k * sector
        half = (VOM_W / 2.0) / wall_radius
        opening_intervals.append((ang - half, ang + half))
    for ang in tunnel_t:
        half = ((TUNNEL_W + 0.6) / 2.0) / wall_radius
        opening_intervals.append((ang - half, ang + half))

    normalized = []
    for lo, hi in opening_intervals:
        while lo < 0:
            lo += TAU
            hi += TAU
        while lo >= TAU:
            lo -= TAU
            hi -= TAU
        if hi <= TAU:
            normalized.append((lo, hi))
        else:
            normalized.append((lo, TAU))
            normalized.append((0.0, hi - TAU))
    normalized.sort()
    merged = []
    for lo, hi in normalized:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))

    for i, (_, gap_end) in enumerate(merged):
        next_start = merged[(i + 1) % len(merged)][0]
        if i == len(merged) - 1:
            next_start += TAU
        if next_start > gap_end:
            add_ring_solid(V, F, STAND_BACK - 0.2, STAND_BACK + 0.2,
                           gap_end, next_start, DECK_Z, DECK_Z + BACK_WALL_H, 8)
    build("Stand_Back_Wall_With_Distributed_Emergency_Openings", V, F,
          (0.80, 0.78, 0.72), "Stands")
    V, F = [], []                                           # dark floor plates mark the openings
    for k in range(NUM_BLOCKS):
        mark_angle = k * sector
        # Do not place decorative floor plates across the wider emergency stair openings.
        near_emergency_route = any(
            abs((mark_angle - ang + math.pi) % TAU - math.pi) <
            ((TUNNEL_W + 0.8) / 2.0) / wall_radius
            for ang in tunnel_t
        )
        if near_emergency_route:
            continue
        x, y = ell(STAND_BACK, mark_angle)
        add_box(V, F, x, y, DECK_Z + 0.08, 1.6, VOM_W, 0.04,
                normal_angle(STAND_BACK, mark_angle))
    build("Vomitory_Marks", V, F, (0.05, 0.05, 0.05), "Stands")

    # ---- widened concourse deck with eight openings for underground access stairs ----
    r_mean = (A + B) / 2.0 + CONC_OUT
    half_opening = ((TUNNEL_W + TUNNEL_CLEAR) / 2.0) / r_mean

    # Build the concourse deck as separated arcs, leaving a clear access slot at each tunnel.
    V, F = [], []
    for k in range(NUM_TUNNELS):
        a0 = tunnel_t[k] + half_opening
        a1 = tunnel_t[(k + 1) % NUM_TUNNELS] + (TAU if k == NUM_TUNNELS - 1 else 0.0) - half_opening
        add_ring_solid(V, F, STAND_BACK, CONC_OUT, a0, a1,
                       0.0, DECK_Z, 24, caps=False)
    build("Widened_Concourse_Deck_With_Tunnel_Openings", V, F,
          (0.62, 0.62, 0.64), "Concourse", rough=1.0)

    # Continuous raised outer retaining wall. The underground passages pass
    # beneath this wall, so there are no above-ground gate openings or gate frames.
    V, F = [], []
    add_ring_solid(V, F, CONC_OUT - 0.4, CONC_OUT, 0, TAU,
                   DECK_Z, DECK_Z + WALL_H, 180, caps=False)
    build("Continuous_Outer_Retaining_Wall_No_Gates", V, F,
          (0.85, 0.82, 0.75), "Concourse")

    # Routes pass below the stands/concourse and open outside the stadium perimeter.
    build_underground_tunnels(tunnel_t)

    # ---- pavilion building + roof (east side, over block 1) ----
    px = A + STAND_BACK + CONCOURSE / 2.0                  # centre of concourse depth
    V, F = [], []
    # raised on top of the outer wall (WALL_H = 4 m clear height) so people walk UNDER it
    add_box(V, F, px, 0.0, DECK_Z + WALL_H + 4.0, CONCOURSE, 36.0, 8.0)
    build("Pavilion_Building", V, F, (0.92, 0.92, 0.95), "Pavilion")

    roof_x0, roof_x1 = A + GAP, A + STAND_BACK
    V, F = [], []
    add_box(V, F, (roof_x0 + roof_x1) / 2.0, 0.0, 12.3, roof_x1 - roof_x0, 44.0, 0.6)
    for sign in (-1, 1):
        add_box(V, F, roof_x0 + 1.0, sign * 20.0, 6.0, 0.6, 0.6, 12.0)   # front columns
    build("Pavilion_Roof", V, F, (0.20, 0.20, 0.25), "Pavilion")

    add_features(sector, tunnel_t)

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
    px_parking = PLOT_L / 2.0 - 10.0
    for sign in (-1, 1):
        add_box(V, F, sign * px_parking, 0.0, 0.05, 15.0, 60.0, 0.1)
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
    cam_data.clip_start = 1.0
    cam_data.clip_end = 2000.0
    cam = bpy.data.objects.new("Camera", cam_data)

    # a larger near-clip in every 3D viewport also removes depth flicker on the big flat field
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    for space in area.spaces:
                        if space.type == 'VIEW_3D':
                            space.clip_start = 0.5
                            space.clip_end = 2000.0
    except Exception as exc:                      # harmless if run without a window
        print("viewport clip not changed:", exc)
    scene.collection.objects.link(cam)
    scene.camera = cam

    views = {
        "1_aerial": ((0, -270, 170), (0, 0, 0)),
        "2_field_level": ((0, -50, 1.7), (0, 95, 6)),
        "3_outside_tunnel_exit": (ell(CONC_OUT + TUNNEL_OUTSIDE_RUN + 10.0, tunnel_t[1]) + (18,), ell(CONC_OUT + TUNNEL_OUTSIDE_RUN - 3.0, tunnel_t[1]) + (1.5,)),
        "4_pavilion": ((150, -55, 24), (95, 0, 12)),
    }
    look_at(cam, *views["1_aerial"])

    print("=" * 52)
    print("Stadium built")
    print("  Seats         : %d blocks x %d rows x %d = %d" % (NUM_BLOCKS, ROWS, SEATS_PER_ROW, TOTAL_SEATS))
    print("  Back-row top  : %.1f m" % BACK_H)
    print("  Underground tunnels : %d x %.1f m clear width" % (NUM_TUNNELS, TUNNEL_W))
    print("  External gates/ramps: removed")
    print("  Tunnel destination  : outside stadium perimeter")
    print("  Tunnel layout       : %d separate exits around stadium" % NUM_TUNNELS)
    print("  Exit spacing        : 45 degrees around the stadium")
    print("  Cricket outfield    : continuous and unobstructed")
    print("  Boundary apron      : clear; no tunnel mouths")
    print("  Rear/outer walls    : eight aligned tunnel passages")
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