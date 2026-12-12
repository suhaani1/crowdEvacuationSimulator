"""
Load the crowd simulation into Blender (animated people inside your stadium)
============================================================================
STEPS
  1. Run stadium_crowd_sim.py  ->  creates crowd_out/crowd_positions.npz
  2. In Blender, first run stadium_blender.py (builds the stadium).
  3. Open a NEW text block in the Scripting tab, paste THIS file, set NPZ_PATH
     below, and press Run Script (Alt+P).
  4. Press Space (play) in the timeline. Each person is a small box coloured by
     the gate they are heading to. Works for 100 or 10,000 people.

All people live in ONE mesh object whose vertices are moved every frame by a
frame-change handler. That is why 10,000 people stay fast (10,000 separate
animated objects would not).
"""
import math
import os

import numpy as np

try:
    import bpy
except ImportError:
    bpy = None

# ------------------------------ SETTINGS -----------------------------------
NPZ_PATH = r"C:\Users\Suyash Choudhary\Downloads\crowdEvacuationSimulator-main\crowdEvacuationSimulator-main\crowd_out_yourmodel\crowd_positions.npz"
SPEED_UP = 10.0        # 10 = playback runs 10x faster than real time
FPS = 24
PERSON_W = 0.45        # body width (m)
PERSON_H = 1.70        # standing height (m)
HIDE_Z = -50.0         # finished people are parked under the ground
# 8 gate colours (R, G, B)
GATE_COLOURS = [(0.90, 0.20, 0.20), (0.95, 0.60, 0.10), (0.95, 0.90, 0.15), (0.30, 0.75, 0.30),
                (0.20, 0.70, 0.85), (0.25, 0.35, 0.90), (0.60, 0.30, 0.80), (0.90, 0.40, 0.70)]


# ------------------------ PURE-NUMPY PART (testable) -----------------------
def load_crowd(path):
    d = np.load(path)
    frames = d["frames"]                     # (F, N, 3) int16, centimetres, x y z
    times = d["times"].astype(np.float64)    # (F,) seconds
    gate = d["gate"].astype(np.int64)        # (N,) gate each person heads for
    return frames, times, gate


def positions_at(frames, times, sim_t):
    """Position (N, 3) in metres at simulation time sim_t, with linear interpolation.
    Returns NaN for people who have already left the stadium."""
    sim_t = min(max(sim_t, times[0]), times[-1])
    k = int(np.searchsorted(times, sim_t, side="right") - 1)
    k = min(max(k, 0), len(times) - 2)
    w = (sim_t - times[k]) / (times[k + 1] - times[k])
    a = frames[k].astype(np.float32) / 100.0
    b = frames[k + 1].astype(np.float32) / 100.0
    gone_a, gone_b = frames[k][:, 0] == -32768, frames[k + 1][:, 0] == -32768
    p = a * (1.0 - w) + b * w
    if w < 1.0:
        p[gone_b & ~gone_a] = a[gone_b & ~gone_a]    # in the frame they leave, hold position
        p[gone_a] = np.nan
    else:                                            # at/after the last frame: show frame b only
        p = b.copy()
        p[gone_b] = np.nan
    return p


def box_template(w, h):
    """8 corner offsets of a standing box (x, y, z) relative to the feet."""
    hw = w / 2.0
    return np.array([(-hw, -hw, 0), (hw, -hw, 0), (hw, hw, 0), (-hw, hw, 0),
                     (-hw, -hw, h), (hw, -hw, h), (hw, hw, h), (-hw, hw, h)], np.float32)


BOX_FACES = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


def vertex_array(pos, template):
    """(N,3) feet positions -> (N*8*3,) flat float32 vertex coordinates."""
    p = pos.copy()
    gone = np.isnan(p[:, 0])
    p[gone] = (0.0, 0.0, HIDE_Z)
    return (p[:, None, :] + template[None, :, :]).astype(np.float32).ravel()


# ------------------------------ BLENDER PART --------------------------------
def build_crowd():
    frames, times, gate = load_crowd(NPZ_PATH)
    n = frames.shape[1]
    template = box_template(PERSON_W, PERSON_H)

    # remove an old crowd if the script is run twice
    old = bpy.data.objects.get("Crowd")
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    for h in list(bpy.app.handlers.frame_change_pre):
        if getattr(h, "__name__", "") == "crowd_update":
            bpy.app.handlers.frame_change_pre.remove(h)

    # one mesh: n boxes
    first = positions_at(frames, times, 0.0)
    verts = vertex_array(first, template).reshape(-1, 3)
    faces = [tuple(int(i * 8 + v) for v in f) for i in range(n) for f in BOX_FACES]
    mesh = bpy.data.meshes.new("CrowdMesh")
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.update()

    # one material per gate, assigned face by face
    for g, rgb in enumerate(GATE_COLOURS):
        name = "Crowd_gate_%d" % (g + 1)
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = (*rgb, 1.0)
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", np.repeat(gate % len(GATE_COLOURS), 6).astype(np.int32))

    obj = bpy.data.objects.new("Crowd", mesh)
    bpy.context.scene.collection.objects.link(obj)

    # timeline length
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = int(math.ceil(times[-1] / SPEED_UP * FPS)) + 1

    def crowd_update(scene, *args):
        sim_t = (scene.frame_current - 1) / FPS * SPEED_UP
        pos = positions_at(frames, times, sim_t)
        mesh.vertices.foreach_set("co", vertex_array(pos, template))
        mesh.update()

    bpy.app.handlers.frame_change_pre.append(crowd_update)
    scene.frame_set(1)
    print("Crowd loaded: %d people, %.0f s of simulation -> %d frames at %dx speed"
          % (n, times[-1], scene.frame_end, SPEED_UP))


if bpy is not None:
    build_crowd()
