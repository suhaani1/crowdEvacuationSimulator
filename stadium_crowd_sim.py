#!/usr/bin/env python3
"""
Crowd Evacuation Simulator: 10,000 people, Social Force Model (Helbing et al.)
==============================================================================
Uses the SAME stadium geometry as stadium_blender.py / Stadium_Design_Spec.xlsx
(12 stand blocks x 14 rows x 60 seats, 12 vomitories, 6 m concourse, 8 gates).

INSTALL (once):   pip install numpy scipy numba matplotlib
RUN:              python stadium_crowd_sim.py                    # normal evacuation
                  python stadium_crowd_sim.py --panic            # panic / stampede-like
                  python stadium_crowd_sim.py --block 3          # gate 3 is blocked
                  python stadium_crowd_sim.py --agents 1000      # quick test (seconds)
                  python stadium_crowd_sim.py --video            # also write crowd.mp4
OUTPUT (folder crowd_out/):
    crowd_positions.npz   every agent's position every 0.5 s  -> load in Blender
    evac_curve.png        % evacuated vs time (total and per gate)
    density_peak.png      peak crowd density map (crush-risk zones)
    gate_flow.csv         people through each gate, peak flow
    summary.json          headline numbers for your report

HOW THE PIPELINE WORKS (matches the steps in the guide)
    1  geometry      walkable area, walls, gates, vomitories      (build_world)
    2  seats         one agent per seat                           (seat_positions)
    3  navigation    "floor field" = shortest-path direction      (fast_sweep)
                     to each gate, computed once
    4  agents        radius, mass, desired speed, delay, gate     (make_agents)
    5  SFM           3 forces per agent, every 0.01 s             (compute_accel)
    6  outputs       evacuation curve, densities, flows, video    (analyse)

SOCIAL FORCE MODEL (per agent i, mass m_i):
    m_i dv_i/dt = m_i (v0_i e_i - v_i)/tau            (1) driving force
                + sum_j [ A exp((r_ij - d_ij)/B) + k g(r_ij - d_ij) ] n_ij
                        + kappa g(r_ij - d_ij) (dv_ji . t_ij) t_ij   (2) people
                + sum_W [ A exp((r_i - d_iW)/B) + k g(r_i - d_iW) ] n_iW
                        - kappa g(r_i - d_iW) (v_i . t_iW) t_iW      (3) walls
    g(x) = x if x > 0 else 0   (physical contact only when bodies touch)
    e_i  = direction of the shortest path to the agent's gate        (floor field)

SIMPLIFICATIONS (state them in your report): flat 2-D movement; seats are not
obstacles (people step over them); the stand is one open floor; the pavilion's
ground level is treated as open; no smoke/fire; the field is fenced off.
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np
from numba import njit, prange
from scipy.ndimage import distance_transform_edt

# =============================== PARAMETERS =================================
# ---- stadium geometry (identical to the Blender script) ----
FIELD_L, FIELD_W = 150.0, 130.0          # boundary oval (m)
GAP = 8.0                                # boundary -> first row (m)
NUM_BLOCKS, ROWS, SEATS_PER_ROW = 12, 14, 60
ROW_DEPTH, RISE, AISLE = 0.8, 0.4, 1.2
NUM_GATES, GATE_W = 8, 3.6
VOM_W = 2.4                              # vomitory (stand exit tunnel) width
CONCOURSE = 6.0

A, B = FIELD_L / 2.0, FIELD_W / 2.0
STAND_BACK = GAP + ROWS * ROW_DEPTH      # 19.2
CONC_OUT = STAND_BACK + CONCOURSE        # 25.2
TAU2 = 2.0 * math.pi
FMAX = 3.0e4                             # N, numerical safety cap on any single contact force
EXIT_LINE = CONC_OUT + 3.0               # agents are "evacuated" once 3 m outside a gate

# ---- Social Force Model constants (Helbing, Farkas, Vicsek 2000) ----
SFM_A = 2000.0       # N      strength of social repulsion
SFM_B = 0.08         # m      range of social repulsion
SFM_K = 1.2e5        # kg/s^2 body compression stiffness
SFM_KAPPA = 2.4e5    # kg/(m s) sliding friction
SFM_TAU = 0.5        # s      relaxation time (how fast people reach desired speed)

# ---- grid used for walls and floor fields ----
XMIN, XMAX, YMIN, YMAX = -110.0, 110.0, -100.0, 100.0
H = 0.25                                 # grid cell (m)


# ============================ 1. GEOMETRY ===================================
def offset_d(X, Y):
    """For each point return d such that it lies on the ellipse (A+d, B+d).
    This is the same 'offset ellipse' the Blender script uses for every ring."""
    lo = np.full(X.shape, -B + 0.01)
    hi = np.full(X.shape, 400.0)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        big = (X / (A + mid)) ** 2 + (Y / (B + mid)) ** 2 > 1.0
        lo = np.where(big, mid, lo)
        hi = np.where(big, hi, mid)
    return 0.5 * (lo + hi)


def terrace_height(x, y):
    """Height of the floor under a person (stepped stands), for 3-D display."""
    d = offset_d(x, y)
    z = np.where((d >= GAP) & (d < STAND_BACK),
                 (np.floor((d - GAP) / ROW_DEPTH) + 1) * RISE, 0.0)
    return z


def build_world(blocked_gate=None):
    """Return dict with wall mask, signed distance field, exit labels, picture."""
    nx, ny = int((XMAX - XMIN) / H), int((YMAX - YMIN) / H)
    xs = XMIN + (np.arange(nx) + 0.5) * H
    ys = YMIN + (np.arange(ny) + 0.5) * H
    X, Y = np.meshgrid(xs, ys)
    d = offset_d(X, Y)
    tt = np.arctan2(Y / (B + d), X / (A + d)) % TAU2
    scale = np.sqrt(((A + d) * np.sin(tt)) ** 2 + ((B + d) * np.cos(tt)) ** 2)

    def lateral(tc):                      # metres along the wall from angle tc
        dt = (tt - tc + math.pi) % TAU2 - math.pi
        return np.abs(dt) * scale

    vom_t = [k * TAU2 / NUM_BLOCKS for k in range(NUM_BLOCKS)]
    gate_t = [(k + 0.5) * TAU2 / NUM_GATES for k in range(NUM_GATES)]
    lat_vom = np.min([lateral(t) for t in vom_t], axis=0)
    lat_gate_all = np.array([lateral(t) for t in gate_t])
    lat_gate = lat_gate_all.min(axis=0)
    nearest_gate = lat_gate_all.argmin(axis=0)

    open_gate = np.zeros_like(lat_gate, dtype=bool)
    for g in range(NUM_GATES):
        if blocked_gate is not None and g == blocked_gate:
            continue
        open_gate |= lat_gate_all[g] < GATE_W / 2.0

    field = d < GAP                                              # fenced-off pitch
    back_wall = (np.abs(d - STAND_BACK) < 0.2) & ~(lat_vom < VOM_W / 2.0)
    outer_wall = (d > CONC_OUT - 0.4) & (d <= CONC_OUT) & ~open_gate
    outside = d > CONC_OUT
    # outside the gates only a small forecourt (8 m either side of a gate) is walkable
    void = (d > CONC_OUT + 6.0) | (outside & (lat_gate > 8.0))
    wall = field | back_wall | outer_wall | void
    free = ~wall

    sdf = np.where(free, (distance_transform_edt(free) - 0.5) * H,
                   -(distance_transform_edt(wall) - 0.5) * H).astype(np.float32)
    gy, gx = np.gradient(sdf, H)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    mag[mag < 1e-6] = 1.0
    sgx, sgy = (gx / mag).astype(np.float32), (gy / mag).astype(np.float32)

    sink = free & (d >= EXIT_LINE)
    label = nearest_gate.astype(np.int16)

    # picture for plots: white = walkable, green = pitch, black = walls
    bg = np.full((ny, nx, 3), 255, np.uint8)
    bg[field] = (200, 230, 200)
    bg[back_wall | outer_wall] = (40, 40, 40)
    bg[void & ~field] = (235, 235, 235)
    return dict(nx=nx, ny=ny, free=free, sdf=sdf, sgx=sgx, sgy=sgy, sink=sink,
                label=label, d=d, tt=tt, bg=bg, gate_t=gate_t, vom_t=vom_t)


# ======================= 3. FLOOR FIELD (NAVIGATION) =========================
INF = 1.0e9


@njit(cache=True)
def fast_sweep(T, free, slow, h):
    """Fast Sweeping Method: solves |grad T| = slow  (T = walking cost to exit).
    Sources must already hold T = 0; everything else INF."""
    ny, nx = T.shape
    for _ in range(200):
        changed = 0
        for sweep in range(4):
            i0, i1, di = (0, ny, 1) if sweep < 2 else (ny - 1, -1, -1)
            j0, j1, dj = (0, nx, 1) if sweep % 2 == 0 else (nx - 1, -1, -1)
            i = i0
            while i != i1:
                j = j0
                while j != j1:
                    if free[i, j] and T[i, j] > 0.0:
                        a = INF
                        if i > 0 and T[i - 1, j] < a:
                            a = T[i - 1, j]
                        if i < ny - 1 and T[i + 1, j] < a:
                            a = T[i + 1, j]
                        b = INF
                        if j > 0 and T[i, j - 1] < b:
                            b = T[i, j - 1]
                        if j < nx - 1 and T[i, j + 1] < b:
                            b = T[i, j + 1]
                        if a < INF or b < INF:
                            s = slow[i, j] * h
                            lo = min(a, b)
                            if abs(a - b) >= s:
                                t = lo + s
                            else:
                                t = 0.5 * (a + b + math.sqrt(2.0 * s * s - (a - b) ** 2))
                            if t < T[i, j] - 1e-9:
                                T[i, j] = t
                                changed += 1
                    j += dj
                i += di
        if changed == 0:
            break


@njit(cache=True)
def direction_field(T, free, h):
    """Unit vector pointing 'downhill' (towards the exit) in every free cell."""
    ny, nx = T.shape
    dx = np.zeros((ny, nx), np.float32)
    dy = np.zeros((ny, nx), np.float32)
    ok = INF / 2.0
    for i in range(ny):
        for j in range(nx):
            if not free[i, j] or T[i, j] >= ok:
                continue
            c = T[i, j]
            lv = j > 0 and T[i, j - 1] < ok
            rv = j < nx - 1 and T[i, j + 1] < ok
            dv = i > 0 and T[i - 1, j] < ok
            uv = i < ny - 1 and T[i + 1, j] < ok
            gx = 0.0
            gy = 0.0
            if lv and rv:
                gx = (T[i, j + 1] - T[i, j - 1]) / (2 * h)
            elif rv:
                gx = (T[i, j + 1] - c) / h
            elif lv:
                gx = (c - T[i, j - 1]) / h
            if dv and uv:
                gy = (T[i + 1, j] - T[i - 1, j]) / (2 * h)
            elif uv:
                gy = (T[i + 1, j] - c) / h
            elif dv:
                gy = (c - T[i - 1, j]) / h
            m = math.sqrt(gx * gx + gy * gy)
            if m > 1e-9:
                dx[i, j] = -gx / m
                dy[i, j] = -gy / m
    return dx, dy


def build_floor_fields(world, blocked_gate=None):
    free, sdf, label, sink = world["free"], world["sdf"], world["label"], world["sink"]
    # walking is "slower" next to walls -> paths run down the middle of doors
    slow = (1.0 + 3.0 * np.exp(-np.maximum(sdf, 0.0) / 0.6)).astype(np.float64)
    G = NUM_GATES
    dirx = np.zeros((G, world["ny"], world["nx"]), np.float32)
    diry = np.zeros_like(dirx)
    Tfields = np.full((G, world["ny"], world["nx"]), np.float32(INF), np.float32)
    for g in range(G):
        if blocked_gate is not None and g == blocked_gate:
            continue
        T = np.full(free.shape, INF)
        T[sink & (label == g)] = 0.0
        fast_sweep(T, free, slow, H)
        dirx[g], diry[g] = direction_field(T, free, H)
        Tfields[g] = T.astype(np.float32)
    return dirx, diry, Tfields


# ========================= 2 & 4. SEATS AND AGENTS ===========================
def seat_positions():
    """One (x, y) per seat; identical layout to the Blender stands."""
    sector = TAU2 / NUM_BLOCKS
    aisle_ang = AISLE / ((A + B) / 2.0 + STAND_BACK)
    pts, blk = [], []
    for k in range(NUM_BLOCKS):
        tc = k * sector
        t0, t1 = tc - sector / 2 + aisle_ang / 2, tc + sector / 2 - aisle_ang / 2
        for r in range(ROWS):
            d = GAP + (r + 0.5) * ROW_DEPTH
            for i in range(SEATS_PER_ROW):
                t = t0 + (i + 0.5) / SEATS_PER_ROW * (t1 - t0)
                pts.append(((A + d) * math.cos(t), (B + d) * math.sin(t)))
                blk.append(k)
    return np.array(pts), np.array(blk)


def make_agents(n, world, Tfields, blocked_gate, panic, familiar, rng, radius=0.30,
                speed=None, delay_max=None):
    seats, _ = seat_positions()
    if n > len(seats):
        raise SystemExit("only %d seats" % len(seats))
    pick = rng.choice(len(seats), n, replace=False)           # which seats are occupied
    pos = seats[pick] + rng.normal(0, 0.02, (n, 2))           # tiny jitter breaks symmetry

    rad = rng.uniform(radius - 0.02, radius + 0.02, n)        # body half-width (m)
    mass = rng.uniform(60.0, 90.0, n)                         # kg
    # ASSUMPTIONS you can change from the command line: --speed and --delay
    if panic:
        v0 = np.clip(rng.normal(speed or 1.8, 0.25, n), 1.2, 2.5)     # running / pushing
        delay = rng.uniform(0.0, 5.0 if delay_max is None else delay_max, n)
    else:
        v0 = np.clip(rng.normal(speed or 1.2, 0.2, n), 0.7, 2.0)      # walking speed (m/s)
        delay = rng.uniform(0.0, 30.0 if delay_max is None else delay_max, n)   # stand-up delay (s)

    # gate choice: nearest by walking distance, but a share use another of the 3 nearest gates
    ix = np.clip(((pos[:, 0] - XMIN) / H).astype(int), 0, world["nx"] - 1)
    iy = np.clip(((pos[:, 1] - YMIN) / H).astype(int), 0, world["ny"] - 1)
    cost = Tfields[:, iy, ix].T.copy()                        # (n, gates)
    open_g = np.array([g for g in range(NUM_GATES) if g != blocked_gate])
    rank = np.argsort(cost[:, open_g], axis=1)                # gates sorted by walking distance
    nearest = open_g[rank[:, 0]]
    alt = open_g[rank[np.arange(n), rng.integers(0, min(3, len(open_g)), n)]]   # one of the 3 nearest
    gate = np.where(rng.random(n) < familiar, alt, nearest).astype(np.int64)
    return pos, rad, mass, v0, delay, gate


# ============================ 5. THE SFM ENGINE ==============================
@njit(cache=True)
def bil(arr, x, y, nx, ny):
    """Bilinear interpolation on the wall grid (cell centres at (i+0.5)*H)."""
    fx = (x - XMIN) / H - 0.5
    fy = (y - YMIN) / H - 0.5
    j = int(math.floor(fx))
    i = int(math.floor(fy))
    if j < 0:
        j = 0
    if j > nx - 2:
        j = nx - 2
    if i < 0:
        i = 0
    if i > ny - 2:
        i = ny - 2
    tx = min(max(fx - j, 0.0), 1.0)
    ty = min(max(fy - i, 0.0), 1.0)
    return ((1 - tx) * (1 - ty) * arr[i, j] + tx * (1 - ty) * arr[i, j + 1]
            + (1 - tx) * ty * arr[i + 1, j] + tx * ty * arr[i + 1, j + 1])


@njit(cache=True)
def build_cells(px, py, alive, ncx, ncy, cell_start, cell_fill, cell_items, cell_of):
    """Bucket agents into 1 m x 1 m cells so each agent only checks its neighbours
    (without this, 10,000 agents = 100 million pair checks per step)."""
    ncell = ncx * ncy
    for c in range(ncell + 1):
        cell_start[c] = 0
    n = px.shape[0]
    for i in range(n):
        if alive[i]:
            cx = min(max(int(px[i] - XMIN), 0), ncx - 1)
            cy = min(max(int(py[i] - YMIN), 0), ncy - 1)
            c = cy * ncx + cx
            cell_of[i] = c
            cell_start[c + 1] += 1
    for c in range(ncell):
        cell_start[c + 1] += cell_start[c]
        cell_fill[c] = cell_start[c]
    for i in range(n):
        if alive[i]:
            c = cell_of[i]
            cell_items[cell_fill[c]] = i
            cell_fill[c] += 1


@njit(parallel=True, cache=True)
def compute_accel(px, py, vx, vy, rad, mass, v0, t_start, gate, alive, t, dt, ax, ay,
                  cell_start, cell_items, ncx, ncy,
                  sdf, sgx, sgy, dirx, diry, nx, ny,
                  A_, B_, k_, kappa_, tau_):
    n = px.shape[0]
    for i in prange(n):
        # seated agents (still in their pre-movement delay) do not move
        if (not alive[i]) or t < t_start[i]:
            ax[i] = 0.0
            ay[i] = 0.0
            continue
        xi, yi, vxi, vyi, ri = px[i], py[i], vx[i], vy[i], rad[i]

        # (1) DRIVING FORCE: accelerate towards desired velocity v0 * e
        ix = min(max(int((xi - XMIN) / H), 0), nx - 1)
        iy = min(max(int((yi - YMIN) / H), 0), ny - 1)
        g = gate[i]
        ex = dirx[g, iy, ix]
        ey = diry[g, iy, ix]
        fx = mass[i] * (v0[i] * ex - vxi) / tau_
        fy = mass[i] * (v0[i] * ey - vyi) / tau_

        # (2) PEOPLE: social repulsion + body contact + friction
        cx = min(max(int(xi - XMIN), 0), ncx - 1)
        cy = min(max(int(yi - YMIN), 0), ncy - 1)
        for yy in range(max(cy - 1, 0), min(cy + 2, ncy)):
            for xx in range(max(cx - 1, 0), min(cx + 2, ncx)):
                c = yy * ncx + xx
                for q in range(cell_start[c], cell_start[c + 1]):
                    j = cell_items[q]
                    if j == i:
                        continue
                    dx = xi - px[j]
                    dy = yi - py[j]
                    d2 = dx * dx + dy * dy
                    if d2 > 1.0:
                        continue
                    d = math.sqrt(d2)
                    if d < 1e-6:
                        dx = 1e-3
                        dy = 0.0
                        d = 1e-3
                    nxx = dx / d
                    nyy = dy / d
                    ov = ri + rad[j] - d                      # overlap (>0 = touching)
                    fn = A_ * math.exp(ov / B_)
                    ft = 0.0
                    if ov > 0.0:
                        fn += k_ * ov
                        dvt = (vx[j] - vxi) * (-nyy) + (vy[j] - vyi) * nxx
                        ft = kappa_ * ov * dvt
                        # stability limit: friction may not reverse the relative sliding
                        # speed within one time step (otherwise it explodes at large overlap)
                        lim = 0.2 * mass[i] * abs(dvt) / dt
                        if abs(ft) > lim:
                            ft = lim if ft > 0.0 else -lim
                    if fn > FMAX:                       # no force beyond 30 kN (numerical guard)
                        fn = FMAX
                    fx += fn * nxx + ft * (-nyy)
                    fy += fn * nyy + ft * nxx

        # (3) WALLS: same law, using the signed distance to the nearest wall
        s = bil(sdf, xi, yi, nx, ny)
        if s < 1.0:
            wx = bil(sgx, xi, yi, nx, ny)
            wy = bil(sgy, xi, yi, nx, ny)
            m = math.sqrt(wx * wx + wy * wy)
            if m > 1e-6:
                wx /= m
                wy /= m
            ov = ri - s
            fn = A_ * math.exp(ov / B_)
            ft = 0.0
            if ov > 0.0:
                fn += k_ * ov
                vt = vxi * (-wy) + vyi * wx
                ft = -kappa_ * ov * vt
                lim = 0.5 * mass[i] * abs(vt) / dt
                if abs(ft) > lim:
                    ft = lim if ft > 0.0 else -lim
            if fn > FMAX:
                fn = FMAX
            fx += fn * wx + ft * (-wy)
            fy += fn * wy + ft * wx

        ax[i] = fx / mass[i]
        ay[i] = fy / mass[i]


@njit(cache=True)
def integrate(px, py, vx, vy, t_start, alive, t, dt, ax, ay, nx, ny,
              sink, label, exit_time, exit_gate):
    """Semi-implicit Euler: update velocity first, then position."""
    for i in range(px.shape[0]):
        if (not alive[i]) or t < t_start[i]:
            continue
        vx[i] += ax[i] * dt
        vy[i] += ay[i] * dt
        sp = math.sqrt(vx[i] * vx[i] + vy[i] * vy[i])
        if sp > 3.5:                                   # safety cap (no one runs >3.5 m/s)
            vx[i] *= 3.5 / sp
            vy[i] *= 3.5 / sp
        px[i] += vx[i] * dt
        py[i] += vy[i] * dt
        ix = min(max(int((px[i] - XMIN) / H), 0), nx - 1)
        iy = min(max(int((py[i] - YMIN) / H), 0), ny - 1)
        if sink[iy, ix]:                               # reached the outside -> evacuated
            alive[i] = False
            exit_time[i] = t + dt
            exit_gate[i] = label[iy, ix]


@njit(cache=True)
def advance(nsteps, t, dt, px, py, vx, vy, rad, mass, v0, t_start, gate, alive,
            ax, ay, cell_start, cell_fill, cell_items, cell_of, ncx, ncy,
            sdf, sgx, sgy, dirx, diry, nx, ny, sink, label, exit_time, exit_gate,
            A_, B_, k_, kappa_, tau_):
    for _ in range(nsteps):
        build_cells(px, py, alive, ncx, ncy, cell_start, cell_fill, cell_items, cell_of)
        compute_accel(px, py, vx, vy, rad, mass, v0, t_start, gate, alive, t, dt, ax, ay,
                      cell_start, cell_items, ncx, ncy, sdf, sgx, sgy, dirx, diry,
                      nx, ny, A_, B_, k_, kappa_, tau_)
        integrate(px, py, vx, vy, t_start, alive, t, dt, ax, ay, nx, ny,
                  sink, label, exit_time, exit_gate)
        t += dt
    return t


# ============================ RUN + OUTPUTS ==================================
def encode(px, py, alive):
    """Positions -> int16 centimetres (dead agents = -32768) to keep files small."""
    z = terrace_height(px, py)
    out = np.empty((len(px), 3), np.int16)
    out[:, 0] = np.round(px * 100)
    out[:, 1] = np.round(py * 100)
    out[:, 2] = np.round(z * 100)
    out[~alive] = -32768
    return out


def decode(frame):
    f = frame.astype(np.float32) / 100.0
    f[frame[:, 0] == -32768] = np.nan
    return f


def simulate(args, world, dirx, diry, Tfields, rng):
    n = args.agents
    pos, rad, mass, v0, delay, gate = make_agents(
        n, world, Tfields, args.block_idx, args.panic, args.familiar, rng, args.radius,
        args.speed, args.delay)
    px, py = pos[:, 0].copy(), pos[:, 1].copy()
    vx, vy = np.zeros(n), np.zeros(n)
    ax, ay = np.zeros(n), np.zeros(n)
    alive = np.ones(n, np.bool_)
    exit_time = np.full(n, np.nan)
    exit_gate = np.full(n, -1, np.int64)

    ncx, ncy = int(XMAX - XMIN) + 1, int(YMAX - YMIN) + 1
    cell_start = np.zeros(ncx * ncy + 1, np.int64)
    cell_fill = np.zeros(ncx * ncy, np.int64)
    cell_items = np.zeros(n, np.int64)
    cell_of = np.zeros(n, np.int64)

    save_every = int(round(args.save_dt / args.dt))
    frames, times = [encode(px, py, alive)], [0.0]
    t, wall0, last_print = 0.0, time.time(), -1e9
    print("simulating %d agents (dt=%.3f s) ..." % (n, args.dt))
    while t < args.tmax and alive.any():
        t = advance(save_every, t, args.dt, px, py, vx, vy, rad, mass, v0, delay, gate,
                    alive, ax, ay, cell_start, cell_fill, cell_items, cell_of, ncx, ncy,
                    world["sdf"], world["sgx"], world["sgy"], dirx, diry,
                    world["nx"], world["ny"], world["sink"], world["label"],
                    exit_time, exit_gate, SFM_A, SFM_B, SFM_K, SFM_KAPPA, SFM_TAU)
        frames.append(encode(px, py, alive))
        times.append(t)
        if t - last_print >= 30.0:
            print("  t=%5.0f s   still inside: %5d   (wall clock %.0f s)"
                  % (t, alive.sum(), time.time() - wall0))
            last_print = t
    print("finished at t=%.1f s, %d still inside, wall clock %.0f s"
          % (t, alive.sum(), time.time() - wall0))
    return dict(frames=np.array(frames), times=np.array(times), gate=gate,
                exit_time=exit_time, exit_gate=exit_gate, v0=v0,
                state=dict(px=px, py=py, vx=vx, vy=vy, alive=alive, rad=rad, mass=mass, delay=delay))


def analyse(args, world, res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = args.agents
    et, eg = res["exit_time"], res["exit_gate"]
    done = ~np.isnan(et)
    pct = lambda p: float(np.percentile(et[done], p)) if done.sum() >= 1 else None
    summary = dict(
        scenario=("panic" if args.panic else "normal") +
                 (", gate %d blocked" % args.block if args.block else ""),
        agents=n, evacuated=int(done.sum()), still_inside=int(n - done.sum()),
        t50_s=pct(50), t90_s=pct(90), t95_s=pct(95),
        t_last_s=float(et[done].max()) if done.any() else None,
        spreadsheet_gate_only_estimate_s=round(n / (1.3 * NUM_GATES * GATE_W), 1),
    )

    if done.sum() > 10:                                   # sustained flow, 10% to 80% evacuated
        srt = np.sort(et[done])
        i10, i80 = int(0.1 * len(srt)), int(0.8 * len(srt))
        summary["sustained_gate_flow_persons_per_m_per_s"] = round(
            (i80 - i10) / (srt[i80] - srt[i10]) / (NUM_GATES * GATE_W), 2)

    # --- gate flows (people per second, 10 s windows) ---
    rows = ["gate,people,peak_flow_persons_per_s,peak_flow_persons_per_m_per_s"]
    for g in range(NUM_GATES):
        tg = et[(eg == g) & done]
        if len(tg):
            h, _ = np.histogram(tg, bins=np.arange(0, tg.max() + 10, 10))
            pk = h.max() / 10.0
        else:
            pk = 0.0
        rows.append("%d,%d,%.2f,%.2f" % (g + 1, len(tg), pk, pk / GATE_W))
    open(os.path.join(out, "gate_flow.csv"), "w").write("\n".join(rows) + "\n")

    # --- evacuation curve ---
    fig, ax = plt.subplots(figsize=(8, 4.5))
    tgrid = np.arange(0, (summary["t_last_s"] or 1) + 10, 5)
    ax.plot(tgrid, [100.0 * (et[done] <= t).sum() / n for t in tgrid], "k", lw=2.5, label="All gates")
    for g in range(NUM_GATES):
        m = (eg == g) & done
        if m.any():
            ng = m.sum()                                  # people who actually left by gate g
            ax.plot(tgrid, [100.0 * (et[m] <= t).sum() / max(ng, 1) for t in tgrid],
                    lw=1, alpha=0.7, label="Gate %d" % (g + 1))
    for p, c in ((50, "t50_s"), (90, "t90_s")):
        if summary[c]:
            ax.axvline(summary[c], color="grey", ls=":")
            ax.text(summary[c], 3, " %d%%: %.0f s" % (p, summary[c]), rotation=90, fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("% evacuated (per gate: % of its own users)")
    ax.set_title("Evacuation curve (%s)" % summary["scenario"])
    ax.legend(ncol=3, fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "evac_curve.png"), dpi=150)
    plt.close(fig)

    # --- peak density map (2 m x 2 m cells, persons per m^2) ---
    cs = 2.0
    ex = np.arange(XMIN, XMAX + cs, cs)
    ey = np.arange(YMIN, YMAX + cs, cs)
    peak = np.zeros((len(ex) - 1, len(ey) - 1))
    for fr in res["frames"]:
        f = decode(fr)
        f = f[~np.isnan(f[:, 0])]
        hh, _, _ = np.histogram2d(f[:, 0], f[:, 1], bins=[ex, ey])
        peak = np.maximum(peak, hh / (cs * cs))
    pk = peak.T
    summary["peak_density_persons_per_m2"] = float(pk.max())
    summary["area_above_4_per_m2_m2"] = float((pk > 4).sum() * cs * cs)
    summary["area_above_5_per_m2_m2"] = float((pk > 5).sum() * cs * cs)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(world["bg"], origin="lower", extent=(XMIN, XMAX, YMIN, YMAX))
    im = ax.imshow(np.ma.masked_less(pk, 2.0), origin="lower", cmap="turbo", vmin=2.0, vmax=6,
                   extent=(XMIN, XMAX, YMIN, YMAX), alpha=0.85)
    ax.contour(0.5 * (ex[:-1] + ex[1:]), 0.5 * (ey[:-1] + ey[1:]), pk, levels=[5], colors="k",
               linewidths=1)
    for g, tg in enumerate(world["gate_t"]):
        ax.text((A + CONC_OUT + 7) * math.cos(tg), (B + CONC_OUT + 7) * math.sin(tg),
                "G%d" % (g + 1), ha="center", va="center", fontsize=8, weight="bold")
    plt.colorbar(im, ax=ax, shrink=0.75, label="peak density (persons/m$^2$)")
    ax.set_title("Peak crowd density, 2 m cells (only > 2 persons/m$^2$ shown; black line = 5, crush risk)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "density_peak.png"), dpi=150)
    plt.close(fig)

    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


def make_video(args, world, res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation
    frames, times, gate = res["frames"], res["times"], res["gate"]
    step = max(1, int(round(2.0 / args.save_dt)))          # 1 video frame per 2 s of sim
    idx = list(range(0, len(frames), step))
    fig, ax = plt.subplots(figsize=(8, 7.2), dpi=100)
    ax.imshow(world["bg"], origin="lower", extent=(XMIN, XMAX, YMIN, YMAX))
    cmap = plt.get_cmap("tab10")
    colours = [cmap(int(g)) for g in gate]
    f0 = decode(frames[0])
    sc = ax.scatter(f0[:, 0], f0[:, 1], s=(3 if len(gate) > 2000 else 14),
                    c=np.array(colours), linewidths=0)
    title = ax.set_title("")
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.set_aspect("equal")
    ax.axis("off")

    def update(k):
        f = decode(frames[idx[k]])
        keep = ~np.isnan(f[:, 0])
        sc.set_offsets(f[keep, :2])
        sc.set_facecolor(np.array(colours)[keep])
        title.set_text("t = %d s   inside: %d" % (times[idx[k]], keep.sum()))
        return sc, title

    ani = animation.FuncAnimation(fig, update, frames=len(idx), blit=False)
    if shutil.which("ffmpeg"):
        path = os.path.join(out, "crowd.mp4")
        ani.save(path, writer=animation.FFMpegWriter(fps=15, bitrate=2500))
    else:
        path = os.path.join(out, "crowd.gif")
        ani.save(path, writer=animation.PillowWriter(fps=10))
    plt.close(fig)
    print("video saved:", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--agents", type=int, default=10000)
    ap.add_argument("--panic", action="store_true", help="fast, pushing crowd, short delay")
    ap.add_argument("--block", type=int, default=0, help="close gate number 1..8")
    ap.add_argument("--familiar", type=float, default=0.3,
                    help="share of people who use another of their 3 nearest gates (default 0.3)")
    ap.add_argument("--radius", type=float, default=0.30,
                    help="mean body half-width in m; 0.30 was calibrated so the sustained gate flow\n"
                         "is about 1.6 persons/m/s (measured range 1.3-2.0); 0.25 gives ~2.3")
    ap.add_argument("--speed", type=float, default=None,
                    help="mean walking speed m/s (default 1.2 normal, 1.8 panic)")
    ap.add_argument("--delay", type=float, default=None,
                    help="max random start delay in s (default 30 normal, 5 panic)")
    ap.add_argument("--dt", type=float, default=0.004,
                    help="time step (s); 0.004 is stable for 0.30 m bodies, 0.01 is NOT")
    ap.add_argument("--save-dt", type=float, default=0.5, help="frame interval (s)")
    ap.add_argument("--tmax", type=float, default=1200.0, help="stop after this many s")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="crowd_out")
    ap.add_argument("--video", action="store_true")
    args = ap.parse_args()
    args.block_idx = args.block - 1 if args.block else None
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    print("building geometry and floor fields ...")
    world = build_world(args.block_idx)
    dirx, diry, Tfields = build_floor_fields(world, args.block_idx)
    print("  done in %.0f s" % (time.time() - t0))

    res = simulate(args, world, dirx, diry, Tfields, rng)
    np.savez_compressed(os.path.join(args.out, "crowd_positions.npz"),
                        frames=res["frames"], times=res["times"], gate=res["gate"],
                        save_dt=args.save_dt)
    analyse(args, world, res, args.out)
    if args.video:
        make_video(args, world, res, args.out)


if __name__ == "__main__":
    main()
