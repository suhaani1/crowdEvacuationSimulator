#!/usr/bin/env python3
"""
YOUR Social Force Model (from ModelwithotherdatasetFinal.ipynb) inside the underground-tunnel stadium
================================================================================
This is your notebook model, unchanged in its equations, with ONE addition: every person's
position is recorded at every time step, so Blender can play the movement.

Your model (cells 14-27 of Model1.ipynb)
  stage 1  seat -> tunnel entrance (Destination_X/Y), stops when within EXIT_THRESHOLD = 1 m
           a = (v0*e - v)/tau                       desired-velocity force   tau = 0.5 s
             + sum_j A*exp((2R - d_ij)/B) * n_ij    repulsion                A = 2.0, B = 0.5, R = 0.25
             + 0.8 * (group centre - position)      group cohesion (centre of the group's people still inside)
           speed capped at the person's own walking_speed, DT = 0.05 s, nobody moves before response_time
  stage 2  seating stair + underground + exterior stair, 3D distances from the stadium geometry,
           stairs at 0.65 x walking speed (as in your notebook cell 28)
  stage 3  queue at each exit, 1 person per second, in order of arrival at the tunnel access

RUN (needs only numpy + pandas; this file is self-contained):
    uv run python your_sfm_model.py --people stage3_complete.pkl --out crowd_out_yourmodel
    -> crowd_out_yourmodel/crowd_positions.npz   (load in Blender with crowd_to_blender.py)
       crowd_out_yourmodel/your_model_results.csv
It also re-checks itself against the Access_Arrival_Time / Total_Evacuation_Time already in the file.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# ---- your parameters (Model1.ipynb) ----
DT = 0.05
RELAXATION_TIME = 0.5
A_REPULSION = 2.0
B_REPULSION = 0.5
BODY_RADIUS = 0.25
GROUP_STRENGTH = 0.8
EXIT_THRESHOLD = 1.0                                      # ACCESS_THRESHOLD in your notebook
MAX_TIME = 6000.0
CUTOFF = 12.0    # repulsion only from people within this distance (m); larger = closer to your all-pairs notebook but slower
# stage 2 (notebook cell 28) and stage 3 (cell 36)
STAIR_SPEED_FACTOR = 0.65
DECK_Z_ = 14 * 0.4
SERVICE_TIME = 0.2                                       # SERVICE_RATE = 5 person / s / exit

# ---- stadium heights (copied from the stadium geometry so this file needs nothing else) ----
import math
CENTER_X, CENTER_Y = 0.0, 0.0          # set automatically in main(): (145,135) for the old 100-person file, (0,0) if already centred
FIELD_L, FIELD_W, GAP, ROWS, ROW_DEPTH, RISE = 150.0, 130.0, 8.0, 14, 0.8, 0.4
A_, B_ = FIELD_L / 2.0, FIELD_W / 2.0
STAND_BACK = GAP + ROWS * ROW_DEPTH
CONC_OUT = STAND_BACK + 12.0
BACK_H = ROWS * RISE
TUNNEL_W, FLOOR_Z, RUN, STAIR_RUN = 5.2, -3.2, 18.0, 6.0
HEAD, D_FLAT0 = STAND_BACK - 0.35, CONC_OUT - 0.65
D_UP0, D_EXIT = CONC_OUT + RUN - STAIR_RUN, CONC_OUT + RUN
TUNNEL_ANGLES = [math.radians(30.0 + 45.0 * k) for k in range(8)]


def _offset_d(X, Y):
    lo, hi = np.full(X.shape, -B_ + 0.01), np.full(X.shape, 400.0)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        big = (X / (A_ + mid)) ** 2 + (Y / (B_ + mid)) ** 2 > 1.0
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    return 0.5 * (lo + hi)


def terrace_height(x, y):
    """Floor height under a person: stands -> deck -> (inside a tunnel) stair down / passage / stair up."""
    d = _offset_d(x, y)
    stand = (np.floor((d - GAP) / ROW_DEPTH) + 1) * RISE
    z = np.where(d < GAP, 0.0, np.where(d < STAND_BACK, stand, np.where(d <= CONC_OUT, BACK_H, 0.0)))
    tt = np.arctan2(y / (B_ + d), x / (A_ + d)) % (2 * math.pi)
    scale = np.sqrt(((A_ + d) * np.sin(tt)) ** 2 + ((B_ + d) * np.cos(tt)) ** 2)
    lat = np.full(d.shape, 1e9)
    for ang in TUNNEL_ANGLES:
        lat = np.minimum(lat, np.abs((tt - ang + math.pi) % (2 * math.pi) - math.pi) * scale)
    down = BACK_H + (FLOOR_Z - BACK_H) * (d - HEAD) / (D_FLAT0 - HEAD)
    up = FLOOR_Z * (1.0 - (d - D_UP0) / (D_EXIT - D_UP0))
    zt = np.where(d <= D_FLAT0, down, np.where(d <= D_UP0, FLOOR_Z, up))
    return np.where((lat < TUNNEL_W / 2.0) & (d >= HEAD) & (d <= D_EXIT), zt, z)


def stage1(df):
    """Seat -> tunnel entrance. Returns trajectory (steps+1, n, 2), evacuation step index per agent."""
    n = len(df)
    pos = df[["x", "y"]].to_numpy(float).copy()
    vel = (df[["vx", "vy"]].to_numpy(float).copy() if "vx" in df else np.zeros((n, 2)))   # initial velocity from the file
    resp = df["response_time"].to_numpy(float)
    vmax = df["walking_speed"].to_numpy(float)
    dest = df[["Destination_X", "Destination_Y"]].to_numpy(float)
    gid = pd.factorize(df["group_id"].astype(str))[0]
    ng = gid.max() + 1
    evac = np.zeros(n, bool)
    evac_time = np.full(n, np.nan)
    evac_step = np.full(n, -1, int)
    traj = [pos.copy()]
    for step in range(int(MAX_TIME / DT)):
        t = step * DT
        active = ~evac
        if not active.any():
            break
        P = pos.copy()                                       # snapshot of this step (as in your loop)
        V = vel.copy()
        # group centres from people still inside
        cnt = np.bincount(gid[active], minlength=ng).astype(float)
        sx = np.bincount(gid[active], weights=P[active, 0], minlength=ng)
        sy = np.bincount(gid[active], weights=P[active, 1], minlength=ng)
        mv = np.where(active & (t >= resp))[0]
        if len(mv):
            # 1. desired force
            d = dest[mv] - P[mv]
            dist = np.hypot(d[:, 0], d[:, 1])
            dv = np.where(dist[:, None] > 0.001, vmax[mv, None] * d / np.maximum(dist, 1e-12)[:, None], 0.0)
            f = (dv - V[mv]) / RELAXATION_TIME
            # 2. repulsion from every person still inside (neighbours within CUTOFF)
            act = np.where(active)[0]
            tree = cKDTree(P[act])
            pr = tree.query_pairs(CUTOFF, output_type="ndarray")
            if len(pr):
                a, b = act[pr[:, 0]], act[pr[:, 1]]
                diff = P[a] - P[b]
                dd = np.hypot(diff[:, 0], diff[:, 1])
                ok = dd >= 0.001
                a, b, diff, dd = a[ok], b[ok], diff[ok], dd[ok]
                F = (A_REPULSION * np.exp((2 * BODY_RADIUS - dd) / B_REPULSION) / dd)[:, None] * diff
                rep = np.zeros((n, 2))
                np.add.at(rep, a, F)
                np.add.at(rep, b, -F)
                f += rep[mv]
            # 3. group cohesion
            g = gid[mv]
            c = cnt[g] > 1
            ctr = np.stack([sx[g], sy[g]], 1) / np.maximum(cnt[g], 1)[:, None]
            f += np.where(c[:, None], GROUP_STRENGTH * (ctr - P[mv]), 0.0)
            v = V[mv] + f * DT
            sp = np.hypot(v[:, 0], v[:, 1])
            v *= np.minimum(1.0, vmax[mv] / np.maximum(sp, 1e-12))[:, None]
            vel[mv] = v
            pos[mv] = P[mv] + v * DT
        traj.append(pos.copy())
        newly = active & (np.hypot(dest[:, 0] - pos[:, 0], dest[:, 1] - pos[:, 1]) <= EXIT_THRESHOLD)
        evac_time[newly] = t                                 # current_time, as in your notebook
        evac_step[newly] = step + 1                          # index into traj where the person has arrived
        evac |= newly
        # people who evacuated no longer move: keep their position (pos is not updated for them below)
    return np.array(traj), evac_step, evac_time, evac


def stage2(final, df, evac):
    """Tunnel access -> outside (your notebook cell 28). `final` is in STADIUM coordinates.
    Returns times of the 3 sections, their sum, and the outside point (x, y) per person."""
    n = len(df)
    speed = df["walking_speed"].to_numpy(float)
    ang = np.array([math.radians(30 + 45 * (int(str(e).lstrip("Ee")) - 1)) for e in df["Exit_ID"]])
    ell = lambda dd: ((A_ + dd) * np.cos(ang), (B_ + dd) * np.sin(ang))
    x1, y1 = ell(D_FLAT0)
    x2, y2 = ell(D_UP0)
    x3, y3 = ell(D_EXIT)
    d1 = np.sqrt((x1 - final[:, 0]) ** 2 + (y1 - final[:, 1]) ** 2 + (FLOOR_Z - DECK_Z_) ** 2)
    d2 = np.hypot(x2 - x1, y2 - y1)
    d3 = np.sqrt((x3 - x2) ** 2 + (y3 - y2) ** 2 + (0.0 - FLOOR_Z) ** 2)
    seating = d1 / (speed * STAIR_SPEED_FACTOR)
    under = d2 / speed
    exterior = d3 / (speed * STAIR_SPEED_FACTOR)
    return seating, under, exterior, seating + under + exterior, np.stack([x3, y3], 1)


def stage3_queue(df, access):
    """Your notebook cell 36: per exit, first come first served, SERVICE_TIME each."""
    n = len(df)
    qs = np.full(n, np.nan)
    qe = np.full(n, np.nan)
    ex = df["Exit_ID"].astype(str).to_numpy()
    for e in np.unique(ex):
        idx = np.where((ex == e) & np.isfinite(access))[0]
        idx = idx[np.argsort(access[idx], kind="stable")]
        prev = 0.0
        for i in idx:
            qs[i] = max(access[i], prev)
            qe[i] = qs[i] + SERVICE_TIME
            prev = qe[i]
    return qs, qe


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--people", default="10000_stage3_complete.pkl")
    ap.add_argument("--out", default="crowd_out_yourmodel")
    ap.add_argument("--save-dt", type=float, default=0.25)
    ap.add_argument("--cutoff", type=float, default=CUTOFF, help="repulsion range in metres (default %(default)s)")
    args = ap.parse_args()
    globals()["CUTOFF"] = args.cutoff
    df = (pd.read_pickle(args.people) if args.people.lower().endswith((".pkl", ".pickle"))
          else pd.read_csv(args.people)).reset_index(drop=True)
    n = len(df)
    global CENTER_X, CENTER_Y
    if abs(df['x'].mean()) > 20:                              # data not centred on the stadium (old 100-person file)
        CENTER_X, CENTER_Y = 145.0, 135.0
    print('stadium centre shift:', CENTER_X, CENTER_Y)
    print("your SFM: %d people, %d groups" % (n, df["group_id"].nunique()))

    traj1, evac_step, evac_time, evac = stage1(df)
    final = traj1[-1].copy()
    for i in range(n):                                       # evacuated people stay where they arrived
        if evac[i]:
            final[i] = traj1[evac_step[i], i]
    final_s = final - np.array([CENTER_X, CENTER_Y])         # data coordinates -> stadium coordinates
    seating, under, exterior, travel, outside = stage2(final_s, df, evac)
    qstart, qend = stage3_queue(df, evac_time)
    delay = qstart - evac_time
    stage3_time = qend + travel                              # Stage3_Evacuation_Time of your notebook
    total = stage3_time

    # ---------- check against your own file ----------
    ref = "Access_Arrival_Time"
    if ref in df:
        d1 = np.abs(evac_time - df[ref].to_numpy(float))
        print("check vs your file: access time identical for %d / %d people, within 1 s for %d" %
              ((d1 < 1e-6).sum(), n, (d1 <= 1.0).sum()))
        print("   max |difference| access %.2f s" % np.nanmax(d1))
    if "Stage3_Evacuation_Time" in df:
        d3 = np.abs(stage3_time - df["Stage3_Evacuation_Time"].to_numpy(float))
        print("   Stage3_Evacuation_Time within 1 s for %d / %d people (median diff %.2f s)" % ((d3 <= 1).sum(), n, np.nanmedian(d3)))
    print("evacuated: %d / %d   mean total %.1f s   last %.1f s" % (np.isfinite(total).sum(), n,
                                                                  np.nanmean(total), np.nanmax(total)))

    # ---------- build frames for Blender ----------
    s1_end = np.where(evac, evac_step, len(traj1) - 1)
    t_end = float(np.nanmax(np.where(evac, total, s1_end * DT))) + 2.0
    times = np.arange(0.0, t_end + args.save_dt, args.save_dt)
    frames = np.full((len(times), n, 3), -32768, np.int16)
    t_go = qend                                              # leaves the access point when the queue releases them
    lane = np.random.default_rng(1).uniform(-2.0, 2.0, n)    # <-- ADD: each person's sideways offset in the tunnel (m)
    for k, t in enumerate(times):
        step = int(round(t / DT))
        s1 = step <= s1_end
        p = traj1[min(step, len(traj1) - 1)] - np.array([CENTER_X, CENTER_Y])
        p = p.copy()
        wait = ~s1 & evac & (t <= t_go)                      # waiting in the queue at the tunnel access
        p[wait] = final_s[wait]
        s2 = ~s1 & evac & (t > t_go) & (t <= total)
        frac = np.where(s2, (t - t_go) / np.where(travel > 0, travel, 1), 0.0)
        p[s2] = final_s[s2] + frac[s2, None] * (outside[s2] - final_s[s2])
        dvec = outside[s2] - final_s[s2]                                             # <-- ADD
        perp = np.stack([-dvec[:, 1], dvec[:, 0]], 1) / np.maximum(np.hypot(dvec[:, 0], dvec[:, 1]), 1e-9)[:, None]   # <-- ADD
        p[s2] += perp * (lane[s2] * np.minimum(1.0, frac[s2] * 4))[:, None]          # <-- ADD
        alive = s1 | wait | s2
        x, y = p[:, 0], p[:, 1]
        z = terrace_height(np.nan_to_num(x), np.nan_to_num(y))
        frames[k, alive, 0] = np.round(x[alive] * 100)
        frames[k, alive, 1] = np.round(y[alive] * 100)
        frames[k, alive, 2] = np.round(z[alive] * 100)
    gate = df["Exit_ID"].astype(str).str.extract(r"(\d+)")[0].astype(int).to_numpy() - 1
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "crowd_positions3.npz"),
                        frames=frames, times=times, gate=gate, save_dt=args.save_dt)
    res = df.copy()
    res["Final_X"], res["Final_Y"] = final[:, 0], final[:, 1]
 
    res["Reached_Tunnel_Access"] = evac
    res["Evacuated"] = evac
    res["Access_Arrival_Time"] = evac_time
    res["Seating_Stair_Time"] = seating
    res["Underground_Time"] = under
    res["Exterior_Stair_Time"] = exterior
    res["Stage2_Travel_Time"] = travel
    res["Evacuation_Time_Seconds"] = evac_time + travel
    res["Queue_Delay"] = delay
    res["Queue_Start_Time"] = qstart
    res["Queue_End_Time"] = qend
    res["Stage3_Evacuation_Time"] = stage3_time
    res.to_csv(os.path.join(args.out, "your_model_results3.csv"), index=False)
    print("written:", os.path.join(args.out, "crowd_positions3.npz"), "and your_model_results3.csv")


if __name__ == "__main__":
    main()