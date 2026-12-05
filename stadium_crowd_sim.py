#!/usr/bin/env python3
"""
YOUR Social Force Model (from Model1.ipynb) inside the underground-tunnel stadium
================================================================================
This is your notebook model, unchanged in its equations, with ONE addition: every person's
position is recorded at every time step, so Blender can play the movement.

Your model (cells 14-27 of Model1.ipynb)
  stage 1  seat -> tunnel entrance (Destination_X/Y), stops when within EXIT_THRESHOLD = 3 m
           a = (v0*e - v)/tau                       desired-velocity force   tau = 0.5 s
             + sum_j A*exp((2R - d_ij)/B) * n_ij    repulsion                A = 2.0, B = 0.5, R = 0.25
             + 0.8 * (group centre - position)      group cohesion (centre of the group's people still inside)
           speed capped at the person's own walking_speed, DT = 0.05 s, nobody moves before response_time
  stage 2  straight line  entrance -> outside road point, at walking_speed

RUN (needs only numpy + pandas; this file is self-contained):
    uv run python your_sfm_model.py --people final_outside_evacuation_100.pkl --out crowd_out_yourmodel
    -> crowd_out_yourmodel/crowd_positions.npz   (load in Blender with crowd_to_blender.py)
       crowd_out_yourmodel/your_model_results.csv
It also re-checks itself against the Evacuation_Time_Seconds / Total_Evacuation_Time already in the file.
"""
import argparse
import os

import numpy as np
import pandas as pd

# ---- your parameters (Model1.ipynb) ----
DT = 0.05
RELAXATION_TIME = 0.5
A_REPULSION = 2.0
B_REPULSION = 0.5
BODY_RADIUS = 0.25
GROUP_STRENGTH = 0.8
EXIT_THRESHOLD = 3.0
MAX_TIME = 600.0
MAX_TUNNEL_TIME = 300.0

# ---- stadium heights (copied from the stadium geometry so this file needs nothing else) ----
import math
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
    vel = np.zeros((n, 2))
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
        for i in np.where(active & (t >= resp))[0]:
            # 1. desired force
            d = dest[i] - P[i]
            dist = np.hypot(*d)
            dv = vmax[i] * d / dist if dist > 0.001 else np.zeros(2)
            f = (dv - V[i]) / RELAXATION_TIME
            # 2. repulsion from every person still inside
            others = np.where(active)[0]
            others = others[others != i]
            diff = P[i] - P[others]
            dd = np.hypot(diff[:, 0], diff[:, 1])
            ok = dd >= 0.001
            mag = A_REPULSION * np.exp((2 * BODY_RADIUS - dd[ok]) / B_REPULSION)
            f += (mag[:, None] * diff[ok] / dd[ok][:, None]).sum(axis=0)
            # 3. group cohesion
            g = gid[i]
            if cnt[g] > 1:
                f += GROUP_STRENGTH * (np.array([sx[g], sy[g]]) / cnt[g] - P[i])
            vel[i] = V[i] + f * DT
            sp = np.hypot(*vel[i])
            if sp > vmax[i]:
                vel[i] *= vmax[i] / sp
            pos[i] = P[i] + vel[i] * DT
        traj.append(pos.copy())
        newly = active & (np.hypot(dest[:, 0] - pos[:, 0], dest[:, 1] - pos[:, 1]) <= EXIT_THRESHOLD)
        evac_time[newly] = t
        evac_step[newly] = step + 1                          # index into traj where the person has arrived
        evac |= newly
        # people who evacuated no longer move: keep their position (pos is not updated for them below)
    return np.array(traj), evac_step, evac_time, evac


def stage2(final, df, evac):
    """Entrance -> outside, straight lines at walking speed. Returns per-agent list of positions per step."""
    n = len(df)
    pos = final.copy()
    entry = df[["Entry_X", "Entry_Y"]].to_numpy(float)
    outside = df[["Outside_X", "Outside_Y"]].to_numpy(float)
    speed = df["walking_speed"].to_numpy(float)
    stage = np.zeros(n, int)
    arrived = ~evac                                          # people who never got to the entrance stay
    otime = np.full(n, np.nan)
    path = [pos.copy()]
    for step in range(int(MAX_TUNNEL_TIME / DT)):
        t = step * DT
        for i in range(n):
            if arrived[i]:
                continue
            target = entry[i] if stage[i] == 0 else outside[i]
            d = target - pos[i]
            dist = np.hypot(*d)
            mv = speed[i] * DT
            if dist <= mv:
                pos[i] = target
                if stage[i] == 0:
                    stage[i] = 1
                else:
                    arrived[i] = True
                    otime[i] = t + DT
            elif dist > 0:
                pos[i] += d / dist * mv
        path.append(pos.copy())
        if arrived.all():
            break
    return np.array(path), otime


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--people", default="final_outside_evacuation_100.pkl")
    ap.add_argument("--out", default="crowd_out_yourmodel")
    ap.add_argument("--save-dt", type=float, default=0.25)
    args = ap.parse_args()
    df = (pd.read_pickle(args.people) if args.people.lower().endswith((".pkl", ".pickle"))
          else pd.read_csv(args.people)).reset_index(drop=True)
    n = len(df)
    print("your SFM: %d people, %d groups" % (n, df["group_id"].nunique()))

    traj1, evac_step, evac_time, evac = stage1(df)
    final = traj1[-1].copy()
    for i in range(n):                                       # evacuated people stay where they arrived
        if evac[i]:
            final[i] = traj1[evac_step[i], i]
    path2, otime = stage2(final, df, evac)
    total = evac_time + otime

    # ---------- check against your own file ----------
    if "Total_Evacuation_Time" in df:
        d1 = np.nanmax(np.abs(evac_time - df["Evacuation_Time_Seconds"].to_numpy(float)))
        d2 = np.nanmax(np.abs(total - df["Total_Evacuation_Time"].to_numpy(float)))
        print("check vs your file: max |difference| entrance time %.3f s, total time %.3f s" % (d1, d2))
        print("   (0.00 = this script reproduces your notebook exactly)")
    print("evacuated: %d / %d   mean total %.1f s   last %.1f s" % (np.isfinite(total).sum(), n,
                                                                  np.nanmean(total), np.nanmax(total)))

    # ---------- build frames for Blender ----------
    s1_end = np.where(evac, evac_step, len(traj1) - 1)
    n2 = len(path2)
    t_end = float(np.nanmax(s1_end * DT + np.where(np.isfinite(otime), otime, 0))) + 2.0
    times = np.arange(0.0, t_end + args.save_dt, args.save_dt)
    frames = np.full((len(times), n, 3), -32768, np.int16)
    for k, t in enumerate(times):
        step = int(round(t / DT))
        x = np.zeros(n)
        y = np.zeros(n)
        alive = np.zeros(n, bool)
        for i in range(n):
            if step <= s1_end[i]:                            # still on stage 1 (seat -> entrance)
                p = traj1[min(step, len(traj1) - 1), i]
                alive[i] = True
            else:                                            # stage 2 (entrance -> outside)
                k2 = step - s1_end[i]
                if np.isfinite(otime[i]) and k2 <= round(otime[i] / DT):
                    p = path2[min(k2, n2 - 1), i]
                    alive[i] = True
                else:
                    p = (np.nan, np.nan)
            x[i], y[i] = p
        z = terrace_height(np.nan_to_num(x), np.nan_to_num(y))
        frames[k, alive, 0] = np.round(x[alive] * 100)
        frames[k, alive, 1] = np.round(y[alive] * 100)
        frames[k, alive, 2] = np.round(z[alive] * 100)
    gate = df["Exit_ID"].astype(str).str.extract(r"(\d+)")[0].astype(int).to_numpy() - 1
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "crowd_positions.npz"),
                        frames=frames, times=times, gate=gate, save_dt=args.save_dt)
    res = df.copy()
    res["Final_X"], res["Final_Y"] = final[:, 0], final[:, 1]
    res["Evacuation_Time_Seconds"] = evac_time
    res["Outside_Arrival_Time"] = otime
    res["Total_Evacuation_Time"] = total
    res.to_csv(os.path.join(args.out, "your_model_results.csv"), index=False)
    print("written:", os.path.join(args.out, "crowd_positions.npz"), "and your_model_results.csv")


if __name__ == "__main__":
    main()