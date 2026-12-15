"""Build per-shot 3D trajectories from curated hit times (endpoint model + detections)."""
import sys, json, math
sys.path.insert(0, '/private/tmp/claude-501/s/657044430930/scratchpad')
import numpy as np
from scipy.optimize import least_squares
from fit import proj, ray, cands, simulate, FPS, FT

S = '/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
# (time, side, kind) ; side N = near (camera side), F = far ; kind: serve/hit/end
RALLIES = [
    [(0.74, 'F'), (1.44, 'N'), (2.22, 'F'), (2.95, 'N'), (4.46, 'F'), (5.13, 'N'), (6.04, 'F'), (7.10, 'END')],
    [(16.43, 'N*'), (17.76, 'F'), (19.01, 'N'), (20.27, 'F'), (20.87, 'N'), (21.65, 'F'), (22.51, 'N'),
     (23.35, 'F'), (24.70, 'N'), (25.25, 'F'), (26.83, 'N'), (27.53, 'F')],
    [(39.55, 'N*'), (40.51, 'F'), (41.74, 'N'), (42.43, 'F'), (43.40, 'N'), (43.98, 'F'), (44.90, 'N'),
     (45.56, 'F'), (46.01, 'N'), (46.94, 'F')],
    [(56.80, 'F'), (58.05, 'N'), (59.00, 'F')],
    [(66.90, 'N*'), (68.87, 'F'), (69.65, 'N'), (70.59, 'F'), (71.62, 'N'), (72.10, 'END')],
]

def ball_px(t, side):
    """ball pixel near time t (±3 frames), preferring candidates on the right side of the net."""
    f = int(round(t * FPS))
    best = None
    for d in (0, 1, -1, 2, -2, 3, -3):
        for (x, y) in cands(f + d):
            # far-side contact appears near/above net line, near-side well below horizon
            score = abs(d)
            if best is None or score < best[0]: best = (score, f + d, x, y)
        if best: break
    return best

def endpoint(t, side, prev=None):
    bp = ball_px(t, side)
    h = 0.6 if side == 'N*' else (0.15 if side == 'END' else 0.9)
    if bp is None: return None
    _, f, x, y = bp
    C, d = ray(f, (x, y))
    s = (h - C[2]) / d[2] if abs(d[2]) > 1e-3 else 10
    if s <= 0: s = 8
    p = C + s * d
    lo, hi = {'N': (-6, 20), 'N*': (-4, 2), 'F': (24, 50), 'END': (-8, 52)}[side]
    if side == 'END' and prev is not None:
        lo, hi = (-8, 21) if prev[1] / FT > 22 else (23, 52)
    yf = min(max(p[1] / FT, lo), hi)
    if yf != p[1] / FT:   # re-intersect ray with that depth plane
        s2 = (yf * FT - C[1]) / d[1] if abs(d[1]) > 1e-3 else s
        p = C + s2 * d; p[2] = min(max(p[2], 0.1), 2.5)
    p[0] = min(max(p[0], -3 * FT), 23 * FT)
    return p, f

def solve(p0, p1, t0, t1):
    dt = t1 - t0
    f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS))
    def res_end(v):
        X, b = simulate(p0, v, [dt]); return (X[0] - p1) * 10
    sols = []
    for vz0 in (0.5, 2.0, 4.0, 6.0, 8.0):
        v_init = (p1 - p0) / dt; v_init = np.array([v_init[0], v_init[1], vz0])
        r = least_squares(res_end, v_init, max_nfev=200)
        if np.linalg.norm(r.fun) / 10 > 0.4: continue
        v = r.x
        ts = np.linspace(0, dt, 60); X, b = simulate(p0, v, ts)
        # net clearance
        cross = None
        for k in range(1, len(X)):
            if (X[k - 1][1] - 22 * FT) * (X[k][1] - 22 * FT) <= 0: cross = X[k][2]; break
        pen = 0.0
        if cross is not None and cross < 0.95: pen += 200 * (0.95 - cross)
        if X[:, 2].max() > 6: pen += 100
        # agreement with detections
        err = []
        for f in range(f0 + 2, f1 - 1):
            cc = cands(f)
            if not cc: continue
            Xf, _ = simulate(p0, v, [(f - f0) / FPS]); pu = proj(f, Xf[0])
            dmin = min(math.hypot(x - pu[0], y - pu[1]) for x, y in cc)
            err.append(min(dmin, 60))
        e = float(np.mean(err)) if err else 30.0
        sols.append((e + pen, v, len(b), e, len(err)))
    if not sols: return None
    sols.sort(key=lambda s: s[0])
    return sols[0]

if __name__ == '__main__':
    out = []
    for ri, R in enumerate(RALLIES):
        pts = []
        prev = None
        for t, side in R:
            e = endpoint(t, side, prev)
            pts.append(e[0] if e else None); prev = e[0] if e else prev
        for k in range(len(R) - 1):
            (t0, s0), (t1, s1) = R[k], R[k + 1]
            p0, p1 = pts[k], pts[k + 1]
            if p0 is None or p1 is None:
                print('skip', t0, 'missing endpoint'); continue
            sol = solve(p0, p1, t0, t1)
            if sol is None:
                print('skip', t0, 'no solution'); continue
            score, v, nb, e, ne = sol
            out.append(dict(rally=ri, t0=t0, t1=t1, side=s0.rstrip('*'), serve=s0.endswith('*'),
                            p0=p0.tolist(), v0=v.tolist(), bounces=nb, det_err=round(e, 1), det_n=ne))
            print(f"R{ri+1} {t0:6.2f}->{t1:6.2f} {s0:3s} p0=({p0[0]/FT:5.1f},{p0[1]/FT:5.1f}ft,{p0[2]:.2f}) "
                  f"p1=({p1[0]/FT:5.1f},{p1[1]/FT:5.1f}ft) v={np.linalg.norm(v)*3.6:5.1f}km/h bounce={nb} "
                  f"deterr={e:5.1f}px(n={ne})")
    json.dump(out, open(S + '/shots.json', 'w'))
    print(len(out), 'shots')
