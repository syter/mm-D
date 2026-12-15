"""Segment ball flights and fit 3D ballistic trajectories (single camera)."""
import sys, json, math
sys.path.insert(0, '/private/tmp/claude-501/s/657044430930/scratchpad')
import numpy as np, cv2
from scipy.optimize import least_squares
from cam import Kmat, pose, FT

S = '/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
FPS = 34695 / 1157
det = {int(k): v for k, v in json.load(open(S + '/det.json')).items()}
N = 2313
KD = 0.04            # quadratic drag 1/m
G = 9.81
R_BALL = 0.037

_P = {}
def P(i):
    if i not in _P:
        r, t = pose(i); R, _ = cv2.Rodrigues(r); _P[i] = (R, t.ravel())
    return _P[i]
def proj(i, X):
    R, t = P(i); c = R @ X + t
    return np.array([Kmat[0, 0] * c[0] / c[2] + 640, Kmat[1, 1] * c[1] / c[2] + 360])
def ray(i, uv):
    R, t = P(i); C = -R.T @ t
    d = R.T @ np.array([(uv[0] - 640) / Kmat[0, 0], (uv[1] - 360) / Kmat[1, 1], 1.0])
    return C, d / np.linalg.norm(d)

# region filter: projected court volume hull per frame
def in_court(i, uv):
    key = ('hull', i // 3)
    if key not in _P:
        pts = []
        for x in (-4, 24):
            for y in (-12, 56):
                for z in (0, 6):
                    pts.append(proj(i, np.array([x * FT, y * FT, z])))
        _P[key] = cv2.convexHull(np.float32(pts))
    return cv2.pointPolygonTest(_P[key], (float(uv[0]), float(uv[1])), False) >= 0

def simulate(p0, v0, ts, bounce=True):
    """positions at times ts (sorted, >=0)."""
    out = []; p = np.array(p0, float); v = np.array(v0, float); t = 0.0; dt = 1 / 600
    bounces = []
    for T in ts:
        while t < T - 1e-9:
            h = min(dt, T - t)
            sp = np.linalg.norm(v)
            a = np.array([0, 0, -G]) - KD * sp * v
            v = v + a * h; p = p + v * h; t += h
            if bounce and p[2] < R_BALL and v[2] < 0:
                p[2] = R_BALL; v[2] = -0.55 * v[2]; v[:2] *= 0.75; bounces.append((t, p.copy()))
        out.append(p.copy())
    return np.array(out), bounces

def fit_segment(obs, init=None):
    """obs: list of (frame, u, v). returns params, rms, residuals."""
    f0 = obs[0][0]
    ts = np.array([(f - f0) / FPS for f, _, _ in obs])
    C0, d0 = ray(f0, obs[0][1:])
    def unpack(q):
        s, vx, vy, vz = q
        return C0 + s * d0, np.array([vx, vy, vz])
    def res(q):
        p0, v0 = unpack(q)
        X, _ = simulate(p0, v0, ts)
        r = []
        for (f, u, v), x in zip(obs, X):
            pu = proj(f, x); r += [pu[0] - u, pu[1] - v]
        # physical priors (soft): start inside court volume, sane height & speed
        W = 25.0
        def out(val, lo, hi): return max(0.0, lo - val, val - hi)
        r += [W * out(p0[0] / FT, -5, 25) / 3, W * out(p0[1] / FT, -8, 52) / 3,
              W * out(p0[2], 0.15, 2.6), W * out(np.linalg.norm(v0), 0, 26) / 2,
              W * max(0.0, -X[:, 2].min() + 0.0)]
        # all positions must stay within court-ish volume
        r += [W * out(X[:, 1].min() / FT, -10, 54) / 3, W * out(X[:, 1].max() / FT, -10, 54) / 3]
        return np.array(r)
    best = None
    inits = [init] if init is not None else []
    if init is None:
        fl, ul, vl = obs[-1]
        for s in (3, 6, 10, 15, 21):
            p0 = C0 + s * d0
            for s2 in (3, 6, 10, 15, 21):
                C1, d1 = ray(fl, (ul, vl)); p1 = C1 + s2 * d1
                T = max(ts[-1], 1 / FPS)
                v0 = (p1 - p0) / T + np.array([0, 0, 0.5 * G * T])
                if np.linalg.norm(v0[:2]) > 40: continue
                inits.append(np.array([s, *v0]))
    for q0 in inits:
        try:
            r = least_squares(res, q0, loss='soft_l1', f_scale=4.0, max_nfev=200,
                              bounds=([0.5, -45, -45, -25], [40, 45, 45, 25]))
        except Exception:
            continue
        nres = 2 * len(obs); rms = math.sqrt(np.mean(r.fun[:nres] ** 2)) + 0.3 * float(np.abs(r.fun[nres:]).sum())
        if best is None or rms < best[1]:
            best = (r.x, rms, r.fun)
    return best, unpack

def cands(i):
    return [(x, y) for a, x, y in det.get(i, []) if in_court(i, (x, y))]
AREA = {}
def area(i, x, y):
    for a, xx, yy in det.get(i, []):
        if xx == x and yy == y: return a
    return 0

def run(a, b):
    """segment frames a..b into flights."""
    segs = []; f = a
    while f < b:
        # seed: find frame with a candidate, then 3 frames of continuity
        c = cands(f)
        if not c: f += 1; continue
        obs = [(f, *c[0])]
        g = f + 1
        while g < b and len(obs) < 4:
            cc = cands(g)
            if cc:
                lu, lv = obs[-1][1:]
                d = [math.hypot(x - lu, y - lv) for x, y in cc]
                k = int(np.argmin(d))
                if d[k] < 45 * (g - obs[-1][0]): obs.append((g, *cc[k]))
            if g - obs[-1][0] > 4: break
            g += 1
        if len(obs) < 4: f += 1; continue
        best, unpack = fit_segment(obs)
        if best is None or best[1] > 6: f = obs[0][0] + 1; continue
        q = best[0]; miss = 0; bad = 0
        while g < b:
            p0, v0 = unpack(q)
            t = (g - obs[0][0]) / FPS
            X, _ = simulate(p0, v0, [t]); pu = proj(g, X[0])
            cc = cands(g)
            if cc:
                d = [math.hypot(x - pu[0], y - pu[1]) for x, y in cc]
                k = int(np.argmin(d))
                tol = 10 + 0.02 * abs(pu[1] - 360)
                if d[k] < tol:
                    obs.append((g, *cc[k])); miss = 0; bad = 0
                    if len(obs) % 3 == 0:
                        nb, _ = fit_segment(obs, q)
                        if nb and nb[1] < 6: q = nb[0]
                else:
                    bad += 1
            else:
                miss += 1
            if bad >= 3 or miss >= 18: break
            g += 1
        best, unpack = fit_segment(obs, q)
        p0, v0 = unpack(best[0])
        if len(obs) < 7: f = obs[-1][0] + 1; continue
        segs.append(dict(f0=obs[0][0], f1=obs[-1][0], n=len(obs), rms=round(best[1], 2),
                         p0=p0.round(3).tolist(), v0=v0.round(3).tolist(),
                         speed_kmh=round(float(np.linalg.norm(v0)) * 3.6, 1),
                         obs=[(int(o[0]), float(o[1]), float(o[2])) for o in obs]))
        print(f"seg {obs[0][0]/FPS:6.2f}-{obs[-1][0]/FPS:6.2f}s n={len(obs):3d} rms={best[1]:4.1f} "
              f"p0=({p0[0]/FT:5.1f},{p0[1]/FT:5.1f}ft,{p0[2]:4.2f}m) v={np.linalg.norm(v0)*3.6:5.1f}km/h", flush=True)
        f = obs[-1][0] + 1
    return segs

if __name__ == '__main__':
    a, b = float(sys.argv[1]), float(sys.argv[2])
    segs = run(int(a * FPS), int(b * FPS))
    json.dump(segs, open(f"{S}/segs_{a:g}.json", 'w'))
