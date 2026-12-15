"""Per-shot trajectories from the best fitted flight segment inside each curated hit interval."""
import sys, json, glob, math
sys.path.insert(0, '/private/tmp/claude-501/s/657044430930/scratchpad')
import numpy as np
from fit import simulate, FPS, FT, KD, G
from shots import RALLIES

S = '/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
segs = []
for fn in glob.glob(S + '/segs_*.json'):
    segs += json.load(open(fn))

def back(p, v, T, h=1 / 600):
    """integrate backwards T seconds (no bounce)."""
    p = np.array(p, float); v = np.array(v, float); t = 0
    while t < T - 1e-9:
        dt = min(h, T - t)
        a = np.array([0, 0, -G]) - KD * np.linalg.norm(v) * v
        p = p - v * dt; v = v - a * dt; t += dt
    return p, v

def ok(s):
    p = s['p0']; sp = s['speed_kmh']
    return s['rms'] <= 3.0 and sp <= 95 and -8 <= p[1] / FT <= 52 and -5 <= p[0] / FT <= 25 and 0.1 <= p[2] <= 2.8

from scipy.optimize import least_squares
NET = 22 * FT
def side_ok(p, side):
    y = p[1] / FT
    return (y < 21.5 if side.startswith('N') else y > 22.5) and 0.1 <= p[2] <= 2.6 and -4 <= p[0] / FT <= 24 \
        and (-8 <= y <= 52)

def connect(H, P1, T):
    """velocity at H so that ball reaches P1 after T (bounce allowed); prefer net clearance."""
    best = None
    for vz0 in (0.5, 2.5, 5.0, 7.5):
        v_init = (P1 - H) / T; v_init[2] = vz0
        r = least_squares(lambda v: (simulate(H, v, [T])[0][0] - P1) * 10, v_init, max_nfev=150)
        X, b = simulate(H, r.x, np.linspace(0, T, 40))
        pen = np.linalg.norm(r.fun) / 10 * 5
        for k in range(1, len(X)):
            if (X[k - 1][1] - NET) * (X[k][1] - NET) <= 0:
                pen += max(0, 0.95 - X[k][2]) * 20; break
        pen += max(0, np.linalg.norm(r.x) * 3.6 - 95) * 0.2
        if best is None or pen < best[0]: best = (pen, r.x)
    return best[1]

shots = []
for ri, R in enumerate(RALLIES):
    prev_end = None
    for k in range(len(R) - 1):
        (t0, s0), (t1, s1) = R[k], R[k + 1]
        cand = [s for s in segs if t0 - 0.05 <= s['f0'] / FPS < t1 - 0.1 and ok(s)]
        if not cand:
            print(f"R{ri+1} {t0:6.2f}->{t1:6.2f}  no usable segment -> skipped"); prev_end = None; continue
        s = max(cand, key=lambda s: s['n'] - 3 * s['rms'])
        ts0 = s['f0'] / FPS; Ps = np.array(s['p0']); Vs = np.array(s['v0'])
        side = s0
        # hit point
        H = None
        if prev_end is not None and side_ok(prev_end, side): H = prev_end; src = 'chain'
        if H is None:
            pb, vb = back(Ps, Vs, max(0.0, ts0 - t0))
            if side_ok(pb, side) and np.linalg.norm(vb) * 3.6 <= 95: H = pb; src = 'back'
        if H is None:
            yd = 9 if side.startswith('N') else 35
            if s0.endswith('*'): yd = -1
            H = np.array([Ps[0], yd * FT, 0.6 if s0.endswith('*') else 0.9]); src = 'default'
        T1 = ts0 - t0
        if T1 > 0.05:
            v_hit = connect(H, Ps, T1)
            ta = np.linspace(0, T1, max(2, int(T1 * 60)))
            Xa, ba = simulate(H, v_hit, ta)
        else:
            ta = np.array([0.0]); Xa = np.array([Ps]); ba = []; T1 = 0.0
        tb = np.linspace(0, t1 - ts0, max(2, int((t1 - ts0) * 60)))
        Xb, bb = simulate(Ps, Vs, tb)
        ts = np.concatenate([ta + t0, tb[1:] + ts0]) if T1 > 0 else tb + ts0
        X = np.vstack([Xa, Xb[1:]]) if T1 > 0 else Xb
        V = np.gradient(X, ts, axis=0); spd = np.linalg.norm(V, axis=1) * 3.6
        spd = np.convolve(np.pad(spd, 3, mode='edge'), np.ones(7) / 7, 'valid')
        bl = [bp for _, bp in ba] + [bp for _, bp in bb]
        prev_end = X[-1]
        shots.append(dict(rally=ri, t0=float(ts[0]), t1=t1, hit=t0, side=s0.rstrip('*'), serve=s0.endswith('*'),
                          ts=ts.tolist(), X=X.tolist(), spd=spd.tolist(),
                          bounce=[bl[0].tolist()] if bl else [], src=src, rms=s['rms']))
        print(f"R{ri+1} {t0:6.2f}->{t1:6.2f} {s0:3s} [{src:7s}] hit=({X[0][0]/FT:5.1f},{X[0][1]/FT:5.1f}ft,{X[0][2]:.2f}m) "
              f"end=({X[-1][0]/FT:5.1f},{X[-1][1]/FT:5.1f}ft) peak={spd.max():5.1f} hitspd={spd[0]:5.1f} "
              f"bounce={'(%.1f,%.1f)' % (bl[0][0]/FT, bl[0][1]/FT) if bl else '-'}")
json.dump(shots, open(S + '/shots2.json', 'w'))
print(len(shots), 'shots kept')
