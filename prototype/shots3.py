"""Keep only well-fitted observed flight segments; light extension at both ends."""
import sys, json, glob
sys.path.insert(0, '/private/tmp/claude-501/s/657044430930/scratchpad')
import numpy as np
from fit import simulate, FPS, FT, KD, G

def back(p, v, T, h=1 / 600):
    p = np.array(p, float); v = np.array(v, float); t = 0
    while t < T - 1e-9:
        dt = min(h, T - t)
        a = np.array([0, 0, -G]) - KD * np.linalg.norm(v) * v
        p = p - v * dt; v = v - a * dt; t += dt
    return p, v

S = '/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
RALLY_WIN = [(0.0, 7.4), (16.2, 27.6), (38.5, 47.6), (56.5, 62.6), (66.4, 72.2)]
segs = []
for fn in sorted(glob.glob(S + '/segs_*.json')):
    segs += json.load(open(fn))
segs.sort(key=lambda s: s['f0'])

def inside(X):
    return (X[:, 0].min() / FT >= -5 and X[:, 0].max() / FT <= 25 and X[:, 1].min() / FT >= -8
            and X[:, 1].max() / FT <= 52 and X[:, 2].max() <= 6)

shots = []
for s in segs:
    t0, t1 = s['f0'] / FPS, s['f1'] / FPS
    ri = next((i for i, (a, b) in enumerate(RALLY_WIN) if a <= t0 <= b), None)
    why = None
    if ri is None: why = 'outside rally'
    elif s['rms'] > 2.5: why = 'rms'
    elif s['n'] < 8: why = 'few obs'
    elif not (12 <= s['speed_kmh'] <= 80): why = 'speed %.0f' % s['speed_kmh']
    p0 = np.array(s['p0']); v0 = np.array(s['v0'])
    ext0 = 0.1
    pb, vb = back(p0, v0, ext0)
    if pb[2] < 0.1: pb, vb, ext0 = p0, v0, 0.0
    T = (t1 - t0) + ext0 + 0.1
    ts = np.linspace(0, T, max(3, int(T * 60)))
    X, b = simulate(pb, vb, ts)
    if why is None and not inside(X): why = 'leaves court volume'
    if why:
        print(f"drop {t0:6.2f}-{t1:6.2f} ({why})"); continue
    V = np.gradient(X, ts, axis=0); spd = np.linalg.norm(V, axis=1) * 3.6
    side = 'N' if X[0][1] < 22 * FT else 'F'
    # direction: moving away from camera side = hit by near player
    hitter = 'N' if v0[1] > 0 else 'F'
    shots.append(dict(rally=ri, t0=t0 - ext0, t1=t1 + 0.1, ts=(ts + t0 - ext0).tolist(), X=X.tolist(),
                      spd=spd.tolist(), v_meas=s['speed_kmh'], bounce=[bp.tolist() for _, bp in b[:1]],
                      hitter=hitter, rms=s['rms'], n=s['n']))
    print(f"keep R{ri+1} {t0:6.2f}-{t1:6.2f} hitter={hitter} v={s['speed_kmh']:5.1f}km/h n={s['n']:2d} rms={s['rms']:.1f} "
          f"from=({X[0][0]/FT:5.1f},{X[0][1]/FT:5.1f}) to=({X[-1][0]/FT:5.1f},{X[-1][1]/FT:5.1f})ft "
          f"bounce={'(%.1f,%.1f)' % (b[0][1][0]/FT, b[0][1][1]/FT) if b else '-'}")
json.dump(shots, open(S + '/shots3.json', 'w'))
print(len(shots), 'shots kept')
