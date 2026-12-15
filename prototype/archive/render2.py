"""Render the full pikeqiutest2 into the pikeqiutest3 dashboard template (no overlay on video, 1x only)."""
import sys, math, json, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

SRC, TPL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CHECK = sys.argv[4:] if len(sys.argv) > 4 else None     # list of times to dump as png
S = '/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
FPS_OUT = 30.0
FT = 0.3048
TOTAL = 77.1
SHOTS = json.load(open(S + '/shots_final.json'))
for s in SHOTS:
    s['ts'] = np.array(s['ts']); s['X'] = np.array(s['X']); s['spd'] = np.array(s['spd'])
RALLY_WIN = [(0.0, 7.4), (16.2, 27.6), (38.5, 47.6), (56.5, 62.6), (66.4, 72.2)]
NR = len(RALLY_WIN)

FONT_B = "/System/Library/Fonts/STHeiti Medium.ttc"
FONT_L = "/System/Library/Fonts/STHeiti Light.ttc"
_fc = {}
def font(sz, bold=True):
    k = (sz, bold)
    if k not in _fc: _fc[k] = ImageFont.truetype(FONT_B if bold else FONT_L, sz)
    return _fc[k]

# ---- projections (same as single-shot version)
OB_SRC = np.float32([[0, 0], [20, 0], [20, 44], [0, 44]])
OB_DST = np.float32([[677, 530], [990, 620], [1207, 243], [942, 168]])
HOB = cv2.getPerspectiveTransform(OB_SRC, OB_DST)
def ob(x, y, z=0.0):
    p = HOB @ np.array([x, y, 1.0]); p = p[:2] / p[2]
    return float(p[0]), float(p[1] - z * 38.0)
def sv(y, z):
    return 103 + y / 44 * 454, 617 - z * 29.3

def spd_col(kmh):
    a = max(0.0, min(1.0, kmh / 60))
    stops = [(0, (40, 220, 120)), (0.5, (250, 220, 40)), (1.0, (245, 60, 50))]
    for (a0, c0), (a1, c1) in zip(stops, stops[1:]):
        if a <= a1:
            u = (a - a0) / (a1 - a0)
            return tuple(int(c0[j] + (c1[j] - c0[j]) * u) for j in range(3))
    return stops[-1][1]

# ---- background cleanup of template frame
bg = cv2.cvtColor(cv2.imread(TPL), cv2.COLOR_BGR2RGB)
for yy in range(0, 64):
    a, b = bg[yy, 940].astype(float), bg[yy, 1279].astype(float)
    for xx in range(950, 1280):
        u = (xx - 940) / (1279 - 940); bg[yy, xx] = (a * (1 - u) + b * u).astype(np.uint8)
for yy in range(668, 720):
    bg[yy, :] = bg[yy, 195]
bg[556:604, 1090:1184] = bg[580, 1150]

def dline(dr, pts, cols, w):
    for i in range(1, len(pts)):
        dr.line([pts[i - 1], pts[i]], fill=cols[i], width=w)

def rally_at(t):
    cur = 0
    for i, (a, b) in enumerate(RALLY_WIN):
        if t >= a: cur = i
    return cur

def render(t, vid):
    img = bg.copy(); img[66:426, 0:640] = vid
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    r = rally_at(t)
    in_rally = RALLY_WIN[r][0] <= t <= RALLY_WIN[r][1] + 1.5
    # header
    dr.text((975, 22), "片段", font=font(16, False), fill=(150, 170, 190))
    dr.text((1015, 15), f"{r + 1:02d}", font=font(26), fill=(255, 214, 40))
    dr.text((1056, 23), f"/ {NR:02d}", font=font(16, False), fill=(150, 170, 190))
    dr.text((1138, 22), "原速回放", font=font(16), fill=(235, 240, 245))
    dr.text((1216, 22), "1.0×", font=font(16), fill=(235, 240, 245))

    rs = [s for s in SHOTS if s['rally'] == r and s['t0'] <= t] if in_rally else []
    cur = next((s for s in reversed(rs) if t <= s['t1'] + 0.35), None)
    # history (earlier shots in this rally)
    for s in rs:
        if s is cur: continue
        X = s['X']
        dline(dr, [ob(x / FT, y / FT, z) for x, y, z in X], [(170, 190, 90, 150)] * len(X), 1)
        dline(dr, [sv(y / FT, z) for x, y, z in X], [(170, 190, 90, 120)] * len(X), 1)
        for bp in s['bounce']:
            cx, cy = ob(bp[0] / FT, bp[1] / FT)
            dr.ellipse([cx - 5, cy - 3, cx + 5, cy + 3], outline=(110, 240, 230, 130), width=1)
    live = None
    if cur is not None:
        m = cur['ts'] <= t
        X = cur['X'][m]; V = cur['spd'][m]
        if len(X) >= 2:
            sh = [ob(x / FT, y / FT, 0) for x, y, z in X]
            dline(dr, sh, [(0, 0, 0, 70)] * len(sh), 2)
            op = [ob(x / FT, y / FT, z) for x, y, z in X]
            cols = [spd_col(v) + (255,) for v in V]
            dline(dr, op, cols, 3)
            sp = [sv(y / FT, z) for x, y, z in X]
            dline(dr, sp, cols, 3)
            for bp in cur['bounce']:
                # show landing ring once ball has passed it
                k = int(np.argmin(np.linalg.norm(cur['X'][:, :2] - np.array(bp[:2]), axis=1)))
                if cur['ts'][k] <= t:
                    cx, cy = ob(bp[0] / FT, bp[1] / FT)
                    dr.ellipse([cx - 7, cy - 4, cx + 7, cy + 4], outline=(110, 240, 230, 255), width=2)
                    dr.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(110, 240, 230, 255))
                    sx, sy = sv(bp[1] / FT, 0)
                    dr.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], outline=(110, 240, 230, 255), width=2)
            if t <= cur['t1']:
                bx, by = op[-1]; dr.ellipse([bx - 5, by - 5, bx + 5, by + 5], fill=(255, 235, 80, 255), outline=(255, 255, 255, 255))
                sx, sy = sp[-1]; dr.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 235, 80, 255))
                live = float(V[-1])
        k = SHOTS.index(cur) - SHOTS.index(next(s for s in SHOTS if s['rally'] == r)) + 1
        who = "我方击球" if cur['hitter'] == 'N' else "对方击球"
        dr.text((215, 474), f"球路 {k} · {who} · 测得 {cur['v_meas']:.0f} km/h", font=font(13, False), fill=(190, 215, 235))
    # speed card
    show = live if live is not None else (rs[-1]['v_meas'] if rs else None)
    if show is not None:
        txt = f"{show:.0f}"; w = dr.textlength(txt, font=font(40))
        dr.text((1180 - w, 558), txt, font=font(40), fill=spd_col(show) if live is not None else (150, 170, 190))
        gx = 1090 + min(show, 60) / 60 * 150
        dr.polygon([(gx - 5, 602), (gx + 5, 602), (gx, 609)], fill=(255, 255, 255))
    else:
        dr.line([(1127, 577), (1173, 577)], fill=(170, 180, 195), width=4)
    # bottom bar
    dr.polygon([(22, 684), (22, 702), (38, 693)], fill=(80, 230, 200))
    dr.text((54, 680), f"{int(t)//60:02d}:{int(t)%60:02d}", font=font(19), fill=(255, 255, 255))
    dr.text((125, 684), f"/ {int(TOTAL)//60:02d}:{int(TOTAL)%60:02d}", font=font(15, False), fill=(150, 170, 190))
    X0, X1, Y = 208, 1195, 692
    dr.line([(X0, Y), (X1, Y)], fill=(60, 90, 115), width=4)
    xc = X0 + (X1 - X0) * t / TOTAL
    dr.line([(X0, Y), (xc, Y)], fill=(255, 214, 40), width=4)
    for a, b in RALLY_WIN:
        mx = X0 + (X1 - X0) * a / TOTAL
        c = (255, 214, 40) if a <= t else (120, 145, 170)
        dr.ellipse([mx - 4, Y - 4, mx + 4, Y + 4], fill=c)
    dr.ellipse([xc - 6, Y - 6, xc + 6, Y + 6], fill=(255, 255, 255))
    dr.text((1225, 684), f"{TOTAL:.0f} s", font=font(15, False), fill=(150, 170, 190))
    return np.asarray(im)

dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", SRC, "-vf", "fps=30,scale=640:360", "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
FS = 640 * 360 * 3
if CHECK:
    want = sorted(int(float(c) * FPS_OUT) for c in CHECK); k = 0
    while want:
        buf = dec.stdout.read(FS)
        if len(buf) < FS: break
        if k == want[0]:
            fr = render(k / FPS_OUT, np.frombuffer(buf, np.uint8).reshape(360, 640, 3))
            cv2.imwrite(OUT.replace('.mp4', f'_{k/FPS_OUT:.1f}.png'), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)); want.pop(0)
        k += 1
    dec.kill(); sys.exit()
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                        "-r", str(FPS_OUT), "-i", "-", "-i", SRC, "-map", "0:v", "-map", "1:a?",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-c:a", "aac", "-shortest",
                        "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
k = 0
while True:
    buf = dec.stdout.read(FS)
    if len(buf) < FS: break
    enc.stdin.write(render(k / FPS_OUT, np.frombuffer(buf, np.uint8).reshape(360, 640, 3)).tobytes()); k += 1
enc.stdin.close(); enc.wait()
print('done', k, 'frames')
