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

# ---- layout: video 980x551 left, top-down panel right (x 980..1280)
VW, VH = 980, 551
PX0 = 980
CT, CB = 150, 500                    # court top/bottom y (far / near baseline)
SC = (CB - CT) / 44.0                # px per ft
CX0 = 1130 - 10 * SC                 # court left x (centre at 1130)
CLIP = (PX0 + 2, 118, 1278, 536)
def td(x, y):
    return CX0 + x * SC, CB - y * SC
def spd_col(kmh):
    a = max(0.0, min(1.0, kmh / 60))
    stops = [(0, (40, 220, 120)), (0.5, (250, 220, 40)), (1.0, (245, 60, 50))]
    for (a0, c0), (a1, c1) in zip(stops, stops[1:]):
        if a <= a1:
            u = (a - a0) / (a1 - a0)
            return tuple(int(c0[j] + (c1[j] - c0[j]) * u) for j in range(3))
    return stops[-1][1]

# ---- background: header & bottom bar from template, main area rebuilt
tpl = cv2.cvtColor(cv2.imread(TPL), cv2.COLOR_BGR2RGB)
bg = tpl.copy()
for yy in range(0, 64):
    a, b = bg[yy, 940].astype(float), bg[yy, 1279].astype(float)
    for xx in range(950, 1280):
        u = (xx - 940) / (1279 - 940); bg[yy, xx] = (a * (1 - u) + b * u).astype(np.uint8)
for yy in range(668, 720):
    bg[yy, :] = bg[yy, 195]
# main area gradient (template panel colours)
top, bot = np.array([16, 44, 66], float), np.array([8, 28, 45], float)
for yy in range(66, 668):
    u = (yy - 66) / 602; bg[yy, :] = (top * (1 - u) + bot * u).astype(np.uint8)
card = tpl[526:643, 1074:1257].copy()            # speed card from template
card[30:78, 16:110] = card[54, 76]               # clear the dash
CARD_XY = (PX0 + (300 - card.shape[1]) // 2, 545)
bg[CARD_XY[1]:CARD_XY[1] + card.shape[0], CARD_XY[0]:CARD_XY[0] + card.shape[1]] = card
pim = Image.fromarray(bg); pd = ImageDraw.Draw(pim, "RGBA")
pd.line([(PX0, 66), (PX0, 668)], fill=(40, 75, 100), width=2)
pd.line([(0, 66 + VH), (PX0, 66 + VH)], fill=(40, 75, 100), width=2)
for gx in range(PX0 + 20, 1280, 28): pd.line([(gx, 118), (gx, 536)], fill=(40, 80, 110, 60), width=1)
for gy in range(130, 536, 28): pd.line([(PX0 + 4, gy), (1276, gy)], fill=(40, 80, 110, 60), width=1)
pd.rectangle([PX0 + 14, 80, PX0 + 17, 100], fill=(80, 230, 200))
pd.text((PX0 + 26, 78), "俯视视角", font=ImageFont.truetype(FONT_B, 18), fill=(235, 240, 245))
pd.text((PX0 + 110, 82), "球路与落点", font=ImageFont.truetype(FONT_L, 13), fill=(150, 170, 190))
# legend
lf = ImageFont.truetype(FONT_L, 11)
for i in range(16): pd.line([(PX0 + 26 + i, 110), (PX0 + 27 + i, 110)], fill=(40 + i * 13, 220 - i * 8, 120 - i * 4), width=3)
pd.text((PX0 + 46, 103), "当前球路", font=lf, fill=(170, 185, 200))
pd.ellipse([PX0 + 110, 105, PX0 + 120, 115], outline=(110, 240, 230), width=2)
pd.text((PX0 + 124, 103), "落点", font=lf, fill=(170, 185, 200))
pd.line([(PX0 + 160, 110), (PX0 + 176, 110)], fill=(170, 190, 90), width=1)
pd.text((PX0 + 180, 103), "历史", font=lf, fill=(170, 185, 200))
pd.ellipse([PX0 + 214, 106, PX0 + 222, 114], fill=(255, 235, 80))
pd.text((PX0 + 226, 103), "大小=高度", font=lf, fill=(170, 185, 200))
# court (top-down)
x0, y0 = td(0, 44); x1, y1 = td(20, 0)
pd.rectangle([x0 - 10, y0 - 10, x1 + 10, y1 + 10], fill=(22, 70, 105))
pd.rectangle([x0, y0, x1, y1], fill=(31, 117, 178))
for yk0, yk1 in ((15, 22), (22, 29)):
    a_, b_ = td(0, yk1), td(20, yk0); pd.rectangle([a_[0], a_[1], b_[0], b_[1]], fill=(42, 150, 196))
W_ = (235, 245, 250)
pd.rectangle([x0, y0, x1, y1], outline=W_, width=2)
for yy_ in (15, 29): pd.line([td(0, yy_), td(20, yy_)], fill=W_, width=2)
pd.line([td(10, 0), td(10, 15)], fill=W_, width=2); pd.line([td(10, 29), td(10, 44)], fill=W_, width=2)
n0, n1 = td(-1, 22), td(21, 22)
pd.line([n0, n1], fill=(20, 30, 40), width=5); pd.line([n0, n1], fill=(250, 250, 250), width=2)
for p_ in (n0, n1): pd.ellipse([p_[0] - 3, p_[1] - 3, p_[0] + 3, p_[1] + 3], fill=(250, 250, 250))
sf = ImageFont.truetype(FONT_B, 13)
pd.text((PX0 + 12, td(0, 40)[1]), "对\n方", font=sf, fill=(200, 215, 230), spacing=2)
pd.text((PX0 + 12, td(0, 6)[1]), "我\n方", font=sf, fill=(200, 215, 230), spacing=2)
bg = np.asarray(pim).copy()

def dline(dr, pts, cols, w):
    for i in range(1, len(pts)):
        dr.line([pts[i - 1], pts[i]], fill=cols[i], width=w)

def rally_at(t):
    cur = 0
    for i, (a, b) in enumerate(RALLY_WIN):
        if t >= a: cur = i
    return cur

def clipok(p):
    return CLIP[0] <= p[0] <= CLIP[2] and CLIP[1] <= p[1] <= CLIP[3]

def cdline(dr, pts, cols, w):
    for i in range(1, len(pts)):
        if clipok(pts[i - 1]) and clipok(pts[i]): dr.line([pts[i - 1], pts[i]], fill=cols[i], width=w)

def render(t, vid):
    img = bg.copy(); img[66:66 + VH, 0:VW] = vid
    im = Image.fromarray(img); dr = ImageDraw.Draw(im, "RGBA")
    r = rally_at(t)
    in_rally = RALLY_WIN[r][0] <= t <= RALLY_WIN[r][1] + 1.5
    dr.text((975, 22), "片段", font=font(16, False), fill=(150, 170, 190))
    dr.text((1015, 15), f"{r + 1:02d}", font=font(26), fill=(255, 214, 40))
    dr.text((1056, 23), f"/ {NR:02d}", font=font(16, False), fill=(150, 170, 190))
    dr.text((1138, 22), "原速回放", font=font(16), fill=(235, 240, 245))
    dr.text((1216, 22), "1.0×", font=font(16), fill=(235, 240, 245))

    rs = [s for s in SHOTS if s['rally'] == r and s['t0'] <= t] if in_rally else []
    cur = next((s for s in reversed(rs) if t <= s['t1'] + 0.35), None)
    for s in rs:
        if s is cur: continue
        P = [td(x / FT, y / FT) for x, y, z in s['X']]
        cdline(dr, P, [(170, 190, 90, 150)] * len(P), 1)
        for bp in s['bounce']:
            cx, cy = td(bp[0] / FT, bp[1] / FT)
            if clipok((cx, cy)): dr.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], outline=(110, 240, 230, 120), width=1)
    live = None
    if cur is not None:
        m = cur['ts'] <= t
        X = cur['X'][m]; V = cur['spd'][m]
        if len(X) >= 2:
            P = [td(x / FT, y / FT) for x, y, z in X]
            cdline(dr, P, [spd_col(v) + (255,) for v in V], 3)
            for bp in cur['bounce']:
                k = int(np.argmin(np.linalg.norm(cur['X'][:, :2] - np.array(bp[:2]), axis=1)))
                if cur['ts'][k] <= t:
                    cx, cy = td(bp[0] / FT, bp[1] / FT)
                    if clipok((cx, cy)):
                        dr.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], outline=(110, 240, 230, 255), width=2)
                        dr.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(110, 240, 230, 255))
            if t <= cur['t1']:
                bx, by = P[-1]; z = float(X[-1][2]); rad = 3.5 + 2.2 * max(0.0, min(z, 3.0))
                if clipok((bx, by)):
                    dr.ellipse([bx - rad - 3, by - rad + 3, bx + rad - 3, by + rad + 3], fill=(0, 0, 0, 70))
                    dr.ellipse([bx - rad, by - rad, bx + rad, by + rad], fill=(255, 235, 80, 255), outline=(255, 255, 255, 255))
                live = float(V[-1])
                dr.text((PX0 + 200, 512), f"高 {z:.1f} m", font=font(12, False), fill=(190, 215, 235))
        k = SHOTS.index(cur) - SHOTS.index(next(s for s in SHOTS if s['rally'] == r)) + 1
        who = "我方击球" if cur['hitter'] == 'N' else "对方击球"
        dr.text((18, 66 + VH + 15), f"球路 {k}  ·  {who}  ·  测得 {cur['v_meas']:.0f} km/h", font=font(16, False), fill=(200, 220, 235))
    dr.text((PX0 - 112, 66 + VH + 17), "单机位估算", font=font(13, False), fill=(150, 170, 190))
    cx0, cy0 = CARD_XY
    show = live if live is not None else (rs[-1]['v_meas'] if rs else None)
    if show is not None:
        txt = f"{show:.0f}"; w = dr.textlength(txt, font=font(40))
        dr.text((cx0 + 106 - w, cy0 + 32), txt, font=font(40), fill=spd_col(show) if live is not None else (150, 170, 190))
        gx = cx0 + 16 + min(show, 60) / 60 * 150
        dr.polygon([(gx - 5, cy0 + 76), (gx + 5, cy0 + 76), (gx, cy0 + 83)], fill=(255, 255, 255))
    else:
        dr.line([(cx0 + 53, cy0 + 51), (cx0 + 99, cy0 + 51)], fill=(170, 180, 195), width=4)
    dr.polygon([(22, 684), (22, 702), (38, 693)], fill=(80, 230, 200))
    dr.text((54, 680), f"{int(t)//60:02d}:{int(t)%60:02d}", font=font(19), fill=(255, 255, 255))
    dr.text((125, 684), f"/ {int(TOTAL)//60:02d}:{int(TOTAL)%60:02d}", font=font(15, False), fill=(150, 170, 190))
    X0, X1, Y = 208, 1195, 692
    dr.line([(X0, Y), (X1, Y)], fill=(60, 90, 115), width=4)
    xc = X0 + (X1 - X0) * t / TOTAL
    dr.line([(X0, Y), (xc, Y)], fill=(255, 214, 40), width=4)
    for a, b in RALLY_WIN:
        mx = X0 + (X1 - X0) * a / TOTAL
        dr.ellipse([mx - 4, Y - 4, mx + 4, Y + 4], fill=(255, 214, 40) if a <= t else (120, 145, 170))
    dr.ellipse([xc - 6, Y - 6, xc + 6, Y + 6], fill=(255, 255, 255))
    dr.text((1225, 684), f"{TOTAL:.0f} s", font=font(15, False), fill=(150, 170, 190))
    return np.asarray(im)

dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", SRC, "-vf", "fps=30,scale=980:551", "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
FS = VW * VH * 3
if CHECK:
    want = sorted(int(float(c) * FPS_OUT) for c in CHECK); k = 0
    while want:
        buf = dec.stdout.read(FS)
        if len(buf) < FS: break
        if k == want[0]:
            fr = render(k / FPS_OUT, np.frombuffer(buf, np.uint8).reshape(VH, VW, 3))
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
    enc.stdin.write(render(k / FPS_OUT, np.frombuffer(buf, np.uint8).reshape(VH, VW, 3)).tobytes()); k += 1
enc.stdin.close(); enc.wait()
print('done', k, 'frames')
