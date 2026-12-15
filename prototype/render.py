"""Render pikeqiutest2 serve segment into the pikeqiutest3 dashboard template."""
import sys, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

SRC = sys.argv[1]          # pikeqiutest2.mp4
TPL = sys.argv[2]          # template background frame (png)
OUT = sys.argv[3]          # output mp4
MODE = sys.argv[4] if len(sys.argv) > 4 else "full"   # full | check

FPS = 30.0
SRC_FPS = 34695 / 1157     # 29.987
T0 = 16.0                  # frame index 0 of ball data = 16.0s in source
FT = 0.3048

FONT_B = "/System/Library/Fonts/STHeiti Medium.ttc"
FONT_L = "/System/Library/Fonts/STHeiti Light.ttc"
def font(sz, bold=True):
    return ImageFont.truetype(FONT_B if bold else FONT_L, sz)

# ---------------- ball pixel track (source 1280x720), index = frames after 16.0s
trk = {8:(346,384),9:(350,399),10:(355,416),11:(359,433),12:(363,451),13:(405,438),
       14:(462,407),15:(502,386),16:(538,368),17:(565,356),21:(645,330),22:(655,329),
       23:(666,328),24:(675,328),25:(684,328),26:(691,330),27:(698,331),28:(704,334),
       29:(710,336),30:(714,339),31:(718,342),32:(723,346),33:(725,349),34:(729,354),
       35:(732,359),36:(735,364),37:(738,370),38:(739,372),39:(741,378),40:(743,384),
       41:(745,389),42:(746,392),43:(748,392),44:(749,390),45:(749,389),46:(750,385),
       47:(750,382),48:(750.5,380),49:(751,377),50:(752,376),51:(753,375),52:(753,374),53:(754,373)}
ks = sorted(trk)
def track(fi):
    """Interpolated pixel position at fractional frame fi, or None."""
    if fi < 13 or fi > 53: return None
    lo = max(k for k in ks if k <= fi); hi = min(k for k in ks if k >= fi)
    if lo == hi: return trk[lo]
    a = (fi - lo) / (hi - lo)
    return tuple(trk[lo][j] * (1 - a) + trk[hi][j] * a for j in range(2))

# ---------------- 3D model (feet for court plane, metres for height)
F_HIT, F_BOUNCE, F_END = 13.0, 42.5, 53.0
P0 = np.array([6.0, -1.0]); P1 = np.array([14.5, 42.0])
D = np.linalg.norm(P1 - P0) * FT          # metres
U = (P1 - P0) / np.linalg.norm(P1 - P0)
T = (F_BOUNCE - F_HIT) / SRC_FPS
K = 0.04                                   # drag constant 1/m
V0 = (math.exp(K * D) - 1) / (K * T)       # off-paddle horizontal speed m/s
Z0, ZB = 0.6, 0.037
VZ = (ZB - Z0 + 4.905 * T * T) / T
VB = V0 / (1 + K * V0 * T)                 # speed at bounce
VZB = -(VZ - 9.81 * T) * 0.5

def state(fi):
    """(x_ft, y_ft, z_m, speed_kmh) at source frame fi."""
    t = (fi - F_HIT) / SRC_FPS
    if t <= T:
        s = math.log(1 + K * V0 * t) / K
        v = V0 / (1 + K * V0 * t)
        z = Z0 + VZ * t - 4.905 * t * t
        vz = VZ - 9.81 * t
        p = P0 + U * s / FT
        return p[0], p[1], z, math.hypot(v, vz) * 3.6
    tb = t - T; vh = VB * 0.7
    s = D + math.log(1 + K * vh * tb) / K
    v = vh / (1 + K * vh * tb)
    z = ZB + VZB * tb - 4.905 * tb * tb
    p = P0 + U * s / FT
    return p[0], p[1], max(z, 0.03), math.hypot(v, VZB - 9.81 * tb) * 3.6

# ---------------- panel projections
# oblique view: court ground homography (x 0..20 ft across, y 0..44 ft length)
OB_SRC = np.float32([[0, 0], [20, 0], [20, 44], [0, 44]])
OB_DST = np.float32([[677, 530], [990, 620], [1207, 243], [942, 168]])
HOB = cv2.getPerspectiveTransform(OB_SRC, OB_DST)
PX_PER_M = 38.0
def ob(x, y, z=0.0):
    p = cv2.perspectiveTransform(np.float32([[[x, y]]]), HOB)[0, 0]
    return float(p[0]), float(p[1] - z * PX_PER_M)

# side view: length 0..44 ft -> x 103..557, height m -> y
def sv(y, z):
    return 103 + y / 44 * 454, 617 - z * 29.3

# ---------------- colours
def spd_col(kmh):
    """green -> yellow -> red, as the template gauge (0..60+). RGB."""
    a = max(0.0, min(1.0, kmh / 60))
    stops = [(0, (40, 220, 120)), (0.5, (250, 220, 40)), (1.0, (245, 60, 50))]
    for (a0, c0), (a1, c1) in zip(stops, stops[1:]):
        if a <= a1:
            u = (a - a0) / (a1 - a0)
            return tuple(int(c0[j] + (c1[j] - c0[j]) * u) for j in range(3))
    return stops[-1][1]

# ---------------- background cleanup
bg = cv2.cvtColor(cv2.imread(TPL), cv2.COLOR_BGR2RGB)
# header right: interpolate each row between x=940 and x=1279
for yy in range(0, 64):
    a, b = bg[yy, 940].astype(float), bg[yy, 1279].astype(float)
    for xx in range(950, 1280):
        u = (xx - 940) / (1279 - 940)
        bg[yy, xx] = (a * (1 - u) + b * u).astype(np.uint8)
# bottom bar: each row = colour at x=1279... use x=195 (empty)
for yy in range(668, 720):
    bg[yy, :] = bg[yy, 195]
# speed number area
bg[556:604, 1090:1184] = bg[580, 1150]

def dline(dr, pts, cols, w):
    for i in range(1, len(pts)):
        dr.line([pts[i - 1], pts[i]], fill=cols[i], width=w)

# ---------------- timeline of the output
# segment A: source 14.0-19.0 at 1x ; segment B: source 15.9-17.9 at 0.25x
SEG_A = (14.0, 19.0, 1.0)
SEG_B = (15.9, 17.9, 0.25)
lenA = (SEG_A[1] - SEG_A[0]) / SEG_A[2]
lenB = (SEG_B[1] - SEG_B[0]) / SEG_B[2]
TOTAL = lenA + lenB
NOUT = int(round(TOTAL * FPS))

def src_time(k):
    t = k / FPS
    if t < lenA: return SEG_A[0] + t * SEG_A[2], SEG_A[2]
    return SEG_B[0] + (t - lenA) * SEG_B[2], SEG_B[2]

# source frames (decode once, keep 13.9..19.1 s)
def load_frames():
    cmd = ["ffmpeg", "-v", "error", "-ss", "13.9", "-t", "5.3", "-i", SRC,
           "-vf", "scale=640:360", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640, 3)
    return arr
FR = load_frames()
def frame_at(ts):
    i = int(round((ts - 13.9) * SRC_FPS))
    return FR[max(0, min(len(FR) - 1, i))]

f_title = font(24); f_mid = font(15); f_small = font(13, False)
f_num = font(40); f_unit = font(16)

def render(k):
    ts, rate = src_time(k)
    fi = (ts - T0) * SRC_FPS            # fractional ball-data frame
    img = bg.copy()
    # video panel (0,66)-(640,426)
    img[66:426, 0:640] = frame_at(ts)
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")

    # header
    dr.text((975, 22), "片段", font=font(16, False), fill=(150, 170, 190))
    dr.text((1015, 15), "01", font=font(26), fill=(255, 214, 40))
    dr.text((1056, 23), "/ 01", font=font(16, False), fill=(150, 170, 190))
    lab = "原速回放" if rate == 1.0 else "慢速回放"
    dr.text((1138, 22), lab, font=font(16), fill=(235, 240, 245))
    dr.text((1216, 22), "1.0×" if rate == 1.0 else "0.25×", font=font(16), fill=(235, 240, 245))

    flying = F_HIT <= fi <= F_END
    shot_done = fi > F_END
    fe = min(fi, F_END)
    # ---- video overlay trail
    if fi >= F_HIT:
        pts, cols = [], []
        f = max(F_HIT, fe - 14)
        while f <= fe + 1e-6:
            p = track(f)
            if p:
                pts.append((p[0] / 2, 66 + p[1] / 2)); cols.append(spd_col(state(f)[3]) + (235,))
            f += 0.5
        if len(pts) > 1 and not (shot_done and fi > F_END + 20):
            dline(dr, pts, cols, 3)
            x, y = pts[-1]
            dr.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(255, 255, 255, 255))
    # ---- oblique + side view
    if fi >= F_HIT:
        o_pts, o_col, s_pts, sh = [], [], [], []
        f = F_HIT
        while f <= fe + 1e-6:
            x, y, z, v = state(f)
            o_pts.append(ob(x, y, z)); o_col.append(spd_col(v) + (255,))
            s_pts.append(sv(y, z)); sh.append(ob(x, y, 0))
            f += 0.25
        # ground shadow
        dline(dr, sh, [(0, 0, 0, 70)] * len(sh), 2)
        dline(dr, o_pts, o_col, 3)
        dline(dr, s_pts, o_col, 3)
        if fi >= F_BOUNCE:   # landing marker
            bx, by, _, _ = state(F_BOUNCE)
            cx, cy = ob(bx, by)
            dr.ellipse([cx - 7, cy - 4, cx + 7, cy + 4], outline=(110, 240, 230, 255), width=2)
            dr.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(110, 240, 230, 255))
            sx, sy = sv(by, 0)
            dr.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], outline=(110, 240, 230, 255), width=2)
        x, y, z, v = state(fe)
        bxp, byp = o_pts[-1]
        dr.ellipse([bxp - 5, byp - 5, bxp + 5, byp + 5], fill=(255, 235, 80, 255), outline=(255, 255, 255, 255))
        sx, sy = s_pts[-1]
        dr.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 235, 80, 255))
    # ---- speed card
    if flying:
        v = state(fi)[3]
        txt = f"{v:.0f}"
        w = dr.textlength(txt, font=f_num)
        dr.text((1180 - w, 558), txt, font=f_num, fill=spd_col(v))
        gx = 1090 + min(v, 60) / 60 * 150
        dr.polygon([(gx - 5, 602), (gx + 5, 602), (gx, 609)], fill=(255, 255, 255))
    elif shot_done:
        txt = f"{V0 * 3.6:.0f}"
        w = dr.textlength(txt, font=f_num)
        dr.text((1180 - w, 558), txt, font=f_num, fill=spd_col(V0 * 3.6))
        dr.text((1092, 590), "出手", font=f_small, fill=(150, 170, 190))
    else:
        dr.line([(1127, 577), (1173, 577)], fill=(170, 180, 195), width=4)
    # info line under side view label: serve summary once landed
    if fi >= F_BOUNCE:
        avg = D / T * 3.6
        dr.text((180, 474), f"发球  出手 ≈{V0*3.6:.0f} km/h   均速 ≈{avg:.0f} km/h   飞行 {T:.2f}s   距离 {D:.1f} m",
                font=f_small, fill=(190, 215, 235))

    # ---- bottom bar
    tnow = k / FPS
    dr.polygon([(22, 684), (22, 702), (38, 693)], fill=(80, 230, 200))
    dr.text((54, 680), f"00:{int(tnow):02d}", font=font(19), fill=(255, 255, 255))
    dr.text((125, 684), f"/ 00:{int(math.ceil(TOTAL)):02d}", font=font(15, False), fill=(150, 170, 190))
    X0, X1, Y = 208, 1195, 692
    dr.line([(X0, Y), (X1, Y)], fill=(60, 90, 115), width=4)
    xc = X0 + (X1 - X0) * tnow / TOTAL
    dr.line([(X0, Y), (xc, Y)], fill=(255, 214, 40), width=4)
    # markers: serve contact in A, replay start, serve contact in B
    tm = [(F_HIT / SRC_FPS + T0 - SEG_A[0]), lenA, lenA + (F_HIT / SRC_FPS + T0 - SEG_B[0]) / SEG_B[2]]
    for t in tm:
        mx = X0 + (X1 - X0) * t / TOTAL
        c = (255, 214, 40) if t <= tnow else (120, 145, 170)
        dr.ellipse([mx - 4, Y - 4, mx + 4, Y + 4], fill=c)
    dr.ellipse([xc - 6, Y - 6, xc + 6, Y + 6], fill=(255, 255, 255))
    dr.text((1225, 684), f"{TOTAL:.0f} s", font=font(15, False), fill=(150, 170, 190))
    return np.asarray(im)

if MODE == "check":
    for k in [int(lenA * FPS * 0.42), int(lenA * FPS * 0.5), int((lenA + lenB * 0.75) * FPS)]:
        cv2.imwrite(OUT.replace(".mp4", f"_{k}.png"), cv2.cvtColor(render(k), cv2.COLOR_RGB2BGR))
    print("V0 km/h", V0 * 3.6, "avg", D / T * 3.6, "T", T, "D", D, "frames", NOUT)
    sys.exit()

enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", "1280x720", "-r", str(FPS), "-i", "-",
                        "-ss", str(SEG_A[0]), "-t", str(lenA), "-i", SRC,
                        "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "18", "-c:a", "aac", "-af", f"apad=whole_dur={TOTAL}", "-t", str(TOTAL),
                        "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for k in range(NOUT):
    enc.stdin.write(render(k).tobytes())
enc.stdin.close(); enc.wait()
print("done", OUT, NOUT, "frames")
