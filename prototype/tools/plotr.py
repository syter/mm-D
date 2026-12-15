import cv2, numpy as np, json, sys
S='/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
FPS=34695/1157
det=json.load(open(S+'/det.json')); cand=json.load(open(S+'/cand.json'))
a,b=float(sys.argv[1]),float(sys.argv[2]); W=1800; H=700
img=np.full((H,W,3),255,np.uint8)
X=lambda t:int(60+(t-a)/(b-a)*(W-80))
for t in np.arange(np.ceil(a*2)/2,b,0.5):
    cv2.line(img,(X(t),0),(X(t),H),(225,225,225) if t%1 else (180,180,180),1)
    if t%1==0: cv2.putText(img,f"{t:.0f}",(X(t)+2,H-5),0,0.5,(0,0,0),1)
for t in cand:
    if a<=t<=b: cv2.line(img,(X(t),0),(X(t),H),(0,0,255),1); cv2.putText(img,f"{t:.2f}",(X(t)+2,15),0,0.4,(0,0,255),1)
# top half: image x (0..1280) ; bottom half: image y (200..720)
cv2.line(img,(0,H//2),(W,H//2),(0,0,0),1)
for f in range(int(a*FPS),int(b*FPS)):
    for k,(ar,x,y) in enumerate(det.get(str(f),[])[:3]):
        if not (200<y<720): continue
        t=f/FPS; col=(200,0,0) if k==0 else (230,160,160)
        cv2.circle(img,(X(t),int(10+x/1280*(H//2-20))),2,col,-1)
        cv2.circle(img,(X(t),int(H//2+10+(y-200)/520*(H//2-30))),2,(0,140,0) if k==0 else (150,220,150),-1)
cv2.putText(img,"top: ball image x (0 left..1280 right)   bottom: ball image y (200 top..720 bottom)",(70,35),0,0.5,(0,0,0),1)
cv2.imwrite(f"{S}/plot_{a:g}.png",img)
