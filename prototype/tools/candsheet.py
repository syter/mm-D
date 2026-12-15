import cv2, numpy as np, json, sys
S='/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
FPS=34695/1157
ts=[float(l) for l in open(S+'/cand_raw.txt')]
c=[]
for t in ts:
    if not c or t-c[-1]>0.12: c.append(t)
json.dump(c,open(S+'/cand.json','w'))
det=json.load(open(S+'/det.json'))
cap=cv2.VideoCapture('/Volumes/syterSsd/Downloads/pikeqiutest2.mp4')
frames={}
need={int(round(t*FPS)) for t in c}
i=0
while True:
    ok,img=cap.read()
    if not ok: break
    if i in need: frames[i]=img
    i+=1
tiles=[]
for k,t in enumerate(c):
    fi=int(round(t*FPS)); img=frames[fi].copy()
    for d in range(-3,6):
        for a,x,y in det.get(str(fi+d),[])[:2]:
            cv2.circle(img,(x,y),10,(0,0,255) if d<=0 else (255,0,255),2)
    img=cv2.resize(img,(640,360))
    cv2.putText(img,f"#{k} {t:.2f}s",(8,30),0,0.9,(0,255,255),2)
    tiles.append(img)
while len(tiles)%16: tiles.append(np.zeros_like(tiles[0]))
for s in range(len(tiles)//16):
    t=tiles[s*16:(s+1)*16]
    cv2.imwrite(f"{S}/cs_{s}.jpg",np.vstack([np.hstack(t[r*4:(r+1)*4]) for r in range(4)]))
print(len(c))
