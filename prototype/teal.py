import cv2, numpy as np, sys, json
def inter(a1,a2,b1,b2):
    d=(a2-a1); e=(b2-b1); M=np.array([d,-e]).T
    if abs(np.linalg.det(M))<1e-6: return None
    s=np.linalg.solve(M,b1-a1); return a1+s[0]*d
def corners(img):
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
    m=cv2.inRange(hsv,(75,80,60),(100,255,230))
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    n,lab,st,cen=cv2.connectedComponentsWithStats(m)
    keep=[k for k in range(1,n) if st[k,4]>800 and st[k,3]>30 and cen[k][1]>300]
    if not keep: return None
    big=max(keep,key=lambda k:st[k,4])
    # drop pieces lying entirely above the big piece's top (far court strip)
    keep=[k for k in keep if st[k,1]+st[k,3] > st[big,1]+10]
    comp=np.isin(lab,keep).astype(np.uint8)*255
    cnts,_=cv2.findContours(comp,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    hull=cv2.convexHull(np.vstack(cnts))
    poly=cv2.approxPolyDP(hull,0.006*cv2.arcLength(hull,True),True)[:,0,:].astype(float)
    while len(poly)>4:
        L=[np.linalg.norm(poly[(i+1)%len(poly)]-poly[i]) for i in range(len(poly))]
        i=int(np.argmin(L)); n_=len(poly)
        p=inter(poly[(i-1)%n_],poly[i],poly[(i+2)%n_],poly[(i+1)%n_])
        if p is None or np.any(np.abs(p)>4000):
            poly=np.delete(poly,(i+1)%n_,0); continue
        poly[i]=p; poly=np.delete(poly,(i+1)%n_,0)
    if len(poly)<4: return None
    s=poly[np.argsort(poly[:,1])]; top=s[:2][np.argsort(s[:2,0])]; bot=s[2:][np.argsort(s[2:,0])]
    return np.array([bot[0],bot[1],top[1],top[0]])
if __name__=='__main__':
    cap=cv2.VideoCapture(sys.argv[1]); res={}; i=0
    while True:
        ok,img=cap.read()
        if not ok: break
        c=corners(img); res[i]=None if c is None else c.round(1).tolist(); i+=1
    json.dump(res,open(sys.argv[2],'w')); print(i)
