import cv2, numpy as np, sys, json
cap=cv2.VideoCapture(sys.argv[1]); out={}
prev=None; i=0
while True:
    ok,img=cap.read()
    if not ok: break
    if prev is not None:
        hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV)
        m=cv2.inRange(hsv,(20,60,110),(45,255,255))
        d=cv2.absdiff(img,prev).max(axis=2)
        m=cv2.bitwise_and(m,(d>18).astype(np.uint8)*255)
        n,lab,st,cen=cv2.connectedComponentsWithStats(m)
        c=[(int(st[k,4]),round(cen[k,0]),round(cen[k,1])) for k in range(1,n) if 3<=st[k,4]<=400 and max(st[k,2],st[k,3])<=3.5*min(st[k,2],st[k,3])+2]
        c.sort(reverse=True); out[i]=c[:4]
    prev=img; i+=1
json.dump(out,open(sys.argv[2],'w'))
print(i)
