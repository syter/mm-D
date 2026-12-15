import sys; sys.path.insert(0,'/private/tmp/claude-501/s/657044430930/scratchpad')
from cam import *
cap=cv2.VideoCapture('/Volumes/syterSsd/Downloads/pikeqiutest2.mp4')
FPS=34695/1157; tiles=[]
L=[((0,0),(20,0)),((20,0),(20,44)),((20,44),(0,44)),((0,44),(0,0)),((0,15),(20,15)),((0,29),(20,29)),((10,0),(10,15)),((10,29),(10,44))]
for t in [0.5,5,12,14,16.4,17.3,20,25,31,36,40,45,52,58,63,66,70,75]:
    i=int(t*FPS); cap.set(cv2.CAP_PROP_POS_FRAMES,i); ok,img=cap.read()
    for a,b in L:
        P=[[a[0]*FT,a[1]*FT,0],[b[0]*FT,b[1]*FT,0]]
        p=project(i,P).astype(int); cv2.line(img,tuple(p[0]),tuple(p[1]),(0,0,255),2)
    p=project(i,[[-1*FT,22*FT,0.914],[21*FT,22*FT,0.914],[-1*FT,22*FT,0],[21*FT,22*FT,0]]).astype(int)
    cv2.line(img,tuple(p[0]),tuple(p[1]),(255,0,255),2); cv2.line(img,tuple(p[0]),tuple(p[2]),(255,0,255),2); cv2.line(img,tuple(p[1]),tuple(p[3]),(255,0,255),2)
    c=cam_center(i); cv2.putText(img,f"{t} cam=({c[0]:.1f},{c[1]:.1f},{c[2]:.2f})m",(10,40),0,1,(0,255,255),2)
    tiles.append(cv2.resize(img,(640,360)))
tiles+=[np.zeros_like(tiles[0])]*(-len(tiles)%4)
cv2.imwrite(S+'/calchk.jpg',np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
