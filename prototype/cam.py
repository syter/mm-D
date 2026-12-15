import numpy as np, cv2
S='/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
F=554.0; Kmat=np.array([[F,0,640],[0,F,360],[0,0,1.]])
FT=0.3048
G=np.load(S+'/corners.npy')
OBJ=np.array([[0,0,0],[20,0,0],[20,15,0],[0,15,0]],float)*FT   # metres; x across, y along, z up
def pose(i):
    ok,r,t=cv2.solvePnP(OBJ,G[i].astype(float),Kmat,None,flags=cv2.SOLVEPNP_IPPE)
    return r,t
def project(i,P):
    r,t=pose(i); p,_=cv2.projectPoints(np.asarray(P,float).reshape(-1,3),r,t,Kmat,None); return p[:,0,:]
def ray_plane_z(i,uv,z):
    r,t=pose(i); R,_=cv2.Rodrigues(r); C=(-R.T@t).ravel()
    d=R.T@np.linalg.inv(Kmat)@np.array([uv[0],uv[1],1.0]); s=(z-C[2])/d[2]; return C+s*d
def cam_center(i):
    r,t=pose(i); R,_=cv2.Rodrigues(r); return (-R.T@t).ravel()
