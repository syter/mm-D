import numpy as np, json, cv2
S='/private/tmp/claude-501/s/657044430930/scratchpad/pb/v2all'
raw=json.load(open(S+'/corners_raw.json')); N=len(raw)
C=np.full((N,4,2),np.nan)
for k,v in raw.items():
    if v is not None: C[int(k)]=v
valid=~np.isnan(C[:,0,0])
med=np.full_like(C,np.nan)
for i in range(N):
    w=C[max(0,i-12):i+13]; w=w[~np.isnan(w[:,0,0])]
    if len(w)>=5: med[i]=np.median(w,0)
dev=np.nanmax(np.linalg.norm(C-med,axis=2),axis=1)
good=valid&(dev<25)
print('valid',valid.sum(),'good',good.sum(),'of',N)
idx=np.arange(N); G=C.copy()
for c in range(4):
    for d in range(2):
        G[:,c,d]=np.interp(idx,idx[good],C[good,c,d])
K=np.ones(5)/5
for c in range(4):
    for d in range(2):
        G[:,c,d]=np.convolve(np.pad(G[:,c,d],2,mode='edge'),K,'valid')
W=np.float32([[0,0],[20,0],[20,15],[0,15]])
fs=[]
for i in np.where(good)[0]:
    H=cv2.getPerspectiveTransform(W,np.float32(G[i]))
    T=np.array([[1,0,-640],[0,1,-360],[0,0,1]])@H
    h1,h2=T[:,0],T[:,1]
    f2=-(h1[0]*h2[0]+h1[1]*h2[1])/(h1[2]*h2[2])
    if f2>0: fs.append(np.sqrt(f2))
fs=np.array(fs); print('focal median',np.median(fs),'p25',np.percentile(fs,25),'p75',np.percentile(fs,75))
# gaps report
bad=np.where(~good)[0]
runs=[];
for i in bad:
    if runs and i==runs[-1][1]+1: runs[-1][1]=i
    else: runs.append([i,i])
print('bad runs >10 frames:',[(round(a/29.987,1),round(b/29.987,1)) for a,b in runs if b-a>10])
np.save(S+'/corners.npy',G); np.save(S+'/good.npy',good)
