import numpy as np, sys
x=np.fromfile(sys.argv[1],dtype=np.int16).astype(float)/32768
sr=16000
# high-pass (paddle "pop" is bright): simple first difference
h=np.diff(x,prepend=0)
hop=160 # 10ms
n=len(h)//hop
e=np.sqrt((h[:n*hop].reshape(n,hop)**2).mean(1))
bgr=np.array([np.median(e[max(0,i-50):i+50]) for i in range(n)])
r=e/(bgr+1e-6)
peaks=[]
for i in range(2,n-2):
    if r[i]>=r[i-2:i+3].max() and r[i]>2.3:
        peaks.append((i*hop/sr, r[i], e[i]))
for t,rr,ee in peaks: print(f"{t:6.2f}  ratio={rr:5.1f}  energy={ee*1000:6.1f}")
