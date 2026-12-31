"""Face triangles, split line and hair streamlines, all measured on the painting."""
import cv2, numpy as np, mediapipe as mp, itertools, json
P=np.load('lm.npy'); im=cv2.imread('stieler.jpg'); H,W=im.shape[:2]
E={tuple(sorted(e)) for e in mp.solutions.face_mesh.FACEMESH_TESSELATION}; nb={}
for a,b in E: nb.setdefault(a,set()).add(b); nb.setdefault(b,set()).add(a)
T=sorted({tuple(sorted((a,b,c))) for a,b in E for c in nb[a]&nb[b]})
np.save('tri.npy',np.array(T)); print(len(T),'tri; z',P[:,2].min(),P[:,2].max())
mid=[10,151,9,8,168,6,197,195,5,4,1,19,94,2,164,0,11,12,13,14,15,16,17,18,200,199,175,152]
print('mid',P[mid,:2].astype(int).tolist()); print('eye',P[473].astype(int),P[[263,362,386,374],:2].astype(int).tolist()); print('454',P[454],'323',P[323],'132',P[361])
# hair
g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
poly=np.array([(900,40),(1220,30),(1390,120),(1440,240),(1500,360),(1660,470),(1670,610),(1560,650),(1480,640),(1430,690),(1380,740),(1290,720),(1250,640),(1230,480),(1170,440),(1080,425),(900,420)])
m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[poly],255)
b=((cv2.GaussianBlur(g,(0,0),5)>31)&((hsv[...,1]<120)|(g<75))).astype(np.uint8)*255
b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8)); b=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((9,9),np.uint8)); m&=b
cv2.imwrite('hair.png',m)
f=cv2.GaussianBlur(g,(0,0),1.5); gx,gy=cv2.Sobel(f,cv2.CV_32F,1,0),cv2.Sobel(f,cv2.CV_32F,0,1); B=lambda a:cv2.GaussianBlur(a,(0,0),7)
th=.5*np.arctan2(2*B(gx*gy),B(gx*gx)-B(gy*gy))+np.pi/2
rng=np.random.default_rng(1); ys,xs=np.nonzero(m); S=[]
w=g[ys,xs]+25; pick=rng.choice(len(xs),2600,p=w/w.sum())
for x,y in zip(xs[pick],ys[pick]):
    out=[]
    for s in (1,-1):
        p=np.array([x,y],float); d=None; q=[]
        for _ in range(rng.integers(20,60)):
            i,j=int(p[1]),int(p[0])
            if not(0<=i<H and 0<=j<W) or not m[i,j]: break
            v=np.array([np.cos(th[i,j]),np.sin(th[i,j])])*s
            if d is not None and v@d<0: v=-v
            d=v if d is None else .6*d+.4*v; d/=np.linalg.norm(d); q.append(p.copy()); p=p+d*5
        out=q[::-1]+out if s==1 else out+q[1:]
    if len(out)>9: S.append((np.array(out),float(g[y,x])))
np.save('hair.npy',np.array(S,dtype=object),allow_pickle=True); print(len(S),'strands')
v=(im*.4).astype(np.uint8)
for q,l in S: cv2.polylines(v,[q.astype(int)],False,(int(l),255,255),1,cv2.LINE_AA)
cv2.imwrite('v.png',v[20:1100,700:1700])
