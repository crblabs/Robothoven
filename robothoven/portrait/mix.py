"""Join the painting and the robot along the axis of the face."""
import cv2, numpy as np
from PIL import Image, ImageDraw
im=np.array(Image.open('stieler.jpg').convert('RGB')).astype(np.float32); H,W=im.shape[:2]
r=Image.open('robot.png').resize((840,1160),Image.LANCZOS); R=np.zeros((H,W,4),np.float32); R[20:1180,880:1720]=np.array(r)
a=R[...,3]/255; rgb=R[...,:3]
P=np.load('lm.npy'); mid=[(985,0),(962,120),(938,260),(925,400)]+[tuple(P[i,:2]) for i in (10,151,9,8,168,6,197,195,5,4,1)]+[(968,875),(990,905),(1006,925),(1010,950),(1012,985),(1022,1036),(1037,1065),(1050,1130)]
ys=np.arange(H); xm=np.interp(ys,[p[1] for p in mid],[p[0] for p in mid]); xm=cv2.GaussianBlur(xm.astype(np.float32).reshape(-1,1),(1,0) if 0 else (1,41),0,sigmaY=9).ravel()
rng=np.random.default_rng(5)
def noise(s): n=cv2.resize(rng.normal(size=(H//s+2,W//s+2)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC); return n
X=np.arange(W)[None,:]-xm[:,None]
d=X+11*noise(60)+4*noise(19)+1.2*noise(6)                      # ragged edge, like flaking paint
right=np.clip(d/2.2+.5,0,1)
def poly(pts,blur=2): m=Image.new('L',(W,H)); ImageDraw.Draw(m).polygon(pts,fill=255); return cv2.GaussianBlur(np.array(m).astype(np.float32)/255,(0,0),blur)
collar=poly([(1392,728),(1340,785),(1287,842),(1232,945),(1158,1066),(1118,1122),(1040,1140),(900,1180),(1900,1180),(1900,728)],1.2)
# area of the painting that the robot replaces: hair and skin on the right
skin=poly([(925,395),(1090,415),(1170,440),(1235,490),(1262,650),(1300,740),(1290,842),(1232,945),(1158,1066),(1118,1122),(1040,1130),(925,1000)],3)
hair=cv2.GaussianBlur(cv2.dilate(cv2.imread('hair.png',0),np.ones((31,31),np.uint8)).astype(np.float32)/255,(0,0),10)
gone=np.maximum(skin,hair)*(1-collar)*right
tile=im[70:330,1590:1890]; tile=np.concatenate([tile,tile[:,::-1]],1); tile=np.concatenate([tile,tile[::-1]],0)     # dark cracked background of the painting itself
bg=np.tile(tile,(H//tile.shape[0]+1,W//tile.shape[1]+1,1))[:H,:W]
crack=(bg-cv2.GaussianBlur(bg,(0,0),6)).mean(2,keepdims=True)
base=im*(1-gone[...,None])+bg*gone[...,None]
shadow=cv2.GaussianBlur(a*right*(1-collar),(0,0),14)
A=(a*right*(1-collar))[...,None]
L=cv2.GaussianBlur(im,(0,0),1.2); grain=(im-L).mean(2,keepdims=True)
tone=rgb*np.array([1.03,1.0,.93])+3
out=base*(1-A)+(tone+noise(2)[...,None]*2+crack*.45)*A
# thickness of the paint layer: light lip on the paint, shadow on the metal
face=(np.arange(H)[:,None]>380)&(np.arange(H)[:,None]<1070)
lip=np.exp(-((d+2.5)/1.8)**2)*face; sh=np.exp(-np.clip(d-1,0,None)/7)*(d>0)*face
out=out*(1-.55*sh[...,None]*A)+lip[...,None]*26
c=collar[...,None]; near=cv2.GaussianBlur(A[...,0],(0,0),18)[...,None]
out=out*(1-c)+im*(1-.25*near)*c
out=np.clip(out,0,255); Image.fromarray(out.astype(np.uint8)).save('full.png')
# share image: 1200 x 630, face in the centre so that a square crop works too
from PIL import ImageFont
y0,y1,cx=12,1290,1010; h=y1-y0; w=round(h*1200/630); x0=cx-w//2
pad=700; wide=np.pad(out[y0:y1],((0,0),(pad,pad),(0,0)),mode='reflect')[:,x0+pad:x0+pad+w]
u=np.arange(w)[None,:]+x0; k=np.clip(np.minimum(u-0,W-40-u)/330,0,1); wide=wide*(.03+.97*k**1.1)[...,None]
v=np.linspace(0,1,h)[:,None]; wide=wide*(1-.93*np.clip((v-.70)/.24,0,1)**1.1)[...,None]
s=Image.fromarray(np.clip(wide,0,255).astype(np.uint8)).resize((1200,630),Image.LANCZOS)
D=ImageDraw.Draw(s); f=ImageFont.truetype('title.ttf',104); D.text((600,598),'Robothoven',font=f,fill=(241,233,216),anchor='ms')
s.save('share.png'); s.save('share.jpg',quality=88,optimize=True)
