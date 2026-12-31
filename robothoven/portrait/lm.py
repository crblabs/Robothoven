import cv2, numpy as np, mediapipe as mp, json
i=cv2.imread('stieler.jpg'); H,W=i.shape[:2]; print(W,H)
x0,y0,s=500,60,1200; c=i[y0:y0+s,x0:x0+s]
m=mp.solutions.face_mesh.FaceMesh(static_image_mode=True,refine_landmarks=True,min_detection_confidence=.2)
r=m.process(cv2.cvtColor(c,cv2.COLOR_BGR2RGB)); L=r.multi_face_landmarks[0].landmark
P=np.array([[l.x*s+x0,l.y*s+y0,l.z*s] for l in L]); np.save('lm.npy',P)
v=c.copy()
for a,b in mp.solutions.face_mesh.FACEMESH_TESSELATION: cv2.line(v,tuple((P[a,:2]-[x0,y0]).astype(int)),tuple((P[b,:2]-[x0,y0]).astype(int)),(0,255,0),1)
cv2.imwrite('v.png',cv2.resize(v,(800,800)))
