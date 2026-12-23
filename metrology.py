"""Planar checkerboard calibration. One fixed camera and one working plane only."""
import numpy as np,cv2,json
from pathlib import Path
def calibrate(directory,nx,ny,mm):
 assert mm>0 and nx>2 and ny>2
 obj=np.zeros((nx*ny,3),np.float32);obj[:,:2]=np.mgrid[:nx,:ny].T.reshape(-1,2)*mm
 def corners(p):
  g=cv2.imread(str(p),0)
  if g is None:raise ValueError(str(p))
  ok,c=cv2.findChessboardCornersSB(g,(nx,ny))
  if not ok:raise ValueError('棋盘内角点识别失败 '+str(p))
  return g.shape[::-1],c
 pairs=[corners(p) for p in sorted(Path(directory).glob('pose*.png'))]
 size,c=corners(Path(directory)/'plane.png')
 if len(pairs)<10 or any(s!=size for s,_ in pairs):raise ValueError('需要至少十幅同分辨率不同姿态标定图和一幅工作平面图')
 rms,K,D,_,_=cv2.calibrateCamera([obj]*len(pairs),[p[1] for p in pairs],size,None,None)
 src=cv2.undistortPoints(c,K,D,P=K)
 H,_=cv2.findHomography(src,obj[:,:2])
 result=dict(size=size,K=K.tolist(),D=D.tolist(),H=H.tolist(),rms_px=rms,grid_mm=mm,poses=len(pairs))
 Path('runtime/calibration.json').write_text(json.dumps(result,indent=2))
 return result
def measure(img,cfg):
 if list(img.shape[1::-1])!=cfg['size']:raise ValueError('图片分辨率与标定不符')
 K,D,H=[np.array(cfg[k],float) for k in ['K','D','H']]
 img=cv2.undistort(img,K,D)
 g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY);g=cv2.GaussianBlur(g,(5,5),1)
 t,m=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
 if m.mean()>127:m=255-m
 n,labels,stats,_=cv2.connectedComponentsWithStats(m)
 if n<2:raise ValueError('未找到测量轮廓')
 i=1+np.argmax(stats[1:,4]);x,y,w,h,_=stats[i]
 if x<2 or y<2 or x+w>=g.shape[1]-1 or y+h>=g.shape[0]-1:raise ValueError('物体与边界相交')
 spans=[];pts=[]
 for row in range(y+h//3,y+2*h//3):
  j=np.where(labels[row]==i)[0]
  if len(j)<2:continue
  def edge(u,v):
   a,b=float(g[row,u]),float(g[row,v]);return u+float(np.clip((t-a)/(b-a),0,1))*(v-u) if b!=a else u+.5
  line=np.float32([[[edge(j[0]-1,j[0]),row],[edge(j[-1],j[-1]+1),row]]])
  q=cv2.perspectiveTransform(line,H)[0];spans.append(np.linalg.norm(q[0]-q[1]));pts.append(line[0].astype(int))
 if not spans:raise ValueError('缺少可用扫描线')
 a,b=pts[len(pts)//2];cv2.line(img,tuple(a),tuple(b),(0,220,255),2)
 return img,float(np.median(spans))
if __name__=='__main__':
 import sys
 print(calibrate(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])))
