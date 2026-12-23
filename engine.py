from audio_model import *
from functools import lru_cache
import os
os.environ['YOLO_OFFLINE']='true'
@lru_cache
def model(name):
 if name.startswith('pcb'):
  from ultralytics import YOLO
  return YOLO(name+'.pt')
 state=torch.load(name+'.pt',map_location='cpu',weights_only=True)
 if name.startswith('patch') or name in ('multi','aligned'):return state
 if name=='resnet':
  from resnet import resnet
  m=resnet();m.load_state_dict(state);return m.eval()
 m=audio_net() if name.startswith('audio') else network()
 m.load_state_dict(state);return m.eval()
def heat(img,h):
 x=cv2.resize(cv2.normalize(h,None,0,255,cv2.NORM_MINMAX).astype('uint8'),img.shape[1::-1])
 return cv2.addWeighted(img,.55,cv2.applyColorMap(x,cv2.COLORMAP_TURBO),.45,0)
policy=json.loads(Path('policy.json').read_text(encoding='utf-8-sig'))
assert abs(policy['visual_weight']+policy['audio_weight']-1)<1e-8 and min(policy['visual_weight'],policy['audio_weight'])>0
def infer(p,k,version,out,opts):
 name={'D01':['pcb_base','pcb_plus'],'D02':['patch_base','patch'],'D03':['base','cast'],'D04':['audio_base','audio'],'M':['scale','scale']}[k][int(version=='plus')]
 if version=='robust' and k=='D04':name='audio_robust'
 if version=='aligned':name='aligned'
 if version=='long':name={'D01':'pcb_long','D02':'multi','D03':'resnet'}[k]
 extra={};t=policy['classification_threshold']
 if k!='D04':
  img=cv2.imdecode(np.frombuffer(p.read_bytes(),dtype=np.uint8),1)
  if img is None or img.size>36000000:raise ValueError('图像无法读取或过大')
  g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
 if k=='D03':
  net=model(name);x=torch.tensor(gray(g))[None,None]
  if name=='resnet':
   f=nn.Sequential(*list(net.children())[:-2])(x);y=net.fc(net.avgpool(f).flatten(1))
  else:f=net[:15](x);y=net[15:](f)
  grad=torch.autograd.grad(y,f)[0].mean((2,3),keepdim=True)
  img=heat(img,(grad*f).sum(1).relu().detach().numpy()[0]);s=y.sigmoid().item()
  extra['evidence']='Grad-CAM 关注区域，仅解释缺陷分数'
 elif k=='D04':
  x,m=readwav(p);z=model(name)(clips(m)).sigmoid().detach().flatten().numpy();s=float(z.mean())
  h=cv2.resize(cv2.normalize(m[::-1],None,0,255,cv2.NORM_MINMAX).astype('uint8'),(800,260))
  img=np.vstack([np.full((140,800,3),24,np.uint8),cv2.applyColorMap(h,cv2.COLORMAP_INFERNO)])
  for i,a in enumerate(np.array_split(x,800)):
   cv2.line(img,(i,int(70-64*a.max()/abs(x).max())),(i,int(70-64*a.min()/abs(x).max())),(245,205,80))
  dt=len(x)/80000
  extra.update(evidence='波形 / Log-Mel · 第一声道 16 kHz',segments=[round(float(v),4) for v in z],peak_seconds=[round(dt*int(z.argmax()),2),round(dt*(int(z.argmax())+1),2)])
 elif k=='D02':
  from patch import features,maps
  state=model(name);t=state['threshold']
  if name=='aligned':
   from aligned import amap,desc,align
   a=amap(desc([g]),state['bank'].float().to(dev))[0]
   img=cv2.cvtColor(align(g),cv2.COLOR_GRAY2BGR)
  elif name=='multi':
   from patch_multi import extract,proj,scan
   a=scan(proj(extract([g]),state['P'].to(dev)),state['bank'].to(dev))[0]
  else:a=maps(features([g]),state['bank'].to(dev))[0]
  s=float(a.max());img=heat(img,a);extra['evidence']='正常特征近邻距离热图，非缺陷标注'
 elif k=='D01':
  t=float(opts.get('conf',.25))
  if not .01<=t<=.99:raise ValueError('阈值超出范围')
  r=model(name).predict(img,conf=t,imgsz=640 if version!='base' else 320,verbose=False,device='cpu')[0]
  img=r.plot();extra['boxes']=r.summary();s=max(r.boxes.conf.tolist(),default=0.)
  extra['evidence']='YOLO 检出框 · 无框仍须复核'
 elif k=='M':
  mm,target,t=[float(opts[a]) for a in ('mm','target','tol')]
  if not all(np.isfinite(a) and a>0 for a in [mm,target,t]):raise ValueError('标定和公差需为正数')
  mask=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1]
  if mask.mean()>127:mask=255-mask
  c=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],key=cv2.contourArea)
  x,y,w,h=cv2.boundingRect(c);cv2.rectangle(img,(x,y),(x+w-1,y+h-1),(0,200,255),2)
  s=abs(w*mm-target);extra.update(width_px=w,width_mm=w*mm,evidence='水平外接宽度 · 手动比例估算，必须复测')
  if opts.get('calibrated'):
   from metrology import measure
   cfg=Path('runtime/calibration.json')
   if not cfg.exists():raise ValueError('尚无真实标定数据，请先使用 metrology.py 完成标定')
   img,width=measure(cv2.imdecode(np.frombuffer(p.read_bytes(),dtype=np.uint8),1),json.loads(cfg.read_text()))
   s=abs(width-target);extra=dict(width_mm=width,calibration=hashlib.sha256(cfg.read_bytes()).hexdigest(),evidence='平面矫正与亚像素边缘测宽，仍需复测')
 if not np.isfinite(s):raise ValueError('分数无效')
 cv2.imwrite(str(out),img)
 uncertain=k=='M' or (k=='D01' and s<t) or abs(s-t)<policy['review_margin_ratio']*t
 return dict(dataset=k,model=name,score=s,threshold=t,result='REVIEW' if uncertain else ('NG' if s>=t else 'OK'),confidence=None if k not in ['D03','D04'] else max(s,1-s),**extra)
def fuse(parts,paired=False):
 states=[p['result'] for p in parts]
 if any(p['dataset']=='M' and p['score']>p['threshold'] for p in parts):return 'REVIEW','估测尺寸超差，隔离并使用量具确认'
 if 'REVIEW' in states:return 'REVIEW','证据不足或分数接近阈值'
 if len(set(states))>1:return 'REVIEW','视觉与声音冲突，保留两路证据'
 if paired and len(parts)!=2:return 'REVIEW','缺少检测分支'
 if paired:
  score=sum(policy['audio_weight' if p['dataset']=='D04' else 'visual_weight']*p['score'] for p in parts)
  decision='NG' if score>=policy['fusion_threshold'] else 'OK'
  if decision!=states[0]:return 'REVIEW','融合阈值与分支判定不一致'
  return decision,'双路一致，综合分数 %.4f'%score
 return states[0],'单项检测'
KB={'D01':'核对原始模板与焊盘位置，复查线路连通性。','D02':'检查热区对应螺纹和头部，排除反光及姿态变化。','D03':'在固定光源下复拍叶轮，核对边缘及表面。','D04':'回放峰值时段，对比同转速背景噪声后复录。','M':'检查装夹、比例及标准件，使用校准量具复测。'}
def diagnose(parts,paired):
 q,reason=fuse(parts,paired)
 return dict(quality_level=q,review_required=q=='REVIEW',reason=reason,evidence_sources=[p['model'] for p in parts],guidance=[{'source':'教学复核规程 v1 / '+p['dataset'],'text':KB[p['dataset']]} for p in parts],engine='本地规则检索 · 无确定性故障归因')





