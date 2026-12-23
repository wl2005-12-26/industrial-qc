from pathlib import Path
import numpy as np,torch,cv2,json,hashlib,time,wave
from torch import nn
torch.backends.cudnn.enabled=False
torch.manual_seed(42)
torch.set_num_threads(3)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def network():
 layers=[]
 for a,b in [(1,16),(16,32),(32,64),(64,96)]:
  layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
 return nn.Sequential(*layers,nn.AdaptiveAvgPool2d(3),nn.Flatten(),nn.Linear(864,1))
def gray(img):
 return cv2.resize(img,(128,128),interpolation=cv2.INTER_AREA).astype('float32')/255
def readwav(p):
 import io
 raw=Path(p).read_bytes()
 if raw[20:22]==bytes.fromhex('feff') and raw[44:60]==bytes.fromhex('0100000000001000800000aa00389b71'):
  raw=raw[:20]+bytes([1,0])+raw[22:]
 with wave.open(io.BytesIO(raw)) as w:
  sr=w.getframerate()
  if w.getsampwidth()!=2 or sr<8000:raise ValueError('需要 16 位 PCM WAV，至少 8 kHz')
  x=np.frombuffer(w.readframes(sr*15),'<i2').reshape(-1,w.getnchannels())[:,0].astype('float32')/32768
 if len(x)<sr//4 or x.std()<1e-6:raise ValueError('静音或有效时长不足')
 x=np.interp(np.arange(0,len(x),sr/16000),np.arange(len(x)),x).astype('float32')
 spec=np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(x,512)[::256]*np.hanning(512)))**2
 f=700*(10**(np.linspace(0,np.log10(1+8000/700),66))-1)
 a,b,c=f[:-2,None],f[1:-1,None],f[2:,None]
 freq=np.linspace(0,8000,257)
 mel=np.log(1e-9+np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b)))@spec.T)
 return x,mel.astype('float32')
def metrics(y,s,t=.5):
 y=np.asarray(y,int);s=np.asarray(s);p=s>=t
 tp,fp,fn,tn=[int(((p==i)&(y==j)).sum()) for i,j in [(1,1),(1,0),(0,1),(0,0)]]
 auc=float(((s[y==1,None]>s[y==0])+.5*(s[y==1,None]==s[y==0])).mean()) if len(set(y))==2 else None
 return dict(n=len(y),TP=tp,FP=fp,FN=fn,TN=tn,accuracy=(tp+tn)/len(y),precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),F1=2*tp/max(1,2*tp+fp+fn),AUC=auc,threshold=float(t))
def report(k,paths,y,versions):
 Path('golden').mkdir(exist_ok=True)
 with open('golden/'+k+'.jsonl','w',encoding='utf8') as out:
  for i,p in enumerate(paths):
   print(json.dumps(dict(case_id=k+'-'+str(i),dataset_id=k,version='v1',path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),label=int(y[i]),scores={v:float(s[i]) for v,(s,t) in versions.items()})),file=out)
 res={v:metrics(y,s,t) for v,(s,t) in versions.items()}
 print(res,flush=True);Path(k+'.json').write_text(json.dumps(res,indent=2))
def train():
 root=Path('raw/casting/casting_data/casting_data')
 seen=set()
 def load(split):
  paths=[];xs=[]
  for p in sorted((root/split).glob('*/*.jpeg')):
   h=hashlib.sha256(p.read_bytes()).digest()
   if h in seen:continue
   seen.add(h);paths.append(p);xs.append(gray(cv2.imread(str(p),0)))
  print(split,len(paths),flush=True)
  return paths,torch.tensor(np.stack(xs)[:,None],device=dev),torch.tensor([int('def_front' in str(p)) for p in paths],device=dev,dtype=torch.float32)
 _,x,y=load('train')
 ids=torch.randperm(len(x),device=dev);val,tr=ids[:600],ids[600:]
 model=network().to(dev);opt=torch.optim.AdamW(model.parameters(),lr=.002)
 best=1e6
 loss=nn.BCEWithLogitsLoss()
 @torch.no_grad()
 def pred(x):
  model.eval();return torch.cat([model(z).flatten() for z in x.split(64)])
 for epoch in range(16):
  model.train()
  for ix in tr[torch.randperm(len(tr))].split(64):
   z=x[ix]
   if epoch:z=torch.rot90(z,epoch%4,(2,3)) if torch.rand(1).item()<.5 else z.flip(3)
   opt.zero_grad();l=loss(model(z).flatten(),y[ix]);l.backward();opt.step()
  lv=loss(pred(x[val]),y[val]).item()
  print(epoch,lv,flush=True)
  if epoch==0:torch.save(model.state_dict(),'base.pt')
  elif lv<best:best=lv;torch.save(model.state_dict(),'cast.pt')
 paths,xt,yt=load('test');versions={}
 for name in ['base','cast']:
  model.load_state_dict(torch.load(name+'.pt',weights_only=True,map_location=dev))
  versions[name]=(pred(xt).sigmoid().cpu().numpy(),.5)
 report('D03',paths,yt.cpu().numpy(),versions)
if __name__=='__main__':train()


