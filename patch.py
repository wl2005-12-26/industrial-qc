from learn import *
from functools import lru_cache
@lru_cache
def backbone():
 from torchvision.models import wide_resnet50_2
 net=wide_resnet50_2(weights=None)
 file=Path('raw/wide_resnet50_2-95faca4d.pth')
 net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
 return nn.Sequential(*list(net.children())[:6]).eval().to(dev)
@torch.no_grad()
def features(ims):
 z=torch.tensor(np.stack([cv2.resize(i,(224,224)) for i in ims]),device=dev,dtype=torch.float32)[:,None]/255
 z=(z-z.new_tensor([.485,.456,.406])[None,:,None,None])/z.new_tensor([.229,.224,.225])[None,:,None,None]
 f=backbone()(z)
 return nn.functional.avg_pool2d(f,3,1,1).permute(0,2,3,1).reshape(len(ims),784,-1)
def maps(x,bank):
 return torch.cat([torch.cdist(u,bank).amin(1) for u in x.flatten(0,1).split(1024)]).view(-1,28,28).cpu().numpy()
def train():
 root=Path('raw/screw')
 tr=sorted((root/'train/good').glob('*.png'));te=sorted((root/'test').glob('*/*.png'))
 print(len(tr),len(te));assert len(tr)>=12 and len(te)>2
 def extract(paths):
  return torch.cat([features([cv2.imread(str(p),0) for p in paths[i:i+8]]) for i in range(0,len(paths),8)])
 val=extract(tr[::5]);x=extract([p for p in tr if p not in tr[::5]]).flatten(0,1)
 test=extract(te);versions={}
 for v,n in [('patch_base',512),('patch',5000)]:
  bank=x[torch.randperm(len(x))[:n]]
  score=lambda z:maps(z,bank).max((1,2))
  t=float(np.quantile(score(val),.95))
  torch.save(dict(bank=bank.cpu(),threshold=t,train=[str(p) for p in tr]),v+'.pt')
  versions[v]=score(test),t
 report('D02',te,[p.parent.name!='good' for p in te],versions)
 f=Path('golden/D02.jsonl')
 f.write_text(f.read_text().replace('"D02-', '"D02v2-').replace('"v1"', '"v2"'))
if __name__=='__main__':train()


