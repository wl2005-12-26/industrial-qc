from patch import *
@lru_cache
def multi():
 from torchvision.models import wide_resnet50_2
 net=wide_resnet50_2(weights=None)
 net.load_state_dict(torch.load(Path('raw/wide_resnet50_2-95faca4d.pth'),map_location='cpu',weights_only=True))
 return nn.Sequential(*list(net.children())[:6]).eval().to(dev),net.layer3.eval().to(dev)
@torch.no_grad()
def extract(ims):
 a,b=multi()
 z=torch.tensor(np.stack([cv2.resize(i,(384,384),interpolation=cv2.INTER_AREA) for i in ims]),device=dev,dtype=torch.float32)[:,None]/255
 z=(z-z.new_tensor([.485,.456,.406])[None,:,None,None])/z.new_tensor([.229,.224,.225])[None,:,None,None]
 l=a(z);h=b(l)
 z=torch.cat([nn.functional.normalize(nn.functional.avg_pool2d(l,3,1,1)),nn.functional.interpolate(nn.functional.normalize(nn.functional.avg_pool2d(h,3,1,1)),scale_factor=2,mode='bilinear')],1)
 return z[:,:,3:-3,3:-3].permute(0,2,3,1).reshape(len(ims),-1,1536)
def scan(x,bank):
 dist=torch.cat([(2-2*(u@bank.T)).clamp_min(0).sqrt().amin(1) for u in x.flatten(0,1).split(512)])
 return nn.functional.avg_pool2d(dist.view(-1,1,42,42),3,1,1)[:,0].cpu().numpy()
def proj(x,P):return nn.functional.normalize(x@P)
if __name__=='__main__':
 torch.backends.cuda.matmul.allow_tf32=True
 tr=[Path(s) for s in torch.load('patch.pt',map_location='cpu',weights_only=True)['train']]
 test=[json.loads(l) for l in Path('golden/D02.jsonl').read_text().splitlines()]
 P=torch.randn((1536,160),device=dev)
 def batch(ps):
  for i in range(0,len(ps),5):yield proj(extract([cv2.imread(str(p),0) for p in ps[i:i+5]]),P)
 bank=torch.cat([x.flatten(0,1)[torch.randperm(x.numel()//160)[:360]] for x in batch([p for p in tr if p not in tr[::5]])])
 print(bank.shape)
 def scores(ps):return np.concatenate([scan(x,bank).max((1,2)) for x in batch(ps)])
 t=float(np.quantile(scores(tr[::5]),.95))
 torch.save(dict(bank=bank.cpu(),P=P.cpu(),threshold=t),'multi.pt')
 s=scores([c['path'] for c in test])
 for c,v in zip(test,s):c['scores']['multi']=float(v)
 Path('golden/D02.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in test))
 d=json.loads(Path('D02.json').read_text());d['multi']=metrics([c['label'] for c in test],s,t);print(d['multi']);Path('D02.json').write_text(json.dumps(d,indent=2))

