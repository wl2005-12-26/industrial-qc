from patch import *
def align(g):
 mask=cv2.threshold(g,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)[1]
 c=max(cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
 pts=c[:,0].astype(float)
 u=np.linalg.eigh(np.cov(pts.T))[1][:,-1];v=np.array([-u[1],u[0]])
 a,b=pts@u,pts@v
 if np.ptp(b[a<np.percentile(a,20)])>np.ptp(b[a>np.percentile(a,80)]):u,v,a,b=-u,-v,-a,-b
 center=u*((a.max()+a.min())/2)+v*((b.max()+b.min())/2)
 M=np.array([u,v])*448/(a.max()-a.min())
 return cv2.warpAffine(g,np.column_stack([M,[256,96]-M@center]),(512,192),borderMode=cv2.BORDER_REPLICATE)
@torch.no_grad()
def desc(ims):
 z=torch.tensor(np.stack([align(i) for i in ims]),device=dev,dtype=torch.float32)[:,None]/255
 z=(z-z.new_tensor([.485,.456,.406])[None,:,None,None])/z.new_tensor([.229,.224,.225])[None,:,None,None]
 f=backbone()(z)
 return nn.functional.normalize(nn.functional.avg_pool2d(f,3,1,1)).permute(0,2,3,1)
def amap(x,bank):
 x=x.permute(1,2,0,3).reshape(1536,len(x),-1)
 a=torch.bmm(x,bank).amax(-1).T.reshape(-1,24,64)
 return (1-a).cpu().numpy()
if __name__=='__main__':
 tr=[Path(s) for s in torch.load('patch.pt',map_location='cpu',weights_only=True)['train']]
 te=[json.loads(l) for l in Path('golden/D02.jsonl').read_text().splitlines()]
 def batch(paths):
  for i in range(0,len(paths),8):yield desc([cv2.imread(str(p),0) for p in paths[i:i+8]])
 bank=torch.cat(list(batch([p for p in tr if p not in tr[::5]][::3]))).reshape(-1,1536,512).permute(1,2,0).contiguous()
 def scores(ps):return np.concatenate([amap(x,bank).max((1,2)) for x in batch(ps)])
 bank=bank.half().float()
 t=float(np.quantile(scores(tr[::5]),.95))
 torch.save(dict(bank=bank.half().cpu(),threshold=t),'aligned.pt')
 s=scores([c['path'] for c in te])
 for c,v in zip(te,s):c['scores']['aligned']=float(v)
 Path('golden/D02.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in te))
 d=json.loads(Path('D02.json').read_text());d['aligned']=metrics([c['label'] for c in te],s,t);print(d['aligned']);Path('D02.json').write_text(json.dumps(d,indent=2))

