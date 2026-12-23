from learn import *
from torchvision.models import resnet18
def resnet():
 m=resnet18(num_classes=1);m.conv1=nn.Conv2d(1,64,7,2,3,bias=False);return m
if __name__=='__main__':
 torch.backends.cudnn.enabled=True
 import os
 if os.name=='nt':dll=os.add_dll_directory(str(Path(os.sys.executable).parent/'Library/bin'))
 paths=sorted(Path('raw/casting/casting_data/casting_data/train').glob('*/*.jpeg'))
 te=[json.loads(s) for s in Path('golden/D03.jsonl').read_text().splitlines()]
 def load(ps):
  return torch.tensor(np.stack([gray(cv2.imread(str(p),0)) for p in ps])[:,None],device=dev)
 x=load(paths);y=torch.tensor([int('def_front' in str(p)) for p in paths],device=dev,dtype=torch.float32)
 ids=torch.randperm(len(x),device=dev);val,tr=ids[:600],ids[600:]
 m=resnet().to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.0005)
 loss=nn.BCEWithLogitsLoss();best=1e9
 @torch.no_grad()
 def pred(z):
  m.eval();return torch.cat([m(a).flatten() for a in z.split(48)])
 for epoch in range(6):
  m.train()
  for ix in tr[torch.randperm(len(tr))].split(48):
   opt.zero_grad();l=loss(m(x[ix]).flatten(),y[ix]);l.backward();opt.step()
  v=loss(pred(x[val]),y[val]).item()
  print(epoch,v)
  if v<best:torch.save(m.state_dict(),'resnet.pt');best=v
 m.load_state_dict(torch.load('resnet.pt',weights_only=True))
 scores=pred(load([c['path'] for c in te])).sigmoid().cpu().numpy()
 result=metrics([c['label'] for c in te],scores);print(result)
 for c,s in zip(te,scores):c['scores']['resnet']=float(s)
 Path('golden/D03.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in te))
 d=json.loads(Path('D03.json').read_text());d['resnet']=result;Path('D03.json').write_text(json.dumps(d,indent=2))
