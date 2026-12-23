from learn import *
def clips(m):
 m=np.stack([cv2.resize(a,(96,64)) for a in np.array_split(m,5,axis=1)])
 return torch.tensor((m-m.mean((1,2),keepdims=True))/(m.std((1,2),keepdims=True)+1e-5))[:,None]
def audio_net():
 return nn.Sequential(nn.Conv2d(1,16,5,padding=2),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((12,1)),nn.Flatten(),nn.Linear(384,1))
def fit():
 paths=sorted(p for p in Path('raw/pump').rglob('*.wav') if int(p.stem)<24)
 assert len({hashlib.sha256(p.read_bytes()).digest() for p in paths})==len(paths)
 data={p:clips(readwav(p)[1]) for p in paths}
 tr=[p for p in paths if int(p.stem)%3];te=[p for p in paths if p not in tr]
 def label(p):return int(p.parent.name=='abnormal')
 x=torch.cat([data[p] for p in tr]);y=torch.tensor([label(p) for p in tr],dtype=torch.float32).repeat_interleave(5)
 print(len(tr),len(te),sum(map(label,tr)),sum(map(label,te)))
 versions={}
 for v in ['audio_base','audio']:
  torch.manual_seed(42);net=audio_net();opt=torch.optim.Adam(net.parameters(),lr=.003)
  for epoch in range(35):
   for i in torch.randperm(len(y)).split(24):
    z=x[i].clone()
    if v=='audio':
     z+=torch.randn_like(z)*.12
     a=np.random.default_rng(epoch).integers(0,80);z[:,:,:,a:a+10]=0
    loss=nn.functional.binary_cross_entropy_with_logits(net(z).flatten(),y[i],pos_weight=(1-y).sum()/y.sum())
    opt.zero_grad();loss.backward();opt.step()
  torch.save(net.state_dict(),v+'.pt')
  with torch.no_grad():versions[v]=(np.array([net(data[p]).sigmoid().mean().item() for p in te]),.5)
 report('D04',te,[label(p) for p in te],versions)
if __name__=='__main__':fit()

