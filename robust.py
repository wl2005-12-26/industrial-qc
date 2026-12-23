from audio_model import *
import io
def noisy(x,db,rng):
 a=x+rng.normal(0,x.std()*10**(-db/20),len(x));b=io.BytesIO()
 with wave.open(b,'wb') as w:
  w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(np.clip(a*32768,-32768,32767).astype('<i2').tobytes())
 p=Path('runtime/aug.wav');p.write_bytes(b.getvalue());return clips(readwav(p)[1])
if __name__=='__main__':
 paths=sorted(p for p in Path('raw/pump').rglob('*.wav') if int(p.stem)<24 and int(p.stem)%3)
 rng=np.random.default_rng(17);features=[];labels=[]
 for p in paths:
  x,m=readwav(p);features.extend([clips(m)]+[noisy(x,d,rng) for d in [-3,3,9,15]])
  labels.extend([int(p.parent.name=='abnormal')]*25)
 x=torch.cat(features);y=torch.tensor(labels,dtype=torch.float32)
 torch.manual_seed(42);net=audio_net();opt=torch.optim.Adam(net.parameters(),lr=.003)
 for epoch in range(26):
  for i in torch.randperm(len(y)).split(48):
   loss=nn.functional.binary_cross_entropy_with_logits(net(x[i]).flatten(),y[i],pos_weight=(1-y).sum()/y.sum())
   opt.zero_grad();loss.backward();opt.step()
 torch.save(net.state_dict(),'audio_robust.pt')
 te=[json.loads(l) for l in Path('golden/D04.jsonl').read_text().splitlines()]
 for c in te:c['scores']['audio_robust']=net(clips(readwav(c['path'])[1])).sigmoid().mean().item()
 Path('golden/D04.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in te))
 d=json.loads(Path('D04.json').read_text());d['audio_robust']=metrics([c['label'] for c in te],[c['scores']['audio_robust'] for c in te]);print(d['audio_robust']);Path('D04.json').write_text(json.dumps(d,indent=2))
