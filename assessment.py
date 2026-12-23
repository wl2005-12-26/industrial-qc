from learn import *
from engine import model,clips,fuse
import csv,io,random
def cases(k):
 return [json.loads(l) for l in Path('golden/'+k+'.jsonl').read_text().splitlines()]
def table(name,head,rows):
 with open('docs/'+name+'.csv','w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(head);w.writerows(rows)
Path('docs').mkdir(exist_ok=True)
data=cases('D04');vision=cases('D03')
y=[c['label'] for c in data]
noise={}
for db in [20,10,0]:
 rng=np.random.default_rng(42)
 z=[]
 for c in data:
  x,_=readwav(c['path']);a=x+rng.normal(0,x.std()*10**(-db/20),len(x))
  b=io.BytesIO()
  with wave.open(b,'wb') as w:
   w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(np.clip(a*32768,-32768,32767).astype('<i2').tobytes())
  p=Path('runtime')/'noise.wav';p.write_bytes(b.getvalue());z.append(clips(readwav(p)[1]))
 noise[str(db)]={v:metrics(y,[model(v)(q).sigmoid().mean().item() for q in z]) for v in ['audio_base','audio','audio_robust']}
Path('noise.json').write_text(json.dumps(noise,indent=2))
pairs=[]
def part(k,s):
 return dict(dataset=k,score=s,result='REVIEW' if abs(s-.5)<.1 else ('NG' if s>=.5 else 'OK'))
for i,a in enumerate(data):
 for j in [0,1]:
  v=[c for c in vision if c['label']==j][i]
  sv,sa=v['scores']['cast'],a['scores']['audio'];r,reason=fuse([part('D03',sv),part('D04',sa)],True)
  pairs.append(dict(pairing_type='synthetic',visual=v['case_id'],audio=a['case_id'],truth=max(j,a['label']),visual_score=sv,audio_score=sa,decision=r,reason=reason))
Path('golden/pairs.ndjson').write_text(''.join(json.dumps(p)+'\n' for p in pairs))
out={k:metrics([p['truth'] for p in pairs],[p[k] for p in pairs]) for k in ['visual_score','audio_score']}
out['pairing_type']='synthetic';out['counts']={k:sum(p['decision']==k for p in pairs) for k in ['OK','NG','REVIEW']}
out['wrong_auto']=sum(p['decision']!='REVIEW' and int(p['decision']=='NG')!=p['truth'] for p in pairs)
Path('fusion.json').write_text(json.dumps(out,indent=2))
rows=[]
for k,v in [('D03','cast'),('D02','aligned'),('D04','audio')]:
 t=json.loads(Path(k+'.json').read_text())[v]['threshold']
 for c in cases(k):
  s=c['scores'][v]
  if int(s>=t)!=c['label']:
   cause='阈值附近的边界样本' if abs(s-t)<t*.2 else ('正常特征近邻距离未分离' if k=='D02' else '模型高分错判' if s>=t else '模型低分漏检')
   rows.append([c['case_id'],c['path'],v,s,t,'NG' if c['label'] else 'OK','未人工复核','漏检' if c['label'] else '误报',cause,'复核标注与热图，验证集检查阈值和光照增强' if k=='D03' else '核对异常区域及特征分辨率，按类别评估召回'])
table('05_误判明细',['编号','原始证据','版本','分数','阈值','数据集真值','人工结论','类型','直接表现（非根因）','后续验证'],rows)
print(out,noise)




