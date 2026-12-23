from learn import *
import csv,os,collections,sys
sys.path.insert(0,'deps')
from pcb import cases
def save(name,cols,rows):
 with open('docs/'+name+'.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(cols);w.writerows(rows)
def audit():
 golden={k:[json.loads(l) for l in Path('golden/'+k+'.jsonl').read_text().splitlines()] for k in ['D01','D02','D03','D04']}
 used={c['path']:c['case_id'] for d in golden.values() for c in d}
 train=set(torch.load('patch.pt',map_location='cpu',weights_only=True)['train'])
 rows=[];seen={}
 def add(k,p,split,lab):
  h=hashlib.sha256(p.read_bytes()).hexdigest();prior=seen.get(h,'')
  if k=='D04':
   x,m=readwav(p);shape=f'PCM 16k × 8ch · {len(x)/16000:g}s'
  else:
   x=cv2.imread(str(p),0);shape='×'.join(map(str,x.shape))
  if prior and split=='test' and str(p) not in used:split='excluded_duplicate'
  seen[h]=str(p)
  rows.append([k,str(p),split,lab,shape,h,prior,used.get(str(p),'')])
 for split in ['trainval','test']:
  for i,(p,t,labels) in enumerate(cases(split)):
   assert all(0<=a<x<=640 and 0<=b<y<=640 and 1<=c<=6 for a,b,x,y,c in labels)
   add('D01',p,('val' if i%8==0 else 'train') if split=='trainval' else split,' '.join(str(b[-1]) for b in labels))
 for p in sorted(Path('raw/screw').glob('*/*/*.png')):
  role=p.parts[-3]
  if role=='train' and str(p) not in train:role='reserve'
  add('D02',p,role,p.parent.name)
 for split in ['train','test']:
  for p in sorted(Path('raw/casting/casting_data/casting_data',split).glob('*/*.jpeg')):add('D03',p,split,p.parent.name)
 for p in sorted(Path('raw/pump').rglob('*.wav')):add('D04',p,('train' if int(p.stem)%3 else 'test') if int(p.stem)<24 else 'reserve',p.parent.name)
 for k,cases_ in golden.items():
  for c in cases_:assert hashlib.sha256(Path(c['path']).read_bytes()).hexdigest()==c['sha256']
  if k!='D01':
   for v,r in json.loads(Path(k+'.json').read_text()).items():
    z=metrics([c['label'] for c in cases_],[c['scores'][v] for c in cases_],r['threshold'])
    assert all(abs(z[key]-r[key])<1e-6 for key in ['TP','FN','FP','TN','F1','AUC']),(k,v)
 print(collections.Counter((r[0],r[2]) for r in rows));print('duplicates',sum(bool(r[6]) for r in rows))
 save('01_逐样本盘点',['数据集','原始路径','原始用途或拆分','标签','规格','SHA256','重复来源','测试编号'],rows)
 save('03_权重登记',['模型版本','字节','SHA256'],[(p.stem,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(Path('.').glob('*.pt'))])
def pcb_eval():
 os.environ['YOLO_AUTOINSTALL']='false'
 from ultralytics import YOLO
 os.environ['YOLO_OFFLINE']='true'
 data=json.loads(Path('runtime/pcb/data.yaml').read_text());data['path']=str(Path('runtime/pcb').resolve())
 Path('runtime/pcb/data.yaml').write_text(json.dumps(data))
 for v in ['pcb_base','pcb_plus','pcb_long']:
  r=YOLO(v+'.pt').val(data=str(Path('runtime/pcb/data.yaml').resolve()),split='test',imgsz=320 if v=='pcb_base' else 640,device='cpu',workers=0,save_json=True,plots=False,project=str(Path('runtime/pcb').resolve()),name='check_'+v,exist_ok=True)
  print(v,r.results_dict)
  Path('docs/check_'+v+'.json').write_text(json.dumps(r.results_dict,indent=2))
if __name__=='__main__':
 audit()
 if '--pcb' in sys.argv:pcb_eval()

