import sys,os
sys.path.insert(0,'deps')
from fastapi import FastAPI,HTTPException,Request
from fastapi.responses import FileResponse,PlainTextResponse
from pydantic import BaseModel,Field
from typing import Literal
import sqlite3,uuid,base64,threading,datetime,shutil
from engine import *
from diagnosis import validate,describe,Report
import pcb
app=FastAPI(title='工序 · 工业产品质检',version='1.0')
Path('docs').mkdir(exist_ok=True)
root=Path('runtime/events');root.mkdir(parents=True,exist_ok=True)
lock=threading.RLock()
db=sqlite3.connect('runtime/qc.db',check_same_thread=False)
db.execute('create table if not exists events(id text primary key, body text)')
db.execute('create table if not exists reviews(id text, body text)')
def save(r):
 with lock,db:db.execute('insert or replace into events values (?,?)',(r['inspection_id'],json.dumps(r,ensure_ascii=False)))
def history():
 with lock:return [json.loads(x[0]) for x in db.execute('select body from events order by rowid desc limit 500')]
def golden():
 cases={}
 for f in Path('golden').glob('*.jsonl'):
  for l in f.read_text(encoding='utf8').splitlines():
   a=json.loads(l);a['path']=a['path'].replace(chr(92),'/');cases[a['case_id']]=a
 return cases
def catalog():
 d=golden()
 return {k:v for k,v in d.items() if Path(v['path']).is_file()}
class Task(BaseModel):
 product:str=Field(min_length=1,max_length=64)
 batch:str=Field(min_length=1,max_length=64)
 mode:Literal['D01','D02','D03','D04','M','F']
 version:Literal['base','plus','long','aligned','robust']='plus'
 cases:list[str]=[]
 image:str=''
 audio:str=''
 calibrated:bool=False
 mm:float=.1
 target:float=50
 tol:float=.1
 conf:float=.25
class Review(BaseModel):
 verdict:Literal['OK','NG','REWORK']
 note:str=Field(min_length=2,max_length=500)
 operator:str=Field(min_length=1,max_length=50)
def now():return datetime.datetime.now().isoformat(timespec='seconds')
@app.middleware('http')
async def guard(request:Request,call_next):
 if request.method=='POST':
  if not request.headers.get('content-type','').startswith('application/json'):return PlainTextResponse('JSON only',415)
  if int(request.headers.get('content-length',0))>36000000:return PlainTextResponse('too large',413)
 return await call_next(request)
@app.get('/')
def home():return FileResponse('index.html')
@app.get('/ui.js')
def ui():return FileResponse('ui.js',media_type='application/javascript')
@app.get('/vue.js')
def vue():return FileResponse('vue.js')
@app.get('/health')
def health():return dict(status='ok',device=dev)
@app.get('/api/state')
def state():
 reports={p.stem:json.loads(p.read_text()) for p in Path('.').glob('*.json') if p.stem.startswith(('D0','pcb_','fusion','noise'))}
 return dict(events=history(),cases=list(catalog().values()),reports=reports,device=dev,models=[p.stem for p in Path('.').glob('*.pt')])
@app.get('/file/{id}/{f}')
def evidence(id:str,f:str):
 import re
 if not re.fullmatch('[a-f0-9]{12}',id) or not re.fullmatch('D0[1-4]|M',f.split('.')[0]) or f not in [f.split('.')[0]+s for s in ('.jpg','.wav','.png','.jpeg')]:raise HTTPException(404)
 p=root/id/f
 if not p.is_file():raise HTTPException(404)
 return FileResponse(p)
@app.post('/api/inspect')
def inspect(a:Task):
 start=time.perf_counter();id=uuid.uuid4().hex[:12];folder=root/id;folder.mkdir()
 try:
  parts=[];cs=catalog()
  if a.version=='robust' and a.mode not in ['D04','F']:raise ValueError('抗噪版仅用于声音或融合')
  if a.version=='aligned' and a.mode!='D02':raise ValueError('对齐版仅用于螺丝')
  if a.version=='long' and a.mode not in ['D01','D02','D03']:raise ValueError('此任务无该版本')
  for i,k in enumerate(['D03','D04'] if a.mode=='F' else [a.mode]):
   audio=k=='D04';src=folder/(k+('.wav' if audio else '.png'))
   raw=a.audio if audio else a.image
   if raw:
    b=base64.b64decode(raw,validate=True)
    if not audio and not b.startswith((b'\xff\xd8',b'\x89PNG')):raise ValueError('请使用 JPEG / PNG')
    src.write_bytes(b);case=None
   else:
    if i>=len(a.cases) or a.cases[i] not in cs:raise ValueError('请先选择样本或上传文件')
    case=cs[a.cases[i]]
    if case['dataset_id']!=k:raise ValueError('样本与任务不匹配')
    shutil.copyfile(case['path'],src)
   if not audio and src.read_bytes()[:2]==bytes.fromhex('ffd8'):
    src=src.rename(src.with_suffix('.jpeg'))
   digest=hashlib.sha256(src.read_bytes()).hexdigest()
   if case and digest!=case['sha256']:raise ValueError('测试文件校验失败')
   with lock:r=infer(src,k,a.version,folder/(k+'.jpg'),a.model_dump())
   r.update(case_id=case['case_id'] if case else None,sha256=digest,original=src.name,visual=k+'.jpg')
   r['model_sha256']=hashlib.sha256(Path(r['model']+'.pt').read_bytes()).hexdigest() if k!='M' else None
   parts.append(r)
  result=dict(policy=policy,inspection_id=id,created=now(),data_source='synthetic' if a.mode=='F' else ('upload' if a.audio or a.image else 'public'),parts=parts,params=a.model_dump(exclude={'image','audio'}),**diagnose(parts,a.mode=='F'))
  validate(result)
  if a.mode=='F':result['fusion_result']['weighted_score']=policy['visual_weight']*parts[0]['score']+policy['audio_weight']*parts[1]['score']
  result['ms']=round(1000*(time.perf_counter()-start),1)
  save(result);return result
 except Exception as e:
  shutil.rmtree(folder,ignore_errors=True)
  if isinstance(e,FileNotFoundError):raise HTTPException(422,'缺少权重或数据，请按照 README 配置任务，或先体验尺寸估测')
  raise HTTPException(422,str(e)[:180])
@app.post('/api/review/{id}')
def review(id:str,a:Review):
 with lock,db:
  row=db.execute('select body from events where id=?',(id,)).fetchone()
  if not row:raise HTTPException(404)
  r=json.loads(row[0]);v=dict(time=now(),**a.model_dump());r.setdefault('reviews',[]).append(v)
  db.execute('insert into reviews values (?,?)',(id,json.dumps(v)));save(r);return r
@app.post('/api/describe/{id}')
def caption(id:str):
 with lock:
  row=db.execute('select body from events where id=?',(id,)).fetchone()
  if not row:raise HTTPException(404)
  r=json.loads(row[0])
  p=next((p for p in r['parts'] if p['dataset']!='D04'),None)
  if not p:raise HTTPException(422,'需要图像')
  if not Path('raw/SmolVLM/model.safetensors').is_file():raise HTTPException(503,'本地视觉语言模型权重未就绪，保留原始证据与规则结论')
  try:caption=describe(root/id/p['original'])
  except Exception:raise HTTPException(503,'描述模型不可用，需人工确认')
  expected={'D03':('impeller','casting','rotor'),'D01':('circuit','pcb'),'D02':('screw','bolt')}.get(p['dataset'],())
  matches=any(term in caption.lower() for term in expected)
  r['caption']={'model':'SmolVLM-256M','text':caption if matches else '物体类别与检测任务无法相互印证，已隐藏推测描述。','source':p['sha256'],'status':'未核实 · 不参与判定' if matches else '证据不足 · 请人工核对原图','consistent':matches}
  if not matches:
   r['review_required']=True
   r['quality_level']='REVIEW'
   r['reason']='辅助描述与任务无法相互印证，原始检测分数保留'
   r['fusion_result'].update(decision='REVIEW',reason=r['reason'])
   r['inspection_summary']='REVIEW · '+r['reason']
   r['handling_suggestion']='人工核对原图及工件类别。'+r['handling_suggestion']
  Report.model_validate(r)
  save(r);return r
@app.get('/metrics',response_class=PlainTextResponse)
def metrics_page():
 h=history()
 latency=sorted(x['ms'] for x in h)
 extra='qc_recent_p95_ms '+str(latency[int(.95*(len(h)-1))] if h else 0)+'\n'
 extra+='qc_gpu_allocated_bytes '+str(torch.cuda.memory_allocated() if torch.cuda.is_available() else 0)+'\n'
 for k in ['OK','NG','REVIEW']:
  extra+='qc_recent_decisions{level="'+k+'"} '+str(sum(x['quality_level']==k for x in h))+'\n'
 return extra+'qc_recent_events '+str(len(h))+'\nqc_pending '+str(sum(x['review_required'] and not x.get('reviews') for x in h))+'\n'
if __name__=='__main__':
 import uvicorn
 uvicorn.run(app,host=os.getenv('QC_HOST','127.0.0.1'),port=int(os.getenv('QC_PORT','8765')))









