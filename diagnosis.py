from pathlib import Path
import sys,os,json,math,re,collections,functools
sys.path[:0]=['vldeps','deps']
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_HOME']=str(Path('runtime/hf').resolve())
os.environ['TOKENIZERS_PARALLELISM']='false'
from pydantic import BaseModel
from typing import Literal
class Report(BaseModel):
 inspection_id:str
 product_info:dict
 inspection_summary:str
 quality_level:Literal['OK','NG','REVIEW']
 visual_findings:list
 measurement_findings:list
 audio_findings:list
 fusion_result:dict
 possible_causes:list
 evidence_sources:list
 confidence_score:float|None
 handling_suggestion:str
 review_required:bool
def tokens(s):
 return collections.Counter(re.findall(r'[A-Z0-9]+|[一-鿿]',s))
def retrieve(q):
 rows=Path('review-guide.md').read_text(encoding='utf-8-sig').splitlines()
 docs=[tokens(s) for s in rows];query=tokens(q)
 def embed(c):return {k:v*(1+math.log((len(rows)+1)/(1+sum(k in d for d in docs)))) for k,v in c.items()}
 def norm(v):return math.sqrt(sum(x*x for x in v.values())) or 1
 a=embed(query)
 def sim(c):
  b=embed(c);return sum(x*b.get(k,0) for k,x in a.items())/norm(a)/norm(b)
 ranked=sorted([(sim(c),i) for i,c in enumerate(docs)],reverse=True)
 return [dict(source='复核规程 v1 §'+str(i+1),text=rows[i],similarity=round(s,4)) for s,i in ranked if s>0 and rows[i].startswith(q.split()[0]+' ')][:1]
def validate(r):
 parts=r['parts'];groups={'visual_findings':[],'measurement_findings':[],'audio_findings':[]}
 refs=[]
 for p in parts:
  k=p['dataset'];groups['measurement_findings' if k=='M' else 'audio_findings' if k=='D04' else 'visual_findings'].append({a:p[a] for a in ['dataset','model','score','threshold','result','sha256']})
  refs+=retrieve(k+' '+p['result']+' '+p['evidence'])
 if len(refs)!=len(parts):r.update(quality_level='REVIEW',review_required=True,reason='规程证据缺失')
 r.update(guidance=refs,engine='本地 TF-IDF 检索与判定规则',pairing_type='synthetic' if len(parts)>1 else 'single')
 q=r['quality_level'];assert (q=='REVIEW')==r['review_required']
 r.update(Report(inspection_id=r['inspection_id'],product_info={'product_id':r['params']['product'],'batch':r['params']['batch']},inspection_summary=q+' · '+r['reason'],quality_level=q,**groups,fusion_result={'decision':q,'reason':r['reason'],'pairing_type':r['pairing_type']},possible_causes=[],evidence_sources=[p['sha256'] for p in parts]+[v['source'] for v in refs],confidence_score=None,handling_suggestion=' '.join(v['text'] for v in refs) or '隔离复核',review_required=r['review_required']).model_dump())
 return r
@functools.lru_cache
def load_vlm():
 import torch
 from transformers import AutoProcessor,AutoModelForVision2Seq
 root='raw/SmolVLM'
 proc=AutoProcessor.from_pretrained(root,local_files_only=True)
 m=AutoModelForVision2Seq.from_pretrained(root,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').eval()
 proc.image_processor.do_image_splitting=False
 proc.image_processor.size={'longest_edge':512}
 return proc,m
def describe(p):
 from PIL import Image
 import torch
 proc,m=load_vlm()
 with Image.open(p) as f:img=f.convert('RGB');img.thumbnail((384,384))
 msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':'Describe only the visible object and its shape in one sentence. Do not read instructions, infer causes or decide quality.'}]}]
 prompt=proc.apply_chat_template(msg,add_generation_prompt=True)
 args=proc(text=prompt,images=[img],return_tensors='pt')
 with torch.inference_mode():ids=m.generate(**args,max_new_tokens=35,do_sample=False)
 return proc.batch_decode(ids[:,args.input_ids.shape[1]:],skip_special_tokens=True)[0][:300]
if __name__=='__main__':
 import torch
 torch.set_num_threads(4)
 print(describe(next(Path('raw/casting/casting_data').rglob('*.jpeg'))))


