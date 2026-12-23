import requests,json
from pathlib import Path
url='http://127.0.0.1:8765'
def post(path,d):
 r=requests.post(url+path,json=d,timeout=120)
 if not r.ok:raise RuntimeError(r.text[:250])
 return r.json()
out=[]
for k,c,v in [('D03','D03-0','plus'),('D02','D02v2-0','aligned'),('D01','D01-0','long')]:
 a=post('/api/inspect',dict(product='QA-VLM',batch='AUTO-TEST',mode=k,cases=[c],version=v))
 b=post('/api/describe/'+a['inspection_id'],{})
 assert a['parts']==b['parts'] and (b['caption']['consistent'] or b['quality_level']=='REVIEW')
 print(k,b['caption']);out.append(b)
Path('docs/caption_test.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
