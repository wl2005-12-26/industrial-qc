import requests,json,time,base64,concurrent.futures as cf
from pathlib import Path
url='http://127.0.0.1:8765'
s=requests.get(url+'/api/state').json()
def pick(k,y):
 return next(c['case_id'] for c in s['cases'] if c['dataset_id']==k and c['label']==y)
def call(mode,cs,version='plus',**kw):
 r=requests.post(url+'/api/inspect',json=dict(mode=mode,cases=cs,version=version,product='QA-'+mode,batch='AUTO-TEST',**kw),timeout=90)
 if not r.ok:raise RuntimeError(r.text[:240])
 d=r.json();assert d['inspection_summary'] and d['guidance'];print(mode,version,d['quality_level'],d['ms'])
 for a in d['parts']:
  for f in ['visual','original']:assert requests.get(url+'/file/'+d['inspection_id']+'/'+a[f]).ok
 return d
tests=[]
for k in ['D01','D02','D03','D04']:
 for v in ['base','plus']+(['long','aligned'] if k=='D02' else ['long'] if k in ('D01','D03') else ['robust']):tests.append(call(k,[pick(k,1)],v))
r=call('F',[pick('D03',1),pick('D04',0)])
assert r['data_source']=='synthetic' and r['quality_level']=='REVIEW'
tests.append(r)
import cv2,numpy as np
a=np.zeros((300,500),np.uint8);a[75:225,150:350]=255
r=call('M',[],image=base64.b64encode(cv2.imencode('.png',a)[1]).decode(),target=20)
assert r['parts'][0]['width_px']==200
tests.append(r)
assert requests.post(url+'/api/review/'+r['inspection_id'],json=dict(operator='QA-script',note='模拟矩形测试，仅验证复核接口',verdict='REWORK')).ok
assert requests.post(url+'/api/inspect',json=dict(mode='D03',product='QA',batch='test',cases=['missing'])).status_code==422
assert requests.post(url+'/api/inspect',json=dict(mode='D04',product='QA',batch='test',audio='AAAA')).status_code==422
with cf.ThreadPoolExecutor(3) as pool:tests+=list(pool.map(lambda i:call('D03',['D03-'+str(i)]),range(6)))
Path('verification.json').write_text(json.dumps([dict(id=r['inspection_id'],mode=r['params']['mode'],ms=r['ms'],result=r['quality_level']) for r in tests],indent=2))


