from pathlib import Path
import cv2,json,shutil
root=Path('raw/pcb_small')
def cases(split):
 for row in (root/(split+'.txt')).read_text().splitlines():
  im,lb=row.split();p=root/im.replace('.jpg','_test.jpg');t=root/im.replace('.jpg','_temp.jpg')
  if all(f.is_file() for f in [p,t,root/lb]):yield p,t,[list(map(int,l.split())) for l in (root/lb).read_text().splitlines() if l.strip()]
if __name__=='__main__':
 import torch,os
 os.environ['YOLO_OFFLINE']='true'
 torch.backends.cudnn.enabled=False
 from ultralytics import YOLO
 
 dest=Path('runtime/pcb').resolve()
 for split in ['trainval','test']:
  for i,(p,t,labels) in enumerate(cases(split)):
   part='test' if split=='test' else ('val' if i%8==0 else 'train')
   for k in ['images','labels']:(dest/k/part).mkdir(exist_ok=True,parents=True)
   shutil.copyfile(p,dest/'images'/part/p.name)
   (dest/'labels'/part/(p.stem+'.txt')).write_text('\n'.join(f'{c-1} {(a+x)/1280} {(b+y)/1280} {(x-a)/640} {(y-b)/640}' for a,b,x,y,c in labels))
 cfg=dest/'data.yaml'
 cfg.write_text(json.dumps(dict(path=str(dest),train='images/train',val='images/val',test='images/test',names=['open','short','mousebite','spur','copper','pin-hole'])))
 for name,size,epochs in [('pcb_long',640,55)]:
  m=YOLO('yolov8n.yaml')
  m.train(data=str(cfg),epochs=epochs,imgsz=size,batch=4,workers=0,device=0,amp=False,pretrained=False,project=str(dest),name=name,exist_ok=True,plots=False,save=True,patience=12,optimizer='AdamW',lr0=.002)
  shutil.copyfile(m.trainer.best,name+'.pt')
  r=YOLO(name+'.pt').val(data=str(cfg),split='test',imgsz=size,workers=0,device=0,plots=False,project=str(dest))
  Path(name+'.json').write_text(json.dumps(r.results_dict,indent=2))


