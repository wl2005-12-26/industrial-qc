"""Exercise the local service with a synthetic rectangle, no learned weights."""
import base64
import os
from pathlib import Path
import cv2
import numpy as np
import requests

url = 'http://127.0.0.1:' + os.getenv('QC_PORT', '8765')
img = np.zeros((300, 500), dtype=np.uint8)
img[75:225, 150:350] = 255
Path('runtime').mkdir(exist_ok=True)
cv2.imwrite('runtime/demo.png', img)
payload = dict(product='DEMO-RECT', batch='SYNTHETIC', mode='M',
               image=base64.b64encode(cv2.imencode('.png', img)[1]).decode(),
               mm=0.1, target=20, tol=0.1)
r = requests.post(url+'/api/inspect', json=payload, timeout=30)
r.raise_for_status()
record = r.json()
assert record['quality_level'] == 'REVIEW'
assert record['parts'][0]['width_px'] == 200
assert record['parts'][0]['width_mm'] == 20
print('PASS', record['inspection_id'], '200 px / 20 mm / REVIEW')
