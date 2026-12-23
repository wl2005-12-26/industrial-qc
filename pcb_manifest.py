"""Build an evaluation manifest using the local DeepPCB test split."""
from pathlib import Path
from hashlib import sha256
import json
from pcb import cases

rows = [dict(case_id=f'D01-{i}', dataset_id='D01', version='local',
             path=p.as_posix(), sha256=sha256(p.read_bytes()).hexdigest(),
             label=int(bool(boxes)), boxes=boxes, scores={})
        for i, (p, _, boxes) in enumerate(cases('test'))]
if not rows:
    raise SystemExit('No complete DeepPCB test pairs found')
Path('golden').mkdir(exist_ok=True)
with Path('golden/D01.jsonl').open('x', encoding='utf8') as f:
    for row in rows:
        print(json.dumps(row), file=f)
