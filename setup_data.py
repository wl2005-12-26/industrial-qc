"""Prepare Industrial QC samples. Run python setup_data.py --help."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tempfile
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCES = {
    'pump': ('6_dB_pump.zip', 'https://zenodo.org/records/3384388/files/6_dB_pump.zip?download=1'),
    'casting': ('casting.zip', 'https://www.kaggle.com/api/v1/datasets/download/ravirajsinh45/real-life-industrial-dataset-of-casting-product'),
    'screw': ('screw.tar.xz', 'https://mvtec-datasets.com/datasets/mvtec_anomaly_detection/screw.tar.xz'),
    'pcb': ('pcb.zip', 'https://codeload.github.com/tangsanli5201/DeepPCB/zip/refs/heads/master'),
}
IDS = dict(pcb='D01', screw='D02', casting='D03', pump='D04')
BACKBONE_HASH = '95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'
ROOT = Path('raw')
CACHE = ROOT / 'cache'
HTTP = requests.Session()
HTTP.mount('https://', HTTPAdapter(max_retries=Retry(
    total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))))


def download(url, dest):
    part = dest.with_suffix(dest.suffix + '.part')
    with HTTP.get(url, stream=True, timeout=(15, 90)) as r:
        r.raise_for_status()
        if r.status_code != 200 or 'html' in r.headers.get('Content-Type', ''):
            raise ValueError('下载源要求登录或未返回完整压缩包')
        with part.open('wb') as out:
            for chunk in r.iter_content(256 * 1024):
                out.write(chunk)
                print(f'\r{dest.name} {out.tell() / 2**20:.1f} MiB', end='', flush=True)
    print()
    if dest.suffix == '.zip' and not zipfile.is_zipfile(part):
        raise ValueError('无效的 ZIP 文件')
    if dest.suffix == '.xz' and not tarfile.is_tarfile(part):
        raise ValueError('无效的 TAR 文件')
    if dest.suffix == '.pth' and hashlib.sha256(part.read_bytes()).hexdigest() != BACKBONE_HASH:
        raise ValueError('骨干权重校验失败')
    part.replace(dest)


class PumpReader(io.RawIOBase):
    """Seek in the fixed Zenodo ZIP using verified HTTP ranges."""
    size = 7659077508
    pos = 0
    start = 0
    block = b''

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise OSError('negative seek')
        self.pos = pos
        return pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b''
        if not (self.start <= self.pos and end <= self.start + len(self.block)):
            start = self.pos
            if start > self.size - 2**20:
                start = self.size - 2**20
            stop = min(self.size, max(end, start + 8 * 2**20))
            span = f'{start}-{stop - 1}'
            headers = {'Range': 'bytes=' + span, 'Accept-Encoding': 'identity'}
            for attempt in range(3):
                try:
                    with HTTP.get(SOURCES['pump'][1], headers=headers, stream=True, timeout=(15, 90)) as r:
                        r.raise_for_status()
                        if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {span}/{self.size}':
                            raise ValueError('服务器未支持分段下载，请使用离线包')
                        block = r.content
                        if len(block) != stop - start:
                            raise OSError('下载不完整')
                        self.block, self.start = block, start
                        print('读取水泵录音区间', span, flush=True)
                        break
                except OSError:
                    if attempt == 2:
                        raise
        chunk = self.block[self.pos - self.start:end - self.start]
        self.pos = end
        return chunk


def relative(key, name):
    patterns = {
        'pcb': r'(?:[^/]+/)?PCBData/((?:test|trainval)\.txt|group\d+/\d+(?:_not)?/\d+(?:_(?:test|temp)\.jpg|\.txt))',
        'screw': r'(?:screw/)?((?:train|test|ground_truth)/[a-z_0-9]+/\d+(?:_mask)?\.png)',
        'casting': r'(casting_data/casting_data/(?:train|test)/(?:ok|def)_front/[\w.-]+\.jpeg)',
        'pump': r'(pump/id_00/(?:normal|abnormal)/(\d+)\.wav)',
    }
    match = re.fullmatch(patterns[key], name.removeprefix('./'))
    if match and (key != 'pump' or int(match[2]) < (14 if "/abnormal/" in name else 24)):
        return match[1]


def unpack(key, source, target):
    tar = key == 'screw'
    with (tarfile.open(source, 'r|xz') if tar else zipfile.ZipFile(source)) as archive:
        members = archive if tar else archive.infolist()
        for item in members:
            if tar and not item.isfile():
                continue
            rel = relative(key, item.name if tar else item.filename)
            if not rel:
                continue
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with (archive.extractfile(item) if tar else archive.open(item)) as src, dest.open('xb') as out:
                shutil.copyfileobj(src, out)


def samples(key, root):
    if key == 'pcb':
        for split in ('trainval', 'test'):
            rows = (root / (split + '.txt')).read_text().splitlines()
            if not rows:
                raise ValueError(split)
            for row in rows:
                im, label = row.split()
                if not all(relative(key, 'PCBData/' + p) for p in (im.replace('.jpg', '_test.jpg'), label)):
                    raise ValueError(row)
                paths = [root / im.replace('.jpg', s + '.jpg') for s in ('_temp', '_test')]
                for path in paths + [root / label]:
                    if not path.is_file():
                        raise FileNotFoundError(path)
                if split == 'test':
                    boxes = [list(map(int, line.split())) for line in (root / label).read_text().splitlines() if line.strip()]
                    yield paths[1], bool(boxes), dict(boxes=boxes)
    elif key == 'pump':
        for label in ('abnormal', 'normal'):
            for i in range(14 if label == "abnormal" else 24):
                path = root / 'pump/id_00' / label / f'{i:08}.wav'
                if not path.is_file():
                    raise FileNotFoundError(path)
                if i % 3 == 0:
                    yield path, label == 'abnormal', {}
    elif key == 'screw':
        for pattern in ('train/good/*.png', 'test/good/*.png', 'ground_truth/*/*.png'):
            if not any(root.glob(pattern)):
                raise ValueError(pattern)
        for path in sorted(root.glob('test/*/*.png')):
            yield path, path.parent.name != 'good', {}
    else:
        base = root / 'casting_data/casting_data'
        seen = set()
        for split in ('train', 'test'):
            for label in ('def_front', 'ok_front'):
                paths = sorted((base / split / label).glob('*.jpeg'))
                if not paths:
                    raise ValueError(label)
                for path in paths:
                    digest = hashlib.sha256(path.read_bytes()).digest()
                    if split == 'test' and digest not in seen:
                        yield path, label == 'def_front', {}
                    seen.add(digest)


def prepare(key, check):
    name, url = SOURCES[key]
    root = ROOT / ('pcb_small' if key == 'pcb' else key)
    dest = Path('golden') / (IDS[key] + '.jsonl')
    if not root.exists() and not check:
        CACHE.mkdir(parents=True, exist_ok=True)
        src = CACHE / name
        if not src.exists():
            if key == 'pump':
                src = PumpReader()
            else:
                download(url, src)
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp) / 'data'
            stage.mkdir()
            unpack(key, src, stage)
            if not list(samples(key, stage)):
                raise ValueError('未找到测试样本')
            stage.rename(root)
    rows = []
    for i, (path, label, extra) in enumerate(samples(key, root)):
        code = IDS[key]
        prefix = 'D02v2' if key == 'screw' else code
        rows.append(dict(case_id=f'{prefix}-{i}', dataset_id=code, version='v2' if key == 'screw' else 'v1',
                         path=path.as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         label=int(label), scores={}, **extra))
    if not rows:
        raise ValueError('未找到测试样本')
    if not dest.exists() and not check:
        dest.parent.mkdir(exist_ok=True)
        with dest.open('x', encoding='utf8') as f:
            for row in rows:
                print(json.dumps(row), file=f)
    existing = [json.loads(line) for line in dest.read_text(encoding='utf8').splitlines()]
    def identity(row):
        return row['case_id'], row['path'].replace(chr(92), '/'), row['sha256'], row['label']

    if list(map(identity, existing)) != list(map(identity, rows)):
        raise ValueError(f'{dest} 与数据不一致，已保留原文件，请备份后检查')
    print(key, '测试样本', len(rows), dest)


def backbone(check):
    file = ROOT / 'wide_resnet50_2-95faca4d.pth'
    if not check and not file.exists():
        download('https://download.pytorch.org/models/' + file.name, file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != BACKBONE_HASH:
        raise ValueError(f'{file} SHA256 校验失败，请勿加载该文件')


def main():
    parser = argparse.ArgumentParser(description='请先阅读 README 中各数据源的许可条件。默认配置全部四项。')
    parser.add_argument('tasks', nargs='*', help='pump casting screw pcb')
    parser.add_argument('--check', action='store_true', help='只检查本地数据和样本清单')
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    if set(args.tasks) - SOURCES.keys():
        parser.error('可选任务: ' + ' '.join(SOURCES))
    failed = False
    for key in args.tasks or SOURCES:
        try:
            print('检查', key, flush=True)
            prepare(key, args.check)
            if key == "screw":
                backbone(args.check)
        except Exception as error:
            failed = True
            print(key, '未完成', error)
            print('保留已有数据。离线包路径', CACHE / SOURCES[key][0])
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
