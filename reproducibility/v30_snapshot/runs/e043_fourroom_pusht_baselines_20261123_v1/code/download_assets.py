"""Bounded download of nine frozen public models. No training or evaluation."""
import concurrent.futures,hashlib,json,os,time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
REV='08fc8a21208671a87741f2960aeba9b5db4420e0'
BASE='https://huggingface.co'
def request(url):
    last=None
    for attempt in range(3):
        try:
            s=requests.Session();s.trust_env=True
            r=s.get(url,timeout=(15,120),stream=True);r.raise_for_status();return r
        except Exception as e:last=e;time.sleep(1)
    raise last

def main():
    info=json.loads((ROOT/'HF_MODEL_INFO.json').read_text()) if (ROOT/'HF_MODEL_INFO.json').exists() else request(f'{BASE}/api/models/jepa-world-models/h-jepa/revision/{REV}?blobs=true').json()
    assert info['sha']==REV
    (ROOT/'HF_MODEL_INFO.json').write_text(json.dumps(info,indent=2))
    prefixes=('fourroom/fourroom_hjepa_l3/','pusht/pusht_hjepa_l3/','pusht/pusht_hjepa_l2/')
    files=[x for x in info['siblings'] if x['rfilename'].startswith(prefixes)]
    assert len(files)==18,len(files)
    assert sum(x['size'] for x in files)<2*1024**3
    def one(x):
        name=x['rfilename'];p=ROOT/'assets/ckpts'/name;p.parent.mkdir(parents=True,exist_ok=True)
        def valid(p):
            if not p.exists() or p.stat().st_size!=x['size']:return False
            b=p.read_bytes()
            return hashlib.sha256(b).hexdigest()==x['lfs']['sha256'] if x.get('lfs') else hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==x['blobId']
        if not valid(p) and x.get('lfs'):
            for other in (ROOT/'assets/ckpts').rglob('normalizer.pt'):
                if other.stat().st_size==x['size'] and hashlib.sha256(other.read_bytes()).hexdigest()==x['lfs']['sha256']:
                    p.write_bytes(other.read_bytes());break
        if not valid(p):
            tmp=p.with_suffix(p.suffix+'.download')
            r=request(f'{BASE}/jepa-world-models/h-jepa/resolve/{REV}/{name}')
            with tmp.open('wb') as f:
                for b in r.iter_content(2**20):
                    f.write(b)
                    assert f.tell()<=x['size'],'oversized download'
            assert valid(tmp),name
            tmp.replace(p)
        return name,hashlib.sha256(p.read_bytes()).hexdigest()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:results=dict(ex.map(one,files))
    (ROOT/'DOWNLOAD_MANIFEST.json').write_text(json.dumps(dict(revision=REV,files=results),indent=2))
    print('COMPLETE',len(results),flush=True)
if __name__=='__main__':main()
