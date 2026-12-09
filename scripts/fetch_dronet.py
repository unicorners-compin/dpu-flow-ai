#!/usr/bin/env python3
"""Author-linked Zenodo data into RAM, exact upstream MD5 and MinIO readback."""
import hashlib,json,os,subprocess,time,zipfile
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1];KEY='obstacle-model-selection-20261021';RUN=ROOT/'results/issue-24/artifacts'/KEY;RAM=Path('/dev/shm')/('compin-'+KEY)
def sha(p,alg='sha256'):
 h=hashlib.new(alg)
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def main():
 RUN.mkdir(exist_ok=True);RAM.mkdir(exist_ok=True);s=requests.Session();s.trust_env=False;s.proxies={'https':os.environ['COMPIN_PUBLIC_HTTPS_PROXY']}
 r=s.get('https://zenodo.org/api/records/13348430',timeout=(15,45));r.raise_for_status();meta=r.json();(RUN/'upstream-record.json').write_text(json.dumps(meta,indent=2)+'\n')
 f=next(f for f in meta['files'] if f['key']=='Dataset_PULP_Dronet_v3.zip');p=RAM/f['key']
 if not p.exists() or p.stat().st_size!=f['size'] or sha(p,'md5')!=f['checksum'].split(':')[1]:
  temp=p.with_suffix('.part');offset=temp.stat().st_size if temp.exists() else 0
  resp=s.get(f['links']['self'],headers={'Range':f'bytes={offset}-'} if offset else {},stream=True,timeout=(15,60));resp.raise_for_status()
  if offset and resp.status_code!=206:offset=0
  last=time.monotonic();total=offset
  with temp.open('ab' if offset else 'wb') as out:
   for b in resp.iter_content(1<<20):
    out.write(b);total+=len(b)
    if time.monotonic()-last>15:print(json.dumps(dict(bytes=total,total=f['size'])),flush=True);last=time.monotonic()
  assert temp.stat().st_size==f['size'] and sha(temp,'md5')==f['checksum'].split(':')[1];temp.rename(p)
 digest=sha(p);z=zipfile.ZipFile(p);assert z.testzip() is None
 dest='datasets/rzy/dpu-flow-ai/dronet-v3-13348430/'
 subprocess.run(['compin-data','minio','put',str(p),dest],check=True)
 back=RAM/'readback.zip';subprocess.run(['compin-data','minio','get',dest+p.name,str(back)],check=True);assert sha(back)==digest;back.unlink()
 receipt=dict(dataset='PULP-DroNet v3 original unaugmented archive',source='https://zenodo.org/records/13348430',author_link='https://github.com/pulp-platform/pulp-dronet/blob/master/tiny-pulp-dronet-v3/README.md',original_dronet_status='download.ifi.uzh.ch timeout via7890/7893/default and direct',bytes=p.stat().st_size,sha256=digest,upstream_md5=f['checksum'],object=dest+p.name,full_readback=True,zip_crc_verified=True,members=len(z.infolist()),ram_archive=str(p))
 (RUN/'dataset-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');(RUN/'zip-inventory.json').write_text(json.dumps([dict(name=i.filename,size=i.file_size) for i in z.infolist()],indent=2)+'\n');print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
