#!/usr/bin/env python3
"""Bounded, source-isolated scorer training and all-prefix decision screen."""
import argparse, ctypes, hashlib, json, os, shutil, subprocess, time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pipeline_v0 import Sign, Binary
from run_pipeline_v0 import teacher, logits, save

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/issue-24/artifacts'/os.environ.get('MODEL_STUDY_RUN','model-selection-20261021')
OLD=ROOT/'results/issue-24/artifacts/semantic-v1-dpu-20261017'
RAM=Path('/dev/shm')/('compin-'+RUN.name)
FAMILIES=['fp32','int8','bnn','depthwise_int8']
SEEDS=[2419,2420,2421]

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def emit(kind,**kw):
 r=dict(time=time.time(),kind=kind,**kw)
 with (RUN/'events.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
 save(RUN/'progress.json',r);print(json.dumps(r),flush=True)

class QLayer(nn.Module):
 """Per-output-channel signed W8, signed A8; int32 native export planned."""
 def __init__(self,layer,quant=False):
  super().__init__();self.layer=layer;self.quant=quant;self.register_buffer('amax',torch.tensor(1.))
 def forward(self,x):
  if not self.quant:return self.layer(x)
  if self.training:
   with torch.no_grad():self.amax.copy_(torch.maximum(self.amax*.99,x.detach().abs().max()))
  scale=max(float(self.amax)/127,1e-8)
  x=torch.fake_quantize_per_tensor_affine(x,scale,0,-127,127)
  w=self.layer.weight;dims=tuple(range(1,w.ndim));sc=w.detach().abs().amax(dims).clamp_min(1e-8)/127
  qw=torch.fake_quantize_per_channel_affine(w,sc,torch.zeros(len(sc),dtype=torch.int32,device=w.device),0,-127,127)
  if isinstance(self.layer,nn.Conv2d):return F.conv2d(x,qw,self.layer.bias,self.layer.stride,self.layer.padding,groups=self.layer.groups)
  return F.linear(x,qw,self.layer.bias)

class Scorer(nn.Module):
 def __init__(self,kind):
  super().__init__();self.kind=kind;q=kind in ('int8','depthwise_int8')
  if kind=='bnn':self.stem=Binary(9,16,2)
  elif kind=='depthwise_int8':self.stem=nn.Sequential(QLayer(nn.Conv2d(3,3,3,2,1,groups=3),True),nn.ReLU6(),QLayer(nn.Conv2d(3,16,1),True))
  else:self.stem=QLayer(nn.Conv2d(3,16,3,2,1),q)
  self.head1=QLayer(nn.Linear(37,32),q);self.head2=QLayer(nn.Linear(32,1),q)
 def forward(self,x,pos):
  z=torch.cat([torch.where(x>=t/255,1.,-1.) for t in (64,128,192)],1) if self.kind=='bnn' else x
  h=self.stem(z)
  if self.kind!='bnn':h=F.relu6(h)
  f=torch.cat([h.mean((2,3)),h.amax((2,3)),x.mean((2,3)),pos],1)
  return self.head2(F.relu6(self.head1(f))).flatten()

def tensor(x):return torch.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2).cuda().float()/255
def split_tiles(x):return x.reshape(-1,16,16,16,16,3).transpose(0,1,3,2,4,5).reshape(-1,256,16,16,3)
def positions(ids):return torch.tensor(np.stack(((ids%16+.5)/16,(ids//16+.5)/16),1),device='cuda',dtype=torch.float32)

def prepare():
 assert not (RUN/'selection.json').exists(),'do not overwrite a frozen selection'
 RUN.mkdir(parents=True,exist_ok=True);RAM.mkdir(parents=True,exist_ok=True)
 rows=json.loads((OLD/'samples.json').read_text());images=np.load(OLD/'reference/canvases.npz')['images']
 for r,im in zip(rows,images):assert hashlib.sha256(im.tobytes()).hexdigest()==r['canvas_sha256']
 group_split={}
 for r in rows:assert group_split.setdefault(r['cluster'],r['split'])==r['split']
 selected=[];counts={}
 for split,limit in [('train',512),('val',96),('test',64)]:
  used=set();n=[0,0];chosen=[]
  cand=sorted(enumerate(rows),key=lambda t:hashlib.sha256(('model-selection-v1:'+t[1]['relative_path']).encode()).hexdigest())
  for i,r in cand:
   if r['split']!=split or r['cluster'] in used or n[r['label']]>=limit//2:continue
   used.add(r['cluster']);n[r['label']]+=1;chosen.append(dict(r,reference_index=i))
  # Source independence takes priority over the requested maximum sample count.
  cap=min(n);kept=[0,0]
  for r in chosen:
   if kept[r['label']]>=cap:continue
   kept[r['label']]+=1;selected.append(dict(r,index=len(selected)))
  counts[split]=kept
  assert min(n)>=16,(split,n)
 np.save(RAM/'images.npy',images[[r['reference_index'] for r in selected]])
 save(RUN/'selection.json',selected);shutil.copy2(OLD/'teacher.pt',RUN/'teacher.pt')
 assert sha(RUN/'teacher.pt')=='99caaf0bc189f508a03a9a1b3e2f754c21bd69cc3fa727f3c28f6b2ea23210f4'
 save(RUN/'config.json',dict(run_id=RUN.name,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),counts=counts,seeds=SEEDS,families=FAMILIES,epochs=20,batch=512,learning_rate=.001,teacher_sha256=sha(RUN/'teacher.pt'),source_canvas_sha256=sha(OLD/'reference/canvases.npz'),selected_images_sha256=sha(RAM/'images.npy'),scope='GPU training and offline all-prefix screen; no native timing claim',supervision='signed CE reduction,2 random partial states x16 spatial candidates/image',missing=0,threshold=.8))
 emit('prepared',counts=counts)

def data():
 return json.loads((RUN/'selection.json').read_text()),np.load(RAM/'images.npy',mmap_mode='r')

@torch.no_grad()
def supervision():
 rows,images=data();m=teacher(RUN)
 for split in ['train','val']:
  if (RUN/f'supervision-{split}.npz').exists():continue
  ins=[];tids=[];targets=[];basep=[];newp=[]
  ii=[i for i,r in enumerate(rows) if r['split']==split]
  for ordinal,i in enumerate(ii):
   x=tensor(images[i:i+1]);label=rows[i]['label']
   for a in range(2):
    rng=np.random.default_rng(20261021+i*2+a);sel=np.array([(y*4+int(rng.integers(4)))*16+z*4+int(rng.integers(4)) for y in range(4) for z in range(4)])
    masks=np.repeat((rng.random((1,256))<rng.choice([.0625,.125,.25,.5,.75])),17,axis=0);masks[:,sel]=False
    for j,t in enumerate(sel):masks[j+1,t]=True
    mask=torch.from_numpy(masks.reshape(17,1,16,16)).cuda().repeat_interleave(16,2).repeat_interleave(16,3)
    zz=logits(m,x.expand(17,-1,-1,-1)*mask);ce=F.cross_entropy(zz,torch.full((17,),label,device='cuda'),reduction='none');pr=zz.softmax(1)[:,1]
    ins.extend([i]*16);tids.extend(sel);targets.extend((ce[0]-ce[1:]).cpu().tolist());basep.extend([float(pr[0])]*16);newp.extend(pr[1:].cpu().tolist())
   if ordinal%32==0:emit('supervision',split=split,done=ordinal+1,total=len(ii))
  np.savez(RUN/f'supervision-{split}.npz',images=np.array(ins),tiles=np.array(tids),target=np.array(targets,np.float32),base_probability=np.array(basep),inserted_probability=np.array(newp))
 emit('supervision_complete')

def train():
 rows,images=data();tt=split_tiles(np.asarray(images));sup={s:dict(np.load(RUN/f'supervision-{s}.npz')) for s in ['train','val']}
 scale=max(float(sup['train']['target'].std()),1e-6)
 sets={}
 for s,v in sup.items():sets[s]=(tensor(tt[v['images'],v['tiles']]),positions(v['tiles']),torch.as_tensor(np.arcsinh(v['target']/scale),device='cuda'))
 results=[]
 for seed in SEEDS:
  for kind in FAMILIES:
   name=f'{kind}-s{seed}';report=RUN/(name+'.json')
   if report.exists():results.append(json.loads(report.read_text()));continue
   torch.manual_seed(seed);model=Scorer(kind).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
   rng=np.random.default_rng(seed);best=float('inf');history=[];started=time.monotonic()
   for epoch in range(20):
    model.train();order=rng.permutation(len(sup['train']['target']));losses=[];x,p,y=sets['train']
    for k in range(0,len(order),512):
     ix=torch.as_tensor(order[k:k+512],device='cuda');pred=model(x[ix],p[ix]);loss=F.smooth_l1_loss(pred,y[ix]);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
    model.eval();vx,vp,vy=sets['val']
    with torch.no_grad():pred=torch.cat([model(vx[k:k+512],vp[k:k+512]) for k in range(0,len(vx),512)]);val=float(F.smooth_l1_loss(pred,vy))
    history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),val_loss=val))
    if val<best:
     best=val;torch.save(dict(kind=kind,seed=seed,scale=scale,state_dict=model.cpu().state_dict(),epoch=epoch+1),RUN/(name+'.pt'));model.cuda()
    if (epoch+1)%5==0:emit('training',model=name,epoch=epoch+1,validation_loss=val)
   ck=torch.load(RUN/(name+'.pt'),weights_only=True,map_location='cpu');model.load_state_dict(ck['state_dict']);model.eval()
   with torch.no_grad():pred=torch.cat([model(vx[k:k+512],vp[k:k+512]) for k in range(0,len(vx),512)]).cpu().numpy()
   from scipy.stats import spearmanr
   res=dict(model=name,kind=kind,seed=seed,selected_epoch=ck['epoch'],scale=scale,validation_loss=best,spearman=float(spearmanr(pred,sup['val']['target']).statistic),parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-started,history=history,sha256=sha(RUN/(name+'.pt')))
   save(report,res);results.append(res);emit('model_trained',**{k:v for k,v in res.items() if k not in ('history','kind')})
 save(RUN/'training-summary.json',results)

@torch.no_grad()
def evaluate():
 rows,images=data();tt=split_tiles(np.asarray(images));receiver=teacher(RUN)
 # Frozen metadata-only test panel; all prefixes include first tile and full input.
 ids=np.array([i for i,r in enumerate(rows) if r['split']=='test']);labels=np.array([rows[i]['label'] for i in ids]);allorders={}
 native=(ROOT/'build/scorer_family.so').exists() and (RUN/'native-export-check.json').exists()
 if native:
  lib=ctypes.CDLL(str(ROOT/'build/scorer_family.so'));lib.family_open.argtypes=[ctypes.c_char_p];lib.family_open.restype=ctypes.c_void_p;lib.family_batch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint];lib.family_close.argtypes=[ctypes.c_void_p]
 for seed in SEEDS:
  for kind in FAMILIES:
   name=f'{kind}-s{seed}';ck=torch.load(RUN/(name+'.pt'),weights_only=True,map_location='cpu');m=Scorer(kind).cuda().eval();m.load_state_dict(ck['state_dict']);ss=[]
   for i in ids:ss.append(m(tensor(tt[i]),positions(np.arange(256))).cpu().numpy())
   if native:
    raw=np.ascontiguousarray(tt[ids].reshape(-1,768));tids=np.tile(np.arange(256,dtype=np.uint32),len(ids));actual=np.empty(len(raw),np.float32)
    handle=lib.family_open(str(RUN/(name+'.bin')).encode());assert handle
    lib.family_batch(handle,raw.ctypes.data,tids.ctypes.data,actual.ctypes.data,len(raw));lib.family_close(handle);ss=actual.reshape(-1,256)
   allorders[name]=np.argsort(-np.array(ss),axis=1,kind='stable')
 allorders['Raster']=np.tile(np.arange(256),(len(ids),1))
 for seed in [3101,3102,3103]:allorders[f'Random-s{seed}']=np.array([np.random.default_rng(seed+int(rows[i].get('reference_index',rows[i]['index']))*10000).permutation(256) for i in ids])
 if RUN.name=='model-selection-20261021':
  from semantic_v1 import Codec,Policy,tiles,pool,QUOTAS
  codec=Codec().cuda().eval();codec.load_state_dict(torch.load(OLD/'codec.pt',weights_only=True,map_location='cpu'));policy=Policy(True).cuda().eval();policy.load_state_dict(torch.load(OLD/'policy-local.pt',weights_only=True,map_location='cpu'));ss=[]
  for i in ids:
   # Historical C selection export duplicates raw-upgrade output1 into output0.
   x=tensor(images[i:i+1]);b,h=codec.analyze(tiles(x));g=policy(x,pool(h).reshape(1,256,32),b.reshape(1,256,3),torch.tensor(QUOTAS[2],device='cuda')/256);ss.append(g[0,:,1].cpu().numpy())
  allorders['Legacy-BNN']=np.argsort(-np.array(ss),axis=1,kind='stable')
 full=np.concatenate([logits(receiver,tensor(images[ids[k:k+32]])).softmax(1)[:,1].cpu().numpy() for k in range(0,len(ids),32)])
 records=[];examples=[]
 for name,order in allorders.items():
  f=RUN/(name+'-prefixes.npz')
  if f.exists() and not np.array_equal(np.load(f)['orders'],order):
   (RUN/'diagnostic-attempts').mkdir(exist_ok=True);f.rename(RUN/'diagnostic-attempts'/(name+'-qat-prefixes.npz'))
  if f.exists():pp=np.load(f)['probabilities']
  else:
   pp=np.empty((len(ids),256),np.float32)
   for j,i in enumerate(ids):
    x=tensor(images[i:i+1]);ranks=np.argsort(order[j]);mask=np.arange(1,257)[:,None]>ranks[None,:]
    for k in range(0,256,64):
     mm=torch.from_numpy(mask[k:k+64].reshape(-1,1,16,16)).cuda().repeat_interleave(16,2).repeat_interleave(16,3)
     pp[j,k:k+64]=logits(receiver,x*mm).softmax(1)[:,1].cpu().numpy()
    if j%16==0:emit('prefix_evaluation',model=name,done=j+1,total=len(ids))
   np.savez(f,probabilities=pp,orders=order,indices=ids,labels=labels,full=full)
  assert np.max(np.abs(pp[:,-1]-full))<1e-5
  hits=pp>.8;first=np.where(hits.any(1),hits.argmax(1)+1,257);pos=labels==1;neg=~pos;det=pos&(first<=256)
  rec=dict(model=name,tp=int(det.sum()),positive=int(pos.sum()),fp=int((neg&(first<=256)).sum()),negative=int(neg.sum()),median_first_tile=float(np.median(first[det])) if det.any() else None,capped_mean_tile=float(first[pos].mean()),coverage={str(k):int((pos&(first<=k)).sum()) for k in [16,32,64,128,256]},full_tp=int((pos&(full>.8)).sum()),full_fp=int((neg&(full>.8)).sum()),first_tiles=first.tolist())
  records.append(rec);save(RUN/'offline-summary.json',dict(scope='offline all-prefix decision screen, not measured time',score_source='exported native kernels' if native else 'GPU QAT reference',results=records,indices=ids.tolist(),labels=labels.tolist()));emit('model_evaluated',**{k:v for k,v in rec.items() if k!='first_tiles'})
  if name.endswith('s2419') or name in ['Raster','Legacy-BNN']:
   for label in [0,1]:
    j=int(np.flatnonzero(labels==label)[0]);i=ids[j];(RUN/'web').mkdir(exist_ok=True)
    from PIL import Image
    Image.fromarray(images[i]).save(RUN/'web'/f'input-{i}.png')
    examples.append(dict(model=name,index=int(i),label=label,order=order[j].tolist(),probabilities=pp[j].tolist(),first_tile=int(first[j]),image=f'/research-assets/{RUN.name}/input-{i}.png'))
 save(RUN/'showcase.json',examples);emit('offline_complete',models=len(records),images=len(ids),prefixes=len(records)*len(ids)*256)

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','supervision','train','evaluate']);a=p.parse_args()
 torch.set_num_threads(4);torch.manual_seed(2419);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 if a.phase!='prepare':torch.cuda.set_per_process_memory_fraction(.75)
 globals()[a.phase]()
if __name__=='__main__':main()
