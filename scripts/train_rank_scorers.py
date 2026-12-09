#!/usr/bin/env python3
"""Same-target Huber/ranking comparison with validation first-crossing selection."""
import ctypes,json,os,shutil,subprocess,time
from pathlib import Path
KEY=os.environ.get('RANK_STUDY_RUN','scorer-ranking-20261023');os.environ['MODEL_STUDY_RUN']=KEY
import numpy as np
import torch
from torch.nn import functional as F
import model_selection as ms
from export_scorer_family import export
from repair_obstacle_receiver import make,inp,logits

ROOT,RUN=ms.ROOT,ms.RUN
AUDIT=RUN.parent/'scorer-training-audit-20261023';ALIGNED=RUN.parent/'weak-link-alignment-20261023'
RAM=Path('/dev/shm/compin-scorer-training-audit-20261023')
read=lambda p:json.loads(p.read_text())
TARGET=RUN.parent/os.environ.get('RANK_TARGET_RUN','scorer-training-audit-20261023')
LOSSES=['rank'] if os.environ.get('RANK_LOSS')=='rank' else ['huber','rank']

def setup():
 RUN.mkdir(parents=True,exist_ok=True);cfg=read(AUDIT/'config.json')
 assert not (RUN/'config.json').exists()
 for name in ['selection.json','receiver.pt']:shutil.copy2(AUDIT/name,RUN/name)
 for name in ['supervision-train.npz','supervision-val.npz']:
  if TARGET/name!=RUN/name:shutil.copy2(TARGET/name,RUN/name)
 ms.save(RUN/'config.json',dict(run_id=KEY,commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
  inputs=cfg,target_run=TARGET.name,target_hashes={s:ms.sha(RUN/f'supervision-{s}.npz') for s in ['train','val']},seed=ms.SEEDS,families=['fp32','bnn'],losses=LOSSES,epochs=20,checkpoints=[5,10,15,20],
  lr=.001,batch_groups=32,weight_decay=.0001,threshold=.8,validation_fp_budget=2,test_access=False))

@torch.no_grad()
def evaluate(name,m,recv,receiver_kind,tiles,images,rows,ii,vx,vp,vy):
 m.eval();gpu=torch.cat([m(vx[k:k+512],vp[k:k+512]) for k in range(0,len(vx),512)])
 huber=float(F.smooth_l1_loss(gpu,vy));export(m,RUN/(name+'.bin'))
 raw=np.ascontiguousarray(tiles[ii].reshape(-1,768));tids=np.tile(np.arange(256,dtype=np.uint32),len(ii));scores=np.empty(len(raw),np.float32)
 lib=ctypes.CDLL(str(ROOT/'build/scorer_family.so'));lib.family_open.argtypes=[ctypes.c_char_p];lib.family_open.restype=ctypes.c_void_p
 lib.family_batch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint];lib.family_close.argtypes=[ctypes.c_void_p]
 handle=lib.family_open(str(RUN/(name+'.bin')).encode());assert handle
 lib.family_batch(handle,raw.ctypes.data,tids.ctypes.data,scores.ctypes.data,len(raw));lib.family_close(handle)
 ref=m(ms.tensor(raw[:256].reshape(-1,16,16,3)),ms.positions(tids[:256])).cpu().numpy();err=float(abs(ref-scores[:256]).max());assert err<1e-4
 orders=np.argsort(-scores.reshape(-1,256),axis=1,kind='stable');pp=np.empty((len(ii),256),np.float32)
 for j,i in enumerate(ii):
  x=ms.tensor(images[i:i+1]);masks=np.arange(1,257)[:,None]>np.argsort(orders[j])[None,:]
  for k in range(0,256,64):
   mask=torch.from_numpy(masks[k:k+64].reshape(-1,1,16,16)).cuda().repeat_interleave(16,2).repeat_interleave(16,3)
   pp[j,k:k+64]=logits(recv,inp(x,mask,receiver_kind)).softmax(1)[:,1].cpu().numpy()
 labels=np.array([rows[i]['label'] for i in ii]);hits=pp>.8;first=np.where(hits.any(1),hits.argmax(1)+1,257);pos=labels==1;neg=~pos;det=pos&(first<=256)
 np.savez(RUN/(name+'-validation-prefixes.npz'),orders=orders,probabilities=pp,indices=ii,labels=labels)
 result=dict(checkpoint=name,validation_huber=huber,export_error=err,tp=int(det.sum()),fp=int((neg&(first<=256)).sum()),
   positive=int(pos.sum()),negative=int(neg.sum()),capped_mean_tile=float(first[pos].mean()),
   median_first_tile=float(np.median(first[det])) if det.any() else None,coverage={str(k):int((pos&(first<=k)).sum()) for k in [16,32,64,128,256]},
   first_tiles=first.tolist(),checkpoint_sha256=ms.sha(RUN/(name+'.pt')))
 return result

def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 setup();rows=read(RUN/'selection.json');images=np.load(RAM/'images.npy',mmap_mode='r');tiles=ms.split_tiles(np.asarray(images))
 sup={s:np.load(RUN/f'supervision-{s}.npz') for s in ['train','val']};scale=read(ALIGNED/'bnn-s2420.json')['scale'];sets={}
 for s,z in sup.items():sets[s]=(ms.tensor(tiles[z['images'],z['tiles']]),ms.positions(z['tiles']),torch.tensor(np.arcsinh(z['target']/scale),device='cuda'))
 assert np.all(sup['train']['images'].reshape(-1,16)==sup['train']['images'].reshape(-1,16)[:,:1])
 x,p,y=sets['train'];vx,vp,vy=sets['val'];ii=np.array([i for i,r in enumerate(rows) if r['split']=='val'])
 ck=torch.load(RUN/'receiver.pt',map_location='cpu',weights_only=True);recv=make(ck['kind'],False);recv.load_state_dict(ck['state_dict']);recv.eval()
 pair=torch.triu_indices(16,16,1,device='cuda');records=[];history=[]
 for seed in ms.SEEDS:
  for kind in ['fp32','bnn']:
   for objective in LOSSES:
    name=f'{kind}-{objective}-s{seed}';torch.manual_seed(seed);m=ms.Scorer(kind).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(seed);traincurve=[]
    for epoch in range(1,21):
     m.train();order=rng.permutation(len(y)//16);losses=[]
     for start in range(0,len(order),32):
      groups=order[start:start+32];ix=torch.tensor((groups[:,None]*16+np.arange(16)[None,:]).reshape(-1),device='cuda')
      pred=m(x[ix],p[ix]);target=y[ix]
      if objective=='huber':loss=F.smooth_l1_loss(pred,target)
      else:
       pred=pred.reshape(-1,16);target=target.reshape(-1,16);dy=target[:,pair[0]]-target[:,pair[1]];ds=pred[:,pair[0]]-pred[:,pair[1]]
       weight=dy.abs();assert float(weight.sum())>0
       loss=(weight*F.softplus(-dy.sign()*ds)).sum()/weight.sum()
      opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
     traincurve.append(dict(epoch=epoch,loss=float(np.mean(losses))))
     if epoch in [5,10,15,20]:
      checkpoint=f'{name}-e{epoch:02d}'
      torch.save(dict(kind=kind,seed=seed,objective=objective,epoch=epoch,scale=scale,state_dict={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}),RUN/(checkpoint+'.pt'))
      assert {id(v) for v in m.parameters()}=={id(v) for g in opt.param_groups for v in g['params']}
      result=evaluate(checkpoint,m,recv,ck['kind'],tiles,images,rows,ii,vx,vp,vy);result.update(model=kind,objective=objective,seed=seed,epoch=epoch)
      records.append(result);ms.save(RUN/'validation-summary.json',dict(results=records,complete=len(records)==24*len(LOSSES)));ms.emit('checkpoint_evaluated',**{k:v for k,v in result.items() if k!='first_tiles'})
    history.append(dict(model=name,history=traincurve));ms.save(RUN/'training-summary.json',history)
 selected={}
 for kind in ['fp32','bnn']:
  for objective in LOSSES:
   candidates=[r for r in records if r['model']==kind and r['objective']==objective];feasible=[r for r in candidates if r['fp']<=2]
   selected[f'{kind}-{objective}']=dict(huber=min(candidates,key=lambda r:(r['validation_huber'],r['checkpoint']))['checkpoint'],
    progressive=min(feasible,key=lambda r:(r['capped_mean_tile'],r['checkpoint']))['checkpoint'] if feasible else None,feasible=len(feasible))
 ms.save(RUN/'selection-freeze.json',dict(selected=selected,fp_budget=2,reference='old-bnn-s2420; audit validation 29/48 TP,2/48 FP,181.47917 capped tiles',test_access=False))
 ms.emit('complete',models=6*len(LOSSES),checkpoints=24*len(LOSSES),prefixes=24*len(LOSSES)*96*256,test_access=False)
if __name__=='__main__':main()
