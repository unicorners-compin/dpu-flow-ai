#!/usr/bin/env python3
"""Paired repeated-context targets and equal-step MSE learning diagnosis."""
import argparse, ctypes, hashlib, io, json, os, shutil, subprocess, time, zipfile
from pathlib import Path
KEY = 'scorer-context-20261024'
os.environ['MODEL_STUDY_RUN'] = KEY
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import spearmanr
from PIL import Image, ImageOps
import model_selection as ms
from repair_obstacle_receiver import make, inp, logits
from export_scorer_family import export
ROOT, RUN, RAM = ms.ROOT, ms.RUN, ms.RAM
BASE = RUN.parent
OLD = BASE / 'obstacle-model-selection-20261021'
ALIGNED = BASE / 'weak-link-alignment-20261023'
AUDIT = BASE / 'scorer-training-audit-20261023'
read = lambda p: json.loads(p.read_text())

def balanced(rows, split, count):
    used, ids, counts = set(), [], [0, 0]
    for r in sorted(rows, key=lambda r: hashlib.sha256(('context-v1:' + r['relative_path']).encode()).hexdigest()):
        if r['split'] != split or r['cluster'] in used or counts[r['label']] == count // 2:
            continue
        used.add(r['cluster']); ids.append(r['index']); counts[r['label']] += 1
    assert counts == [count // 2] * 2, counts
    return ids

def prepare():
    RUN.mkdir(parents=True, exist_ok=True); RAM.mkdir(exist_ok=True)
    assert not (RUN / 'config.json').exists()
    rows = [r for r in read(OLD / 'selection.json') if r['split'] != 'test']
    assert len(rows) == 608 and all(r['index'] == i for i, r in enumerate(rows))
    groups = {}
    for r in rows: assert groups.setdefault(r['cluster'], r['split']) == r['split']
    source = read(OLD / 'dataset-receipt.json')
    archive = RAM / 'source.zip'
    subprocess.run(['compin-data', 'minio', 'get', source['object'], str(archive)], check=True)
    assert ms.sha(archive) == source['sha256']
    images = np.lib.format.open_memmap(RAM / 'images.npy', mode='w+', dtype=np.uint8, shape=(608, 256, 256, 3))
    with zipfile.ZipFile(archive) as z:
        for i, r in enumerate(rows):
            x = np.asarray(ImageOps.pad(Image.open(io.BytesIO(z.read(r['relative_path']))).convert('RGB'), (256,256), method=Image.Resampling.BILINEAR, color=(0,0,0)))
            assert hashlib.sha256(x.tobytes()).hexdigest() == r['canvas_sha256']; images[i] = x
    images.flush(); ms.save(RUN / 'selection.json', rows)
    shutil.copy2(ALIGNED / 'receiver.pt', RUN / 'receiver.pt')
    cfg = dict(run_id=KEY, commit=subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip(), source=source,
        receiver=read(ALIGNED / 'config.json')['receiver'], images_sha256=ms.sha(RAM / 'images.npy'),
        selection_sha256=ms.sha(RUN/'selection.json'), teacher_ids={s:balanced(rows,s,n) for s,n in [('train',128),('val',32)]},
        contexts=32, candidates=16, coverage=[.0625,.125,.25,.5], seeds=ms.SEEDS, families=['bnn','fp32'],
        objectives=['sample','mean'], steps=200, batch=512, lr=.001, weight_decay=.0001, threshold=.8,
        test_access=False, gpu=1, purpose='paired-context supervision and learning diagnosis',
        plan_sha256=ms.sha(ROOT/'docs/scorer-context-plan-20261024.md'))
    assert ms.sha(RUN/'receiver.pt') == cfg['receiver']['sha256']
    ms.save(RUN/'config.json', cfg); ms.emit('prepared', teacher_images=160, validation_images=96)

def receiver():
    ck = torch.load(RUN/'receiver.pt', map_location='cpu', weights_only=True)
    m = make(ck['kind'], False); m.load_state_dict(ck['state_dict']); return m.eval(), ck['kind']

def mask_pixels(a):
    return torch.from_numpy(a.reshape(-1,1,16,16)).cuda().repeat_interleave(16,2).repeat_interleave(16,3)

@torch.no_grad()
def targets():
    cfg = read(RUN/'config.json'); rows, images = ms.data(); m, kind = receiver()
    for split, ids in cfg['teacher_ids'].items():
        path = RUN / f'paired-{split}.npz'; assert not path.exists()
        gains, candidates, contexts, probabilities = [], [], [], []
        for ordinal, i in enumerate(ids):
            rng = np.random.default_rng(20261024+i*1000)
            sel = np.array([(y*4+int(rng.integers(4)))*16+z*4+int(rng.integers(4)) for y in range(4) for z in range(4)])
            x = ms.tensor(images[i:i+1]); gg, mm, pp = [], [], []
            for k in range(32):
                masks = np.repeat((rng.random((1,256)) < cfg['coverage'][k%4]),17,axis=0)
                masks[:,sel] = False; masks[np.arange(1,17),sel] = True
                assert np.all((masks[1:].astype(int)-masks[0]).sum(1)==1)
                zz = logits(m, inp(x, mask_pixels(masks), kind))
                ce = F.cross_entropy(zz, torch.full((17,),rows[i]['label'],device='cuda'),reduction='none')
                gg.append((ce[0]-ce[1:]).cpu().numpy()); mm.append(np.packbits(masks[0])); pp.append(zz.softmax(1)[:,1].cpu().numpy())
            gains.append(gg); candidates.append(sel); contexts.append(mm); probabilities.append(pp)
            if ordinal%16==0: ms.emit('teacher_targets', split=split, done=ordinal+1, total=len(ids))
        np.savez(path, indices=ids, tiles=candidates, gains=np.array(gains), contexts=contexts, probabilities=probabilities,
                 labels=[rows[i]['label'] for i in ids], coverage=np.tile(cfg['coverage'],8))
    ms.emit('targets_complete', predictions=87040, labels=81920)

def corr(a,b):
    return float(spearmanr(a,b).statistic) if np.ptp(a)>1e-10 and np.ptp(b)>1e-10 else None

def avg(vals):
    a=[v for v in vals if v is not None]; return float(np.mean(a)) if a else None

def audit():
    out={}
    for split in ['train','val']:
        z=np.load(RUN/f'paired-{split}.npz'); g=z['gains'].astype(np.float64); rows=[]
        for j,i in enumerate(z['indices']):
            v=g[j]; rec=dict(index=int(i),label=int(z['labels'][j]),mean=v.mean(0).tolist(),se=(v.std(0,ddof=1)/np.sqrt(32)).tolist(),splits={})
            for k in [8,16,32]:
                a=np.arange(k).reshape(-1,4)[::2].flatten(); b=np.arange(k).reshape(-1,4)[1::2].flatten()
                ma,mb=v[a].mean(0),v[b].mean(0); da=ma[:,None]-ma[None,:]; db=mb[:,None]-mb[None,:]
                dif=v[:k,:,None]-v[:k,None,:]; se=dif.std(0,ddof=1)/np.sqrt(k)
                pairs=np.triu(np.ones((16,16),bool),1); stable=pairs&(np.abs(dif.mean(0))>2*se)
                rec['splits'][str(k)]=dict(spearman=corr(ma,mb),non_tie_pairs=int(stable.sum()),
                    non_tie_agreement=float((da[stable]*db[stable]>0).mean()) if stable.any() else None)
            rec['coverage_half_correlations']=[corr(v[c:c+16:4].mean(0),v[c+16::4].mean(0)) for c in range(4)]
            rows.append(rec)
        stats={}
        for label in ['all',0,1]:
            rr=[r for r in rows if label=='all' or r['label']==label]; stats[str(label)]={}
            for k in ['8','16','32']:
                vals=[r['splits'][k]['spearman'] for r in rr]; valid=np.array([v for v in vals if v is not None])
                rng=np.random.default_rng(2419); boots=np.mean(rng.choice(valid,(2000,len(valid)),replace=True),1)
                stats[str(label)][k]=dict(mean_spearman=float(valid.mean()),ci95=np.quantile(boots,[.025,.975]).tolist(),
                    valid_images=len(valid),non_tie_agreement=avg([r['splits'][k]['non_tie_agreement'] for r in rr]))
        out[split]=dict(images=rows,statistics=stats,mean_absolute_gain=float(abs(g).mean()),
            mean_context_std=float(g.std(1,ddof=1).mean()),mean_tile_mean_std=float(g.mean(1).std(1).mean()))
    ms.save(RUN/'target-audit.json',out);ms.emit('audit_complete',statistics={s:out[s]['statistics']['all'] for s in out})

def train():
    cfg=read(RUN/'config.json'); rows,images=ms.data();tt=ms.split_tiles(np.asarray(images));sets={}
    scale=max(float(np.load(RUN/'paired-train.npz')['gains'].std()),1e-6)
    for split in ['train','val']:
        z=np.load(RUN/f'paired-{split}.npz');ids=np.repeat(z['indices'],16);tids=z['tiles'].flatten()
        x=ms.tensor(tt[ids,tids]);p=ms.positions(tids);y=torch.tensor(z['gains'].transpose(0,2,1).reshape(-1,32)/scale,device='cuda')
        sets[split]=(x,p,y)
    x,p,y=sets['train'];vx,vp,vy=sets['val'];reports=[];checks=[]
    for seed in cfg['seeds']:
        for kind in cfg['families']:
            for objective in cfg['objectives']:
                name=f'{kind}-{objective}-s{seed}';torch.manual_seed(seed);m=ms.Scorer(kind).cuda()
                opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay']);rng=np.random.default_rng(seed);crng=np.random.default_rng(seed+10000)
                # Exact all-context objective vs averaged-target gradient, same predictions.
                pred=m(x[:64],p[:64]);expanded=((pred[:,None]-y[:64])**2).mean();meanloss=F.mse_loss(pred,y[:64].mean(1))
                ga=torch.autograd.grad(expanded,tuple(m.parameters()),retain_graph=True);gb=torch.autograd.grad(meanloss,tuple(m.parameters()))
                err=max(float((a-b).abs().max()) for a,b in zip(ga,gb));identity=float(abs(expanded-meanloss-y[:64].var(1,unbiased=False).mean()))
                assert err<1e-4 and identity<1e-5,(err,identity)
                checks.append(dict(model=name,gradient_error=err,objective_identity_error=identity))
                curve=[];start=time.monotonic()
                for step in range(cfg['steps']+1):
                    if step%25==0:
                        m.eval()
                        with torch.no_grad():
                            pr=m(x,p);vpr=m(vx,vp)
                            curve.append(dict(step=step,train_mean_mse=float(F.mse_loss(pr,y.mean(1))),val_mean_mse=float(F.mse_loss(vpr,vy.mean(1))),
                                train_within_spearman=avg([corr(a,b) for a,b in zip(pr.cpu().numpy().reshape(-1,16),y.mean(1).cpu().numpy().reshape(-1,16))]),
                                val_within_spearman=avg([corr(a,b) for a,b in zip(vpr.cpu().numpy().reshape(-1,16),vy.mean(1).cpu().numpy().reshape(-1,16))])))
                    if step==cfg['steps']:break
                    m.train();ix=torch.tensor(rng.integers(len(y),size=cfg['batch']),device='cuda');ci=torch.tensor(crng.integers(32,size=cfg['batch']),device='cuda')
                    target=y[ix].mean(1) if objective=='mean' else y[ix,ci]
                    loss=F.mse_loss(m(x[ix],p[ix]),target);opt.zero_grad();loss.backward();opt.step()
                m.eval();torch.save(dict(kind=kind,seed=seed,objective=objective,scale=scale,steps=cfg['steps'],state_dict={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}),RUN/(name+'.pt'))
                export(m,RUN/(name+'.bin'))
                reports.append(dict(model=name,kind=kind,seed=seed,objective=objective,curve=curve,seconds=time.monotonic()-start,sha256=ms.sha(RUN/(name+'.pt'))))
                ms.save(RUN/'training-summary.json',reports);ms.emit('model_trained',model=name,**curve[-1])
    ms.save(RUN/'mse-equivalence.json',dict(complete=True,checks=checks));ms.emit('training_complete',models=len(reports))

def native_scores(path,raw,tids):
    lib=ctypes.CDLL(str(ROOT/'build/scorer_family.so'));lib.family_open.argtypes=[ctypes.c_char_p];lib.family_open.restype=ctypes.c_void_p
    lib.family_batch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint];lib.family_close.argtypes=[ctypes.c_void_p]
    h=lib.family_open(str(path).encode());assert h;out=np.empty(len(raw),np.float32)
    try:lib.family_batch(h,raw.ctypes.data,tids.ctypes.data,out.ctypes.data,len(raw))
    finally:lib.family_close(h)
    assert np.isfinite(out).all();return out

@torch.no_grad()
def evaluate():
    rows,images=ms.data();ids=np.array([i for i,r in enumerate(rows) if r['split']=='val']);labels=np.array([rows[i]['label'] for i in ids]);tt=ms.split_tiles(np.asarray(images))
    raw=np.ascontiguousarray(tt[ids].reshape(-1,768));tids=np.tile(np.arange(256,dtype=np.uint32),len(ids));m,kind=receiver()
    baseline=np.load(AUDIT/'old-bnn-s2420-validation-prefixes.npz');assert np.array_equal(ids,baseline['indices']) and np.array_equal(labels,baseline['labels'])
    full=baseline['probabilities'][:,-1];records=[];checks=[];examples=[];(RUN/'web').mkdir(exist_ok=True)
    names=[r['model'] for r in read(RUN/'training-summary.json')]+['Reference','Raster','Random-s3101']
    for name in names:
        if name in ['Reference','Raster','Random-s3101']:
            source=AUDIT/(('old-bnn-s2420' if name=='Reference' else name)+'-validation-prefixes.npz');z=np.load(source)
            assert np.array_equal(ids,z['indices']) and np.array_equal(labels,z['labels']);order,pp=z['orders'],z['probabilities'];shutil.copy2(source,RUN/(name+'-prefixes.npz'))
        else:
            ck=torch.load(RUN/(name+'.pt'),map_location='cpu',weights_only=True);sc=ms.Scorer(ck['kind']).cuda().eval();sc.load_state_dict(ck['state_dict'])
            scores=native_scores(RUN/(name+'.bin'),raw,tids)
            gpu=torch.cat([sc(ms.tensor(raw[k:k+512].reshape(-1,16,16,3)),ms.positions(tids[k:k+512])) for k in range(0,len(raw),512)]).cpu().numpy()
            err=float(abs(gpu-scores).max());assert err<1e-4,err
            order=np.argsort(-scores.reshape(-1,256),axis=1,kind='stable');pp=np.empty((len(ids),256),np.float32)
            for j,i in enumerate(ids):
                x=ms.tensor(images[i:i+1]);masks=np.arange(1,257)[:,None]>np.argsort(order[j])[None,:]
                for k in range(0,256,64):pp[j,k:k+64]=logits(m,inp(x,mask_pixels(masks[k:k+64]),kind)).softmax(1)[:,1].cpu().numpy()
            checks.append(dict(model=name,export_max_error=err,tiles=len(raw),full_probability_error=float(abs(pp[:,-1]-full).max())))
            np.savez(RUN/(name+'-prefixes.npz'),orders=order,probabilities=pp,indices=ids,labels=labels)
        assert np.isfinite(pp).all() and float(abs(pp[:,-1]-full).max())<1e-5
        hit=pp>.8;first=np.where(hit.any(1),hit.argmax(1)+1,257);pos=labels==1;det=pos&(first<=256)
        r=dict(model=name,tp=int(det.sum()),fp=int(((~pos)&(first<=256)).sum()),positive=int(pos.sum()),negative=int((~pos).sum()),
            capped_mean_tile=float(first[pos].mean()),median_first_tile=float(np.median(first[det])) if det.any() else None,
            coverage={str(k):int((pos&(first<=k)).sum()) for k in [16,32,64,128,192,256]},first_tiles=first.tolist())
        records.append(r);ms.save(RUN/'validation-summary.json',dict(complete=len(records)==len(names),results=records,indices=ids.tolist(),labels=labels.tolist()))
        ms.emit('evaluated',**{k:v for k,v in r.items() if k!='first_tiles'})
        for label in [0,1]:
            j=int(np.flatnonzero(labels==label)[0]);i=int(ids[j]);Image.fromarray(images[i]).save(RUN/'web'/f'input-{i}.png')
            examples.append(dict(model=name,index=i,label=label,image=f'/research-assets/{KEY}/input-{i}.png',order=order[j].tolist(),probabilities=pp[j].tolist(),first_tile=int(first[j])))
    ms.save(RUN/'showcase.json',examples);ms.save(RUN/'correctness-check.json',dict(complete=True,checks=checks,receiver_sha256=ms.sha(RUN/'receiver.pt'),test_access=False))
    ref=next(r for r in records if r['model']=='Reference');feasible=[r for r in records[:12] if r['fp']<=ref['fp'] and r['tp']>=ref['tp'] and r['capped_mean_tile']<ref['capped_mean_tile']]
    ms.save(RUN/'selection-freeze.json',dict(selected=min(feasible,key=lambda r:(r['capped_mean_tile'],r['model']))['model'] if feasible else None,feasible=len(feasible),reference=ref,scope='adaptive validation diagnostic'))
    ms.emit('complete',models=12,prefixes=294912,policies=15,test_access=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','targets','audit','train','evaluate']);a=p.parse_args()
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    globals()[a.phase]()
if __name__=='__main__':main()
