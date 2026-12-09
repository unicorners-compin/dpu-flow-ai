"""Read-only M0--M6 tables from verified physical batch summaries.
Missing modules are reported, never filled with simulated measurements.
"""
import argparse,csv,hashlib,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/issue-24/artifacts/tilenic-redesign-20261106'

def require(ok,message):
    if not ok:raise ValueError(message)
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def outside(output,source):
    require(not Path(output).resolve().is_relative_to(Path(source).resolve()),'Output must be outside original run')

def stage1_batches(work,complete=False):
    """Capture only fully verified/restored batches; retain incomplete list."""
    freeze=read(work/'freeze.json');records=[];pending=[]
    for index,b in enumerate(freeze['batches']):
        key=f'{b["stage"]}-{b["rate"]}-{index:03d}-{b["name"]}';directory=work/key;p=directory/'summary.json';r=directory/'restoration.json'
        if not p.exists() or not r.exists():pending.append(key);continue
        stamps={x:(x.stat().st_size,x.stat().st_mtime_ns) for x in (p,r)}
        s=read(p);restore=read(r)
        require(all((x.stat().st_size,x.stat().st_mtime_ns)==v for x,v in stamps.items()),'Batch changed during capture '+key)
        require(s.get('passed') is True and s.get('restored') is True and restore.get('restored') is True,'Unverified/unrestored summary '+key)
        require(s['physical_frames']==len(s['rows'])==len(b['cases']) and s['all_post_frame_reference_tiles']==256*len(b['cases']),'Batch frame/reference count '+key)
        require(len({x['frame'] for x in s['rows']})==len(s['rows']),'Duplicate frame '+key)
        for case,row in zip(b['cases'],s['rows']):
            require(all(row[k]==v for k,v in case.items()) and row['reference_tiles']==256,'Frozen case/reference identity '+key)
            validate_row(row)
        records.append(dict(module=b['stage'].upper(),batch_id=key,service=str(b['rate']),percent=0,method=b['name'],rows=s['rows'],queue_summary=[],cpu_summary=None,source=str(p),source_sha256=digest(p),restoration_sha256=digest(r)))
    if complete:
        require(not pending and len(records)==75,'Stage1 missing batches')
        c=read(work/'complete.json');require(c.get('passed') is True and c.get('physical_frames')==3888 and c.get('batches')==75,'Stage1 complete mismatch')
        require(sum(len(r['rows']) for r in records)==3888,'Stage1 physical frame mass balance')
    return records,pending

def validate_row(row):
    require(type(row['alarm']) is bool and row['label'] in (0,1),'Invalid decision/label')
    if row['alarm']:require(row['warning_ms'] is not None and math.isfinite(row['warning_ms']) and row['warning_ms']>=0,'Missing/invalid alarm time')
    else:require(row['warning_ms'] is None,'Miss has invented warning time')
    require(math.isfinite(row['completion_ms']) and row['completion_ms']>=0,'Invalid completion time')

def stage23_batches(work):
    plan=read(work/'freeze.json');records=[];pending=[]
    for b in plan['batches']:
        p=work/'executions'/b['batch_id']/'summary.json';r=p.parent/'restoration.json'
        if not p.exists() or not r.exists():pending.append(b['batch_id']);continue
        s=read(p);require(s.get('passed') is True and read(r).get('restored') is True,'Unverified Stage23 batch')
        require(s.get('freeze_sha256')==digest(work/'freeze.json') and s.get('batch_id')==b['batch_id'] and s['frames']==len(s['rows'])==len(b['cases']),'Stage23 identity/count mismatch')
        for case,row in zip(b['cases'],s['rows']):
            require(all(row[k]==case[k] for k in ('frame','cluster','label')),'Stage23 case mismatch');validate_row(row)
        c=b['cases'][0];method=b['method']
        if b['module']=='M3':method+='-'+{0:'UDP',1:'SR-OOO',2:'SR-HOL'}[c['mode']]
        if b['module']=='M5':method+='-'+('Host' if c['host'] else 'DPU')
        if b['module']=='M6':method+='-'+{0:'FIFO-tail',1:'Priority-tail',2:'Priority-pushout'}[c['queue_policy']]
        records.append(dict(module=b['module'],batch_id=b['batch_id'],service=b['service'],percent=c['percent'],capacity=c['capacity'],method=method,rows=s['rows'],cpu_summary=s['cpu_summary'],queue_summary=s['queue_summary'],source=str(p),source_sha256=digest(p),restoration_sha256=digest(r)))
    return records,pending

def wilcoxon_exact(differences):
    """Two-sided conditional signed-rank test; ties use average ranks, zeros removed.
    Exact random-sign distribution is computed by integer dynamic programming.
    """
    values=np.asarray(differences,dtype=float);require(np.isfinite(values).all(),'Nonfinite signed differences');values=values[values!=0]
    if not len(values):return dict(n_nonzero=0,w_min=0.,p_two_sided=1.,method='exact conditional sign distribution; zeros removed')
    order=np.argsort(np.abs(values));ranks=np.empty(len(values),int);i=0
    while i<len(values):
        j=i+1
        while j<len(values) and abs(values[order[j]])==abs(values[order[i]]):j+=1
        ranks[order[i:j]]=i+1+j;i=j # twice the average of ranks i+1 through j
    counts=[1]+[0]*int(ranks.sum());used=0
    for w in ranks:
        w=int(w)
        for total in range(used,-1,-1):counts[total+w]+=counts[total]
        used+=w
    observed=int(ranks[values>0].sum());lo=sum(counts[:observed+1]);hi=sum(counts[observed:]);p=min(1.,2*min(lo,hi)/(1<<len(values)))
    return dict(n_nonzero=len(values),w_min=min(observed,used-observed)/2,p_two_sided=p,method='exact conditional sign distribution; tied average ranks; zeros removed')

def mcnemar_exact(a,b):
    require(len(a)==len(b),'McNemar pair count');n01=sum(not x and y for x,y in zip(a,b));n10=sum(x and not y for x,y in zip(a,b));n=n01+n10
    return dict(n01=n01,n10=n10,p_two_sided=min(1.,2*sum(math.comb(n,i) for i in range(min(n01,n10)+1))/(1<<n)) if n else 1.)

def paired_bootstrap(differences,units,seed,repetitions=10000):
    require(repetitions==10000,'Publication protocol requires 10000 paired bootstrap draws')
    d=np.asarray(differences,float);require(len(d)>0 and len(d)==len(units) and np.isfinite(d).all(),'Invalid paired bootstrap inputs')
    groups=[np.flatnonzero(np.asarray(units)==u) for u in sorted(set(units))];rng=np.random.default_rng(seed);means=[];medians=[]
    if all(len(g)==1 for g in groups):
        for start in range(0,repetitions,256):
            sampled=d[rng.integers(0,len(d),(min(256,repetitions-start),len(d)))];means.extend(sampled.mean(1));medians.extend(np.median(sampled,axis=1))
    else:
        for _ in range(repetitions):
            sample=d[np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])];means.append(float(sample.mean()));medians.append(float(np.median(sample)))
    return dict(mean=float(d.mean()),median=float(np.median(d)),mean_ci95=list(map(float,np.percentile(means,[2.5,97.5]))),median_ci95=list(map(float,np.percentile(medians,[2.5,97.5]))),bootstrap_draws=repetitions,bootstrap_units=len(groups),bootstrap_seed=seed)

def panel_key(record):return (record['module'],record['service'],record['percent'],record.get('capacity',0))
def descriptive(record,horizon=20000):
    rows=record['rows'];pos=[r for r in rows if r['label']==1];neg=[r for r in rows if r['label']==0];tp=[r['warning_ms'] for r in pos if r['alarm']];j=[min(r['warning_ms'],horizon) if r['alarm'] else horizon for r in pos]
    result={k:record.get(k) for k in ('module','batch_id','service','percent','capacity','method')};result.update(frames=len(rows),positive=len(pos),negative=len(neg),tp=len(tp),fn=len(pos)-len(tp),fp=sum(r['alarm'] for r in neg),tn=sum(not r['alarm'] for r in neg),tp_mean_ms=float(np.mean(tp)) if tp else None,tp_median_ms=float(np.median(tp)) if tp else None,tp_p90_ms=float(np.percentile(tp,90)) if tp else None,j20_mean_ms=float(np.mean(j)) if j else None,j20_median_ms=float(np.median(j)) if j else None,pos_median_ms=float(np.median(j)) if j else None)
    tile_field='tiles' if record['module'] in ('M0','M1') else 'deliveries'
    required=(tile_field,) if tile_field=='tiles' else ('deliveries','transmitted_ranks')
    for row in rows:
        require(all(type(row.get(k)) is int and 0<=row[k]<=256 for k in required),'Missing/invalid tile-count field for '+record['module'])
    positives_detected=[r for r in pos if r['alarm']]
    result.update(pos_tiles_mean=float(np.mean([r[tile_field] for r in pos])) if pos else None,tp_tiles_mean=float(np.mean([r[tile_field] for r in positives_detected])) if positives_detected else None,tiles_mean_basis=tile_field)
    # Stage2/3 preserve both receiver delivery and sender rank counts, even at zero.
    for field in ('deliveries','transmitted_ranks'):
        result['pos_'+field+'_mean']=float(np.mean([r[field] for r in pos])) if pos and tile_field!='tiles' else None
        result['tp_'+field+'_mean']=float(np.mean([r[field] for r in positives_detected])) if positives_detected and tile_field!='tiles' else None
    for deadline in (50,100,500,1000,2000,4000):result[f'tp_by_{deadline}ms']=sum(t<=deadline for t in tp)
    for field in ('completion_ms','host_score_cpu_ns','host_score_wall_ns','worker_score_cpu_ns','window0_ready_ns','reference_check_ns'):
        present=[r[field] for r in rows if r.get(field) is not None];result[field+'_mean']=float(np.mean(present)) if present else None
    for key in ('tail','pushout','committed','cancelled','offered','admitted'):result['queue_'+key]=sum(q[key] for q in record['queue_summary']) if record['queue_summary'] else None
    return result

def comparisons(records):
    panels=defaultdict(list);result=[]
    for r in records:panels[panel_key(r)].append(r)
    for panel,entries in sorted(panels.items()):
        for i,a in enumerate(entries):
            for b in entries[i+1:]:
                aa={r['cluster']:r for r in a['rows']};bb={r['cluster']:r for r in b['rows']};require(len(aa)==len(a['rows']) and len(bb)==len(b['rows']),'Repeated source must be collapsed explicitly, not treated independently')
                shared=sorted(set(aa)&set(bb));require(all(aa[k]['label']==bb[k]['label'] for k in shared),'Paired labels differ');pos=[k for k in shared if aa[k]['label']==1];neg=[k for k in shared if aa[k]['label']==0]
                if not pos:continue
                d=[(min(aa[k]['warning_ms'],20000) if aa[k]['alarm'] else 20000)-(min(bb[k]['warning_ms'],20000) if bb[k]['alarm'] else 20000) for k in pos]
                if panel[0]=='M6':require(all(aa[k]['episode']==bb[k]['episode'] for k in shared),'Episode pairing differs')
                units=[str(aa[k]['episode']) if panel[0]=='M6' else k for k in pos];identity='|'.join(map(str,panel))+'|'+a['method']+'|'+b['method'];seed=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'big');stats=paired_bootstrap(d,units,seed)
                common=[k for k in pos if aa[k]['alarm'] and bb[k]['alarm']]
                d_common=[aa[k]['warning_ms']-bb[k]['warning_ms'] for k in common]
                units_common=[str(aa[k]['episode']) if panel[0]=='M6' else k for k in common]
                common_tp_stats=dict(paired_bootstrap(d_common,units_common,seed^1),wilcoxon=wilcoxon_exact(d_common)) if common else None
                result.append(dict(module=panel[0],service=panel[1],percent=panel[2],capacity=panel[3],a=a['method'],b=b['method'],difference='a minus b; all-positive J20 milliseconds',paired_positive=len(pos),paired_negative=len(neg),**stats,wilcoxon=wilcoxon_exact(d),mcnemar_detection=mcnemar_exact([aa[k]['alarm'] for k in pos],[bb[k]['alarm'] for k in pos]),mcnemar_false_alarm=mcnemar_exact([aa[k]['alarm'] for k in neg],[bb[k]['alarm'] for k in neg]),common_success_pairs=len(common),common_tp_stats=common_tp_stats,a_faster_on_common_tp=sum(aa[k]['warning_ms']<bb[k]['warning_ms'] for k in common),b_faster_on_common_tp=sum(bb[k]['warning_ms']<aa[k]['warning_ms'] for k in common),a_faster_on_all_pos=sum(v<0 for v in d),b_faster_on_all_pos=sum(v>0 for v in d),common_success_mean_difference_ms=float(np.mean([aa[k]['warning_ms']-bb[k]['warning_ms'] for k in common])) if common else None))
    return result

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w') as f:
        if not keys:f.write('status\nnot_yet_available\n');return
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader()
        for r in rows:writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})

def generate(stage1,stage23,output):
    outside(output,stage1)
    for work in stage23:outside(output,work)
    require(not output.exists(),'Never overwrite statistics output');output.mkdir(parents=True)
    records,pending=stage1_batches(stage1);missing={'Stage1':pending}
    for work in stage23:
        r,p=stage23_batches(work);records.extend(r);missing[str(work)]=p
    require(records,'No verified completed batches')
    summary=[descriptive(r) for r in records];pairs=comparisons(records);cross=[];groups=defaultdict(list)
    for p in pairs:
        if p['service'].isdigit():groups[(p['module'],p['percent'],p['capacity'],p['a'],p['b'])].append(p)
    for key,rows in groups.items():
        rows.sort(key=lambda p:int(p['service']))
        for lo,hi in zip(rows,rows[1:]):
            if lo['mean']*hi['mean']<0:cross.append(dict(module=key[0],percent=key[1],capacity=key[2],a=key[3],b=key[4],low_bps=int(lo['service']),high_bps=int(hi['service']),low_difference_ms=lo['mean'],high_difference_ms=hi['mean'],meaning='Observed mean-sign reversal bracket; no interpolated crossing or significance claim'))
    write_csv(output/'all-frames.csv',[dict(module=r['module'],batch_id=r['batch_id'],service=r['service'],method=r['method'],percent=r['percent'],**row) for r in records for row in r['rows']]);write_csv(output/'all-batches.csv',summary);write_csv(output/'paired-comparisons.csv',pairs);write_csv(output/'rate-crossovers.csv',cross)
    for module,name in [('M0','pilot'),('M1','static-rates'),('M2','dynamic-traces'),('M3','ge-arq-hol-ooo'),('M4','collision62'),('M5','host-dpu-placement'),('M6','four-frame-queue')]:
        write_csv(output/(name+'.csv'),[r for r in summary if r['module']==module]);write_csv(output/(name+'-paired.csv'),[r for r in pairs if r['module']==module])
    metadata=dict(module_status={m:('verified batches available' if any(r['module']==m for r in records) else 'no verified batch supplied; pending') for m in ('M0','M1','M2','M3','M4','M5','M6')},passed=True,classification='review',scope='Previously verified physical batches only; no new inference or physical traffic',physical_frames=sum(len(r['rows']) for r in records),completed_batches=len(records),pending=missing,horizon_ms=20000,bootstrap_draws=10000,bootstrap_unit='source cluster; M6 resamples whole four-frame episodes',wilcoxon='exact conditional random-sign distribution, tied average ranks and zeros removed',mcnemar='exact two-sided binomial discordant-pair test',multiplicity='unadjusted exploratory p values; no significant-only filtering',sources=[{k:r[k] for k in ('batch_id','source','source_sha256','restoration_sha256')} for r in records],tables=summary,pairs=pairs,crossovers=cross)
    save(output/'summary.json',metadata);return metadata
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage1',type=Path,default=BASE/'stage1-attempt04');p.add_argument('--stage23',type=Path,action='append',default=[]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();s=generate(a.stage1,a.stage23,a.output);print(json.dumps({k:s[k] for k in ('completed_batches','physical_frames','pending')},ensure_ascii=False))
