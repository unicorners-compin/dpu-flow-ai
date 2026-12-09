"""Freeze6780 cases; explicit later --execute uses reversible v2 DPU leases.
Import and --prepare-only never access hardware or load an inference model.
"""
import argparse,ctypes,hashlib,json,os,shlex,struct,subprocess,time,zlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from tilenic_stage2_wire import SUBMIT,HOST_SCORE,READY,encode,header,decode,require
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'results/issue-24/artifacts/tilenic-redesign-20261106'
PREP=PARENT/'stage2-cpu-20261106'
FROZEN=ROOT/'results/issue-24/artifacts/tilenic-redesign-20261106/stage1-attempt04/freeze.json'
SOURCES=['src/r_socket_wire_v2.h','src/tilenic_stage2_io.h','src/tilenic_stage2_common.h','src/tilenic_stage2_dispatch.h','src/tilenic_stage2_dpu.c','src/tilenic_stage2_relay.c','src/tilenic_trace_service.h','src/tilenic_loss_arq.h','src/tilenic_queue_overflow.h','src/tilenic_schedule.h','src/tilenic_model_identity.h','src/scorer_family.c','src/scorer_family.h','src/scorer_family_api.c','src/pipeline_dispatch.h','src/otx2_legacy_msix.c']
SOURCES += ['scripts/run_tilenic_redesign_stage2.py','scripts/tilenic_stage2_wire.py','scripts/tilenic_stage2_receiver.py','scripts/tilenic_stage2_runtime_audit.py','scripts/tilenic_stage2_physical.py','scripts/tilenic_stage2_lifecycle.py','scripts/build_tilenic_stage2_dpdk.py','scripts/launch_tilenic_redesign_stage2.py']
FIRE=ROOT/'results/issue-24/artifacts/model-selection-20261021'
MODELS={'fp32':'fp32-s2419','int8':'int8-s2419','bnn':'bnn-s2419','dw':'depthwise_int8-s2419'}
METHODS={'BNN-w256':('bnn',0),'DW-INT8-w256':('dw',0),'FP32-w256':('fp32',0),'INT8-w256':('int8',0),'BNN-Raster-w16':('bnn',3),'BNN-Strided-w16':('bnn',4),'BNN-Preemptive-w16-to-256':('bnn',5),'Raster':('bnn',1),'Center-Outward':('bnn',6),'Pixel-Heuristic-w256':('bnn',7),'Full':('bnn',2)}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def hash64(text):return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'big')
def protected():
    frozen=json.loads(FROZEN.read_text());require(all(sha(ROOT/p)==h for p,h in frozen['source_files'].items()),'Stage1 source changed');return dict(freeze_sha256=sha(FROZEN),files=frozen['source_files'])

def prepare(output,prepared=PREP):
    output.mkdir(parents=True,exist_ok=False);before=protected()
    fire=[r for r in json.loads((FIRE/'selection.json').read_text()) if r['split']=='test'];require(len(fire)==64 and Counter(r['label'] for r in fire)=={0:32,1:32},'fire cohort')
    require(sha(FIRE/'teacher.pt')=='99caaf0bc189f508a03a9a1b3e2f754c21bd69cc3fa727f3c28f6b2ea23210f4','fire receiver SHA');collision=json.loads((prepared/'collision62/freeze.json').read_text());require(sha(ROOT/collision['receiver']['path'])==collision['receiver']['sha256'],'collision receiver SHA');require(collision['counts']['distinct']==62,'collision cohort');obstacle=collision['samples'];traces=json.loads((prepared/'traces/manifest.json').read_text())
    trace_rows={row['trace_id']:row for row in traces['traces']};trace_paths={}
    (output/'traces').mkdir()
    for name,row in trace_rows.items():
        path=prepared/'traces'/row['path'];require(sha(path)==row['sha256'],'prepared trace hash');obj=json.loads(path.read_text());target=output/'traces'/(name+'.txt');target.write_text(f'TNTRACE2 {len(obj["rates_bps"])} {obj["bin_ns"]}\n'+'\n'.join(map(str,obj['rates_bps']))+'\n');trace_paths[name]=dict(path=str(target.resolve()),sha256=sha(target),source_sha256=row['sha256'])
    batches=[];job_id=0;run=(hash64('tilenic-redesign-20261106-stage23')&0xffffffff) or 1
    def add(module,method,service,percent=0,mode=0,host=0,qpolicy=-1,capacity=0,episode_rows=None):
        nonlocal job_id
        family,policy=METHODS[method];is_collision=module=='M4';samples=obstacle if is_collision else fire
        root=ROOT/'results/issue-24/artifacts/obstacle-model-selection-20261021' if is_collision else FIRE
        name=({'fp32':'fp32-s2421','int8':'int8-s2421','bnn':'bnn-s2420','dw':'depthwise_int8-s2421'} if is_collision else MODELS)[family];model=root/(name+'.bin');raw=model.read_bytes()
        if is_collision:expected=next(m for m in collision['models'] if m['model']==name)['sha256']
        else:expected=json.loads((FIRE/'physical-freeze.json').read_text())['weights'][name]
        require(hashlib.sha256(raw).hexdigest()==expected,'model freeze mismatch')
        key=f'{module}-{len(batches):03d}-{method}-{service}-p{percent}-mode{mode}-host{host}-q{qpolicy}-{capacity}';cases=[]
        ordered=episode_rows if episode_rows is not None else list(enumerate(samples))
        for frame,(sample_index,sample) in enumerate(ordered):
            cluster=sample['cluster'];phase=0 if service.isdigit() else (hash64(service+'\0'+cluster)%2901)*20000000
            episode=frame//4 if qpolicy>=0 else frame
            if qpolicy>=0:
                episode_clusters=sorted(r['cluster'] for _,r in ordered[episode*4:episode*4+4]);phase=0 if service.isdigit() else (hash64(service+'\0'+'|'.join(episode_clusters))%2901)*20000000
            cases.append(dict(job_id=job_id,frame=frame,image=sample_index,cluster=cluster,label=sample['label'],canvas_sha256=sample['canvas_sha256'],relative_path=sample['relative_path'],reference_index=sample.get('reference_index'),task=2 if is_collision else 1,run=run,session=(hash64(key+cluster)&0xffffffff) or 1,mode=mode,policy=policy,percent=percent,host=host,episode=episode,queue_policy=qpolicy,capacity=capacity,seed=hash64('GE241106\0'+cluster+'\0'+str(percent)),cluster_key=hash64(cluster),phase_ns=phase,full=method=='Full'));job_id+=1
        batches.append(dict(batch_id=key,module=module,method=method,service=service,rate_bps=int(service) if service.isdigit() else None,trace=trace_paths.get(service),model=dict(path=str(model.resolve()),sha256=expected,crc32=f'{zlib.crc32(raw):08x}',bytes=len(raw)),cases=cases))
    dynamic=['E1-250k','E2-1M','U1-3GPP-LOS','U2-3GPP-Obstructed']
    for service in dynamic:
        for method in ['BNN-w256','DW-INT8-w256','BNN-Raster-w16','BNN-Strided-w16','BNN-Preemptive-w16-to-256','Pixel-Heuristic-w256','Raster']:add('M2',method,service)
    for service,percentages in [('500000',[2,5,10,15]),('U2-3GPP-Obstructed',[10])]:
        for percent in percentages:
            for method,mode in [('BNN-w256',0),('BNN-Preemptive-w16-to-256',0),('Raster',0),('BNN-w256',1),('BNN-w256',2)]:add('M3',method,service,percent,mode)
    collision_methods=['FP32-w256','INT8-w256','BNN-w256','DW-INT8-w256','BNN-Strided-w16','BNN-Preemptive-w16-to-256','Center-Outward','Pixel-Heuristic-w256','Raster','Full']
    for service in ['100000','500000','U2-3GPP-Obstructed']:
        for method in collision_methods:add('M4',method,service)
    for method in ['BNN-w256','BNN-Preemptive-w16-to-256','Raster','Full']:add('M4',method,'500000',10)
    for service in ['500000','2000000']:
        for method in ['BNN-Raster-w16','BNN-w256']:
            for host in [0,1]:add('M5',method,service,host=host)
    positive=sorted([(i,r) for i,r in enumerate(fire) if r['label']==1],key=lambda pair:hash64(pair[1]['cluster']));negative=sorted([(i,r) for i,r in enumerate(fire) if r['label']==0],key=lambda pair:hash64(pair[1]['cluster']))
    episode_rows=[]
    for e in range(16):episode_rows.extend([positive[2*e],negative[2*e],positive[2*e+1],negative[2*e+1]])
    for service in ['500000','U2-3GPP-Obstructed']:
        for capacity in [64,256]:
            for qpolicy in [0,1,2]:add('M6','BNN-w256',service,qpolicy=qpolicy,capacity=capacity,episode_rows=episode_rows)
    counts=Counter()
    for b in batches:counts[b['module']]+=len(b['cases'])
    require(dict(counts)=={'M2':1792,'M3':1600,'M4':2108,'M5':512,'M6':768} and job_id==6780,'matrix count')
    for b in batches:
        file=output/(b['batch_id']+'.jobs');write_jobs(file,b['cases']);b['jobs_path']=str(file.resolve());b['jobs_sha256']=sha(file)
    freeze=dict(run_id='tilenic-redesign-20261106-stage23',status='prepared_not_executed',counts=dict(counts),total=job_id,batches=batches,protected_stage1=before,sources={p:sha(ROOT/p) for p in SOURCES},receiver_sha256={'fire':sha(FIRE/'teacher.pt'),'collision':collision['receiver']['sha256']},input_manifest_sha256={'collision':sha(prepared/'collision62/freeze.json'),'fire':sha(FIRE/'selection.json'),'traces':sha(prepared/'traces/manifest.json')},wire_header_bytes=32,data_wire_bytes=866,arq_rtt_ns=20000000,physical_execution_started=False)
    require(before==protected(),'Stage1 changed during preparation');(output/'freeze.json').write_text(json.dumps(freeze,indent=2)+'\n');return freeze

def write_jobs(path,cases):
    keys=['run','session','frame','task','mode','policy','percent','host','episode','queue_policy','capacity','seed','cluster_key','phase_ns']
    with Path(path).open('x') as f:
        for c in cases:f.write(' '.join(str(c[k]) for k in keys)+'\n')

def build_cpu(output):
    output.mkdir(parents=True,exist_ok=True);flags=['cc','-std=c11','-D_POSIX_C_SOURCE=200809L','-O2','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-ffp-contract=off']
    for app in ('tilenic_stage2_dpu','tilenic_stage2_relay'):
        cmd=flags+['src/'+app+'.c']+(['src/scorer_family.c'] if app.endswith('dpu') else [])+['-lm','-pthread','-o',str(output/app)];p=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True);(output/(app+'.build.log')).write_text(p.stdout+p.stderr);require(p.returncode==0,p.stderr)
    p=subprocess.run(flags+['-fPIC','-shared','src/scorer_family.c','src/scorer_family_api.c','-lm','-o',str(output/'family.so')],cwd=ROOT,capture_output=True,text=True);require(p.returncode==0,p.stderr)

def native_scores(library,model,image):
    lib=ctypes.CDLL(str(Path(library).resolve()));lib.family_open.argtypes=[ctypes.c_char_p];lib.family_open.restype=ctypes.c_void_p;lib.family_close.argtypes=[ctypes.c_void_p];lib.family_batch.argtypes=[ctypes.c_void_p]*4+[ctypes.c_uint]
    handle=lib.family_open(str(model).encode());require(bool(handle),'host family load');tiles=image.reshape(16,16,16,16,3).transpose(0,2,1,3,4).reshape(256,768).copy();ids=np.arange(256,dtype=np.uint32);scores=np.empty(256,np.float32)
    try:lib.family_batch(handle,tiles.ctypes.data,ids.ctypes.data,scores.ctypes.data,256)
    finally:lib.family_close(handle)
    require(np.isfinite(scores).all(),'host nonfinite score');return scores

def submit_group(sock,destination,cases,images,library,model):
    host_records=[]
    for case in cases:
        started=time.monotonic_ns();image=images[case['image']];tiles=image.reshape(16,16,16,16,3).transpose(0,2,1,3,4).reshape(256,768)
        for tile in range(256):
            sock.sendto(encode(header(case,SUBMIT,tile,tile),tiles[tile].tobytes()),destination)
            if tile%32==31:time.sleep(.0001)
        cpu=wall=0
        if case.get('host'):
            start=time.monotonic_ns();cpu_start=time.thread_time_ns();scores=native_scores(library,model,image);cpu=time.thread_time_ns()-cpu_start;wall=time.monotonic_ns()-start
            for tile,score in enumerate(scores):sock.sendto(encode(header(case,HOST_SCORE,tile,tile),struct.pack('!I',int(np.asarray(score).view(np.uint32)))),destination)
        host_records.append(dict(frame=case['frame'],submitted_ns=started,host_score_cpu_ns=cpu,host_score_wall_ns=wall))
    return host_records

def stage1_gate(receipt_path,complete_path=None):
    """Local-only gate; checked before credentials, fork or device imports."""
    require(receipt_path is not None,'--execute requires completed and archived Stage1 receipt')
    complete=Path(complete_path) if complete_path is not None else PARENT/'stage1-attempt04/complete.json'
    require(complete.exists(),'Stage1 still running')
    done=json.loads(complete.read_text());receipt=json.loads(Path(receipt_path).read_text())
    require(done.get('passed') is True and done.get('physical_frames')==3888,'Stage1 completion mismatch')
    require(receipt.get('verified') is True and receipt.get('physical_frames')==3888,'Stage1 verified archive receipt required')
    return dict(complete_sha256=sha(complete),receipt_sha256=sha(receipt_path))

def execute(args):
    stage1_gate(args.stage1_receipt)
    from tilenic_stage2_physical import execute_modules
    execute_modules(args)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--output',type=Path,required=True);p.add_argument('--module',choices=['ALL','M2','M3','M4','M5','M6']);p.add_argument('--stage1-receipt',type=Path);p.add_argument('--device');p.add_argument('--dronet-zip',type=Path);a=p.parse_args();require(a.prepare_only!=a.execute,'choose exactly one action')
    if a.prepare_only:
        f=prepare(a.output);print(json.dumps(dict(total=f['total'],counts=f['counts'],batches=len(f['batches']))))
    else:require(a.module and a.device,'execution module and explicit receiver device required');execute(a)
if __name__=='__main__':main()
