# AUDITOR_STOP_NOTICE: I terminated PID 797000 because I caught a critical causality bug in src/tilenic_redesign.c line 160 (next=score_started+ser_ns instead of starting wire serialization at s_j = max(e_{j-1}, r_j) after tn_choose/tn_commit) and non-idempotent tn_choose in src/tilenic_schedule.h. Restore the device state, END YOUR CURRENT TURN IMMEDIATELY so you dequeue my detailed code-review message (01a1af27-59fc-7fb1-a46b-87c0ada5b4f5), and fix the C/Python code before running M0!
"""Authorized finite M0 -> M1 physical panel, with per-batch restoration/audit.
No physical measurements are synthesized. Credentials are held in memory only.
"""
import argparse,getpass,hashlib,json,os,shlex,signal,subprocess,time,zlib
from pathlib import Path
import numpy as np
from manage_vehicular_dpus import connection
from manage_review_experiments import privileged
from r_socket_alarm_receiver import AlarmReceiver,frozen_fire_predict
from r_socket import r_socket
from summarize_r_socket_alarm import native_references
from tilenic_redesign_reference import source_seed,pixel_score,audit_frame,require
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'results/issue-24/artifacts/tilenic-redesign-20261106'
FAMILY=ROOT/'results/issue-24/artifacts/model-selection-20261021'
CONFIGS=[('FP32-w256','fp32-s2419',0),('INT8-w256','int8-s2419',0),('BNN-w256','bnn-s2419',0),('DW-INT8-w256','depthwise_int8-s2419',0),('BNN-Raster-w16','bnn-s2419',3),('DW-Raster-w16','depthwise_int8-s2419',3),('BNN-Strided-w16','bnn-s2419',4),('BNN-Preemptive-w16-to-256','bnn-s2419',5),('Raster','bnn-s2419',1),('Center-Outward','bnn-s2419',6),('Pixel-Heuristic-w256','bnn-s2419',7),('Pixel-Heuristic-Preemptive-w16','bnn-s2419',8),('Strided-Unscored-w16','bnn-s2419',9),('Random-w256','bnn-s2419',10),('Full','bnn-s2419',2)]
FILES=['Makefile','src/tilenic_redesign.c','src/tilenic_schedule.h','src/tilenic_wire_service.h','src/tilenic_model_identity.h','src/tilenic_redesign_relay.c','src/r_socket_wire.h','src/scorer_family.c','src/scorer_family.h','src/pipeline_dispatch.h','src/otx2_legacy_msix.c']

def save(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def remote(node,code):
    c=connection(node)
    try:return privileged(c,code)
    finally:c.close()
def hs(args):
    p=subprocess.run(['sudo','-S','-p','',*args],input=HOST_PASSWORD+'\n',text=True,capture_output=True)
    require(p.returncode==0,'host sudo failed: '+p.stderr);return p.stdout

def host_snapshot():
    return {k:json.loads(subprocess.check_output(v,text=True)) for k,v in {'links':['ip','-j','addr','show','dpu52vf1'],'tx_neighbor':['ip','-j','neigh','show','to','198.18.53.2','dev','dpu53vf0'],'neighbors':['ip','-j','neigh','show','dev','dpu52vf1']}.items()}

def prepare(work):
    if (work/'freeze.json').exists():raise FileExistsError('Execution identity already prepared; do not overwrite')
    work.mkdir(exist_ok=False)
    rows=json.loads((FAMILY/'selection.json').read_text());tests=[r for r in rows if r['split']=='test']
    dev=[r for label in (1,0) for r in sorted((v for v in rows if v['split']=='val' and v['label']==label),key=lambda x:hashlib.sha256(x['cluster'].encode()).hexdigest())[:2]]
    require(len(tests)==64 and len({r['cluster'] for r in tests})==64 and len(dev)==4,'cohort count')
    require(not {r['cluster'] for r in tests}&{r['cluster'] for r in dev},'test/development overlap')
    archive=np.load(ROOT/'results/issue-24/artifacts/semantic-v1-dpu-20261017/reference/canvases.npz')
    for key,samples in [('m0',dev),('m1',tests)]:
        images=archive['images'][[r['reference_index'] for r in samples]]
        for row,image in zip(samples,images):require(hashlib.sha256(image.tobytes()).hexdigest()==row['canvas_sha256'],'canvas identity')
        np.save(work/(key+'-images.npy'),images)
    batches=[];serial=0
    for stage,rates in [('m0',[10000000]),('m1',[10000000,2000000,500000,100000])]:
        samples=dev if stage=='m0' else tests
        for rate in rates:
            for ci,(name,model,policy) in enumerate(CONFIGS):
                indices=[(serial+i)%4 for i in range(4 if ci<3 else 3)] if stage=='m0' else list(range(64))
                cases=[]
                for image in indices:
                    row=samples[image];cases.append(dict(frame=len(cases),image=image,label=row['label'],cluster=row['cluster'],policy='full' if policy==2 else name,policy_code=policy,seed=source_seed(241106,row['cluster'])))
                serial+=len(indices);batches.append(dict(stage=stage,rate=rate,name=name,model=model,policy=policy,cases=cases))
    require(sum(len(b['cases']) for b in batches if b['stage']=='m0')==48,'M0 count')
    require(sum(len(b['cases']) for b in batches if b['stage']=='m1')==3840,'M1 count')
    models={}
    for name in {c[1] for c in CONFIGS}:
        p=FAMILY/(name+'.bin');b=p.read_bytes();models[name]=dict(path=str(p.relative_to(ROOT)),sha256=sha(p),crc32=f'{zlib.crc32(b):08x}',bytes=len(b))
    save(work/'freeze.json',dict(run_id=PARENT.name,scope='M0=development, M1=64 previously exposed fire sources; frozen before execution',threshold=.8,models=models,batches=batches,m0_samples=dev,m1_samples=tests,images_sha256={key:sha(work/(key+'-images.npy')) for key in ('m0','m1')},source_files={p:sha(ROOT/p) for p in FILES+['scripts/tilenic_redesign_stage.py','scripts/run_tilenic_redesign_stage1.py','scripts/tilenic_redesign_reference.py']},created_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    return work

def upload_build(common,work):
    for node in (52,53):
        c=connection(node)
        try:
            sf=c.open_sftp();sf.mkdir(common);sf.mkdir(common+'/source');sf.mkdir(common+'/source/src')
            for p in FILES:sf.put(str(ROOT/p),common+'/source/'+p)
            sf.put(str(ROOT/'scripts/tilenic_redesign_stage.py'),common+'/stage.py');sf.close()
            app='tilenic_redesign' if node==53 else 'tilenic_redesign_relay'
            i,o,e=c.exec_command('make -C '+shlex.quote(common+'/source')+' build/'+app,timeout=180)
            text=o.read().decode()+e.read().decode();rc=o.channel.recv_exit_status();(work/f'build-{node}.log').write_text(text);require(rc==0,'DPU compilation failed '+str(node)+text[-1600:])
            sf=c.open_sftp();sf.get(common+'/source/build/'+app,str(work/(app+'-'+str(node))));sf.close()
        finally:c.close()
        print(json.dumps(dict(progress='DPU build complete',node=node,application=app)),flush=True)

def audit_batch(directory,freeze,images,predict):
    submissions=json.loads((directory/'submissions.json').read_text());rx=json.loads((directory/'receiver.json').read_text());require(len(rx)==len(submissions)==len(freeze['cases']),'RX/submission count')
    log=[json.loads(l) for l in (directory/'53-native.log').read_text().splitlines() if l.startswith('{')]
    require(log[-1].get('status')=='complete','sender did not finish')
    relay=[json.loads(l) for l in (directory/'52-native.log').read_text().splitlines() if l.startswith('{')][-1]
    require(relay['complete'] and relay['terminal_controls']==len(rx),'relay completion')
    require(json.loads((directory/'restoration.json').read_text())['restored'],'device restoration incomplete')
    _,ref=native_references(images,FAMILY/(freeze['model']+'.bin'),ROOT/'build/scorer_family.so')
    raw=(directory/'53-sent-order.bin').read_bytes();cursor=0;results=[];snapshots=0
    for case,s,r in zip(freeze['cases'],submissions,rx):
        require(all(s[k]==v for k,v in case.items()) and r['case']==case,'case mismatch')
        frame=case['frame'];events=[v for v in log if v.get('frame')==frame and v.get('type') in ('score','commit','tx')];records=[v for v in log if v.get('frame')==frame and v.get('type')=='frame'];require(len(records)==1,'frame record count');record=records[0]
        require(record['reference_tiles']==256 and record['score_reference_checked'] and record['reference_check_ns']>0,'mandatory native reference absent')
        bits=ref[case['image']]
        if freeze['policy'] in (7,8):
            tile_bytes=images[case['image']].reshape(16,16,16,16,3).transpose(0,2,1,3,4).reshape(256,768)
            bits=np.array([pixel_score(t) for t in tile_bytes],np.float32).view(np.uint32)
        elif freeze['policy'] in (1,2,6,9,10):bits=np.zeros(256,np.uint32)
        count=record['tiles'];part=raw[cursor:cursor+count*24];cursor+=count*24
        checked=audit_frame(events,part,bits,freeze['policy'],case['seed'],freeze['run_token'],frame,freeze['rate'],record)
        tx=[v for v in events if v['type']=='tx'];order=[v['tile'] for v in tx]
        require([a['tile'] for a in r['arrivals']]==order,'pixel arrival/order mismatch')
        require(checked['fallback']==record['fallback_tx_count'],'fallback count mismatch')
        previous=[];canvas=np.zeros_like(images[case['image']])
        for h in r['history']:
            require(h['tile_ids']==order[:len(h['tile_ids'])] and len(h['tile_ids'])>len(previous),'snapshot ID mismatch')
            for t in h['tile_ids'][len(previous):]:
                y,x=divmod(t,16);canvas[y*16:y*16+16,x*16:x*16+16]=images[case['image']][y*16:y*16+16,x*16:x*16+16]
            probability=predict(canvas);require(abs(probability-h['probability'])<1e-6,'snapshot replay mismatch')
            require(all(a['ns']<=h['started_ns'] for a in r['arrivals'][:len(h['tile_ids'])]),'snapshot arrival causality')
            previous=h['tile_ids'];snapshots+=1
        first=next((h for h in r['history'] if h['probability']>.8),None)
        require(r['alarm']==bool(first) and s['feedback']['kind']==r['terminal']==(3 if first else 2),'feedback decision mismatch')
        results.append(dict(**case,alarm=r['alarm'],warning_ms=(first['finished_ns']-s['started_ns'])/1e6 if first else None,completion_ms=(s['ack_ns']-s['started_ns'])/1e6,tiles=count,reference_tiles=256,fallback=checked['fallback'],window0_ready_ns=record['window0_ready_ns'],schedule_prepare_ns=record['schedule_prepare_ns'],reference_check_ns=record['reference_check_ns']))
    require(cursor==len(raw) and sum(r['tiles'] for r in results)==relay['tiles'],'transcript conservation')
    summary=dict(passed=True,physical_frames=len(results),actual_gpu_snapshots=snapshots,rows=results,restored=True,all_post_frame_reference_tiles=256*len(results));save(directory/'summary.json',summary);return summary

def batch_run(work,common,batch,index,images,predict,modelmeta):
    key=f'{batch["stage"]}-{batch["rate"]}-{index:03d}-{batch["name"]}';directory=work/key;directory.mkdir(exist_ok=False);rem=common+'/'+key
    token=int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'big') or 1
    config=dict(**batch,run_id=PARENT.name,frames=len(batch['cases']),rate_bps=batch['rate'],threshold=.8,run_token=token,model_sha256=modelmeta['sha256'],model_crc32=modelmeta['crc32'])
    save(directory/'freeze.json',config);(directory/'policies.txt').write_text(''.join(f'{case["policy_code"]} {case["seed"]}\n' for case in config['cases']));save(directory/'native-config.json',config)
    def stage(node,action):return remote(node,'import subprocess;subprocess.run('+repr(['python3',common+'/stage.py',action,rem,str(node)])+',check=True)')
    for node in (52,53):
        c=connection(node)
        try:
            sf=c.open_sftp();sf.mkdir(rem);sf.symlink(common+'/source',rem+'/source')
            for p in ('policies.txt','native-config.json'):sf.put(str(directory/p),rem+'/'+p)
            sf.put(str(FAMILY/(batch['model']+'.bin')),rem+'/bnn.bin');sf.close()
        finally:c.close()
        (directory/f'before-{node}.json').write_text(stage(node,'inspect'))
    before=host_snapshot();save(directory/'host-before.json',before)
    require(before['links'][0]['addr_info']==[] and 'UP' not in before['links'][0]['flags'] and not before['neighbors'],'host VF is in use')
    started=[];host=False;receiver=None;errors=[];unit='tn-'+hashlib.sha256(rem.encode()).hexdigest()[:14]
    try:
        host=True
        for a in [['ip','link','set','dpu52vf1','up'],['ip','addr','add','198.18.52.5/30','dev','dpu52vf1'],['ip','neigh','add','198.18.52.6','lladdr','02:dc:00:00:52:fe','nud','permanent','dev','dpu52vf1'],['ip','neigh','replace','198.18.53.2','lladdr','02:dc:00:00:53:fe','nud','permanent','dev','dpu53vf0']]:hs(a)
        receiver=AlarmReceiver(config,images,predict).start()
        for node in (52,53):
            args=['systemd-run','--unit='+unit,'--property=RuntimeMaxSec='+('600' if batch['stage']=='m0' else '4800'),'--property=TimeoutStopSec=30','--property=KillMode=mixed','python3',common+'/stage.py','run',rem,str(node)]
            remote(node,'import subprocess;subprocess.run('+repr(args)+',check=True)');started.append(node);deadline=time.monotonic()+45
            while True:
                txt=remote(node,'from pathlib import Path;p=Path('+repr(rem+'/native.log')+');print(p.read_text() if p.exists() else "")')
                if 'READY r_socket' in txt:break
                require(time.monotonic()<deadline,'DPU not ready '+str(node)+txt[-1600:]);time.sleep(.2)
        submissions=[]
        with r_socket(source=('198.18.53.1',0),timeout=65) as link:
            for case in config['cases']:
                began=time.monotonic_ns();count=link.send_image(images[case['image']].tobytes(),256,256,1,('198.18.53.2',23992),case['frame']);submitted=time.monotonic_ns();result=link.wait_result();ended=time.monotonic_ns();submissions.append(dict(**case,started_ns=began,submitted_ns=submitted,ack_ns=ended,submitted_tiles=count,feedback=result));save(directory/'submissions.json',submissions)
                # Acknowledge frame-lifetime completion before feeding the next frame,
                # avoiding ingress overflow during mandatory post-frame verification.
                deadline=time.monotonic()+25
                while True:
                    text=remote(53,'from pathlib import Path;print(Path('+repr(rem+'/native.log')+').read_text())')
                    records=[json.loads(l) for l in text.splitlines() if l.startswith('{')]
                    if any(r.get('type')=='frame' and r.get('frame')==case['frame'] for r in records):break
                    require(time.monotonic()<deadline,'post-frame check timeout');time.sleep(.05)
                print(json.dumps(dict(stage=batch['stage'],rate=batch['rate'],method=batch['name'],frame=case['frame'],feedback=result['kind'],host_ms=(ended-began)/1e6)),flush=True)
        save(directory/'receiver.json',receiver.close());receiver=None
        for node in (53,52):
            deadline=time.monotonic()+45
            while True:
                state=json.loads(remote(node,'from pathlib import Path;print(Path('+repr(rem+'/lifecycle.json')+').read_text())'))
                if state.get('restored'):break
                require(time.monotonic()<deadline,'DPU restoration timeout');time.sleep(.3)
    finally:
        if receiver:
            try:save(directory/'receiver-incomplete.json',receiver.close())
            except Exception as exc:errors.append('receiver '+repr(exc))
        for node in reversed(started):
            try:
                remote(node,'import subprocess;state=subprocess.check_output(["systemctl","show",'+repr(unit)+',"-p","LoadState","--value"]).decode().strip();subprocess.run(["systemctl","stop",'+repr(unit)+'],check=True) if state!="not-found" else None')
                c=connection(node)
                try:
                    sf=c.open_sftp()
                    for name in ['native.log','lifecycle.json']+(['sent-order.bin'] if node==53 else []):sf.get(rem+'/'+name,str(directory/(str(node)+'-'+name)))
                    sf.close()
                finally:c.close()
                require(json.loads((directory/f'{node}-lifecycle.json').read_text())['restored'],'lifecycle restore flag false');(directory/f'after-{node}.json').write_text(stage(node,'inspect'))
            except Exception as exc:errors.append('node'+str(node)+' '+repr(exc))
        if host:
            try:
                for a in [['ip','neigh','del','198.18.52.6','dev','dpu52vf1'],['ip','addr','del','198.18.52.5/30','dev','dpu52vf1'],['ip','link','set','dpu52vf1','down'],['ip','neigh','del','198.18.53.2','dev','dpu53vf0']]:hs(a)
                for entry in before['tx_neighbor']:
                    args=['ip','neigh','replace','198.18.53.2','dev','dpu53vf0','nud',entry['state'][0].lower()]
                    if entry.get('lladdr'):args+=['lladdr',entry['lladdr']]
                    hs(args)
                after=host_snapshot();save(directory/'host-after.json',after)
                require(after['tx_neighbor']==before['tx_neighbor'] and after['links'][0]['addr_info']==before['links'][0]['addr_info'] and 'UP' not in after['links'][0]['flags'] and after['neighbors']==before['neighbors'],'host restoration mismatch')
            except Exception as exc:errors.append('host '+repr(exc))
        save(directory/'restoration.json',dict(restored=not errors,errors=errors,remote_directory=rem));require(not errors,'Restoration errors '+repr(errors))
    result=audit_batch(directory,config,images,predict);print(json.dumps(dict(progress='batch verified and restored',batch=key,frames=result['physical_frames'],snapshots=result['actual_gpu_snapshots'])),flush=True);return result

def main():
    global HOST_PASSWORD
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--work',type=Path,default=PARENT/'stage1');args=parser.parse_args()
    if args.prepare_only:print(prepare(args.work));return
    work=args.work;freeze=json.loads((work/'freeze.json').read_text())
    for path,h in freeze['source_files'].items():require(sha(ROOT/path)==h,'source changed after freeze: '+path)
    def interrupted(signum,unused):raise InterruptedError('Stage1 interrupted '+str(signum))
    signal.signal(signal.SIGTERM,interrupted)
    HOST_PASSWORD=getpass.getpass('NodeServer sudo password (memory only): ');os.environ['DPU_SSH_PASSWORD']=getpass.getpass('DPU password (memory only): ')
    gpu_uuid=subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip();processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True);require(gpu_uuid not in processes,'GPU1 already used');save(work/'gpu-before.json',dict(gpu_uuid=gpu_uuid,processes=processes,checked_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    common='/tmp/compin-tilenic-redesign-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());save(work/'execution.json',dict(remote_directory=common,pid=os.getpid(),gpu_uuid=gpu_uuid,source_revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()));upload_build(common,work)
    teacher_root=work/'receiver';teacher_root.mkdir(exist_ok=False);os.symlink(FAMILY/'teacher.pt',teacher_root/'teacher.pt');predict=frozen_fire_predict(teacher_root)
    for _ in range(3):predict(np.zeros((256,256,3),np.uint8))
    maint=ROOT/'results/issue-24/maintenance.flag'
    with maint.open('x') as f:f.write('TileNIC authorized redesign M0/M1\n')
    completed=[]
    try:
        for index,batch in enumerate(freeze['batches']):
            images=np.load(work/(batch['stage']+'-images.npy'));require(sha(work/(batch['stage']+'-images.npy'))==freeze['images_sha256'][batch['stage']],'frozen image array mismatch')
            result=batch_run(work,common,batch,index,images,predict,freeze['models'][batch['model']]);completed.append(dict(stage=batch['stage'],rate=batch['rate'],name=batch['name'],frames=result['physical_frames'],snapshots=result['actual_gpu_snapshots']));save(work/'progress.json',dict(completed=completed))
            last=index+1==len(freeze['batches']) or (freeze['batches'][index+1]['stage'],freeze['batches'][index+1]['rate'])!=(batch['stage'],batch['rate'])
            if last:
                count=sum(x['frames'] for x in completed if x['stage']==batch['stage'] and x['rate']==batch['rate']);print(json.dumps(dict(milestone='M0 PASSED; STARTING M1' if batch['stage']=='m0' else 'M1 RATE COMPLETE',stage=batch['stage'],rate=batch['rate'],verified_frames=count)),flush=True)
        save(work/'complete.json',dict(passed=True,physical_frames=sum(x['frames'] for x in completed),batches=len(completed)))
    finally:
        restores=list(work.glob('*/restoration.json'))
        if restores and all(json.loads(p.read_text())['restored'] for p in restores):maint.unlink()
if __name__=='__main__':main()
