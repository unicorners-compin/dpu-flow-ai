"""Later explicit execution only: stage1 completion gate lives in the caller."""
import getpass,hashlib,json,os,shlex,socket,subprocess,time,zipfile,io
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from run_tilenic_redesign_stage2 import ROOT,FIRE,SOURCES,sha,protected,submit_group,build_cpu,stage1_gate
from tilenic_stage2_wire import READY,decode,require
from tilenic_stage2_receiver import Stage2Receiver,checkpoint_predictor
from tilenic_stage2_runtime_audit import read_events,audit_runtime

def load_images(batch,args,cache):
    cases=batch['cases'];task=cases[0]['task']
    require(all(c['task']==task for c in cases),'mixed task batch')
    if task not in cache:
        if task==1:
            with np.load(ROOT/'results/issue-24/artifacts/semantic-v1-dpu-20261017/reference/canvases.npz') as archive:
                source=archive['images'];unique={c['canvas_sha256']:source[c['reference_index']].copy() for c in cases}
        else:
            require(args.dronet_zip is not None,'--dronet-zip required for collision actual pixels')
            require(sha(args.dronet_zip)=='b6bbae10dbeb7505e90d3368c76fae5869324533f72b475e770f221721db65c5','DroNet ZIP identity')
            with zipfile.ZipFile(args.dronet_zip) as archive:
                unique={c['canvas_sha256']:np.asarray(ImageOps.pad(Image.open(io.BytesIO(archive.read(c['relative_path']))).convert('RGB'),(256,256),method=Image.Resampling.BILINEAR,color=(0,0,0))) for c in cases}
        for digest,image in unique.items():
            require(image.shape==(256,256,3) and hashlib.sha256(image.tobytes()).hexdigest()==digest,'actual canvas identity')
            image.setflags(write=False)
        cache[task]=unique
    unique=cache[task];require(all(c['canvas_sha256'] in unique for c in cases),'cached task cohort mismatch')
    return np.stack([unique[c['canvas_sha256']] for c in cases]),[dict(c,image=i) for i,c in enumerate(cases)]

MODULE_ORDER=('M2','M3','M6','M4','M5')
def selected_batches(plan,module):
    require(module=='ALL' or module in MODULE_ORDER,'unknown execution module')
    return [b for m in MODULE_ORDER if module in ('ALL',m) for b in plan['batches'] if b['module']==m]

def batch_complete(directory,batch,freeze_sha):
    if not directory.exists():return False
    summary=directory/'summary.json';restoration=directory/'restoration.json'
    require(summary.exists() and restoration.exists(),'Incomplete batch retained; inspect and recover before resuming: '+str(directory))
    s=json.loads(summary.read_text());r=json.loads(restoration.read_text())
    require(s.get('passed') is True and r.get('restored') is True,'Unverified/unrestored batch retained: '+str(directory))
    require(s.get('batch_id')==batch['batch_id'] and s.get('freeze_sha256')==freeze_sha and s.get('frames')==len(batch['cases']),'resume batch identity mismatch')
    return True

def upload_build(common,work,connection):
    """Exactly one remote build per node, outside the batch loop; archive its app and compiler log."""
    work.mkdir(parents=True,exist_ok=False)
    for node in (52,53):
        c=connection(node)
        try:
            sf=c.open_sftp();sf.mkdir(common);sf.mkdir(common+'/source');sf.mkdir(common+'/source/src');sf.mkdir(common+'/source/scripts')
            for source in SOURCES:
                if source.startswith('src/'):sf.put(str(ROOT/source),common+'/source/'+source)
            sf.put(str(ROOT/'scripts/build_tilenic_stage2_dpdk.py'),common+'/source/scripts/build_tilenic_stage2_dpdk.py');sf.put(str(ROOT/'scripts/tilenic_stage2_lifecycle.py'),common+'/lifecycle.py');sf.close()
            i,o,e=c.exec_command('cd '+shlex.quote(common+'/source')+' && python3 scripts/build_tilenic_stage2_dpdk.py --output build --node '+str(node)+' 2>&1',timeout=240)
            text=o.read().decode()+e.read().decode();(work/f'build-{node}.log').write_text(text);require(o.channel.recv_exit_status()==0,'DPU build failed '+str(node)+text[-1500:])
            sf=c.open_sftp()
            for app in (('tilenic_stage2_dpu' if node==53 else 'tilenic_stage2_relay'),):
                sf.get(common+'/source/build/'+app,str(work/(app+'-'+str(node))));sf.get(common+'/source/build/'+app+'.log',str(work/(app+'-'+str(node)+'.build.log')));sf.get(common+'/source/build/'+app+'.build.json',str(work/(app+'-'+str(node)+'.build.json')))
            sf.close()
        finally:c.close()
        print(json.dumps(dict(progress='shared DPU build complete',node=node)),flush=True)
    (work/'manifest.json').write_text(json.dumps(dict(remote_common=common,sources={p:sha(ROOT/p) for p in SOURCES},binaries={p.name:sha(p) for p in work.iterdir() if p.name.startswith('tilenic_stage2_') and not p.name.endswith(('.log','.json'))}),indent=2)+'\n')

def _execute_modules_locked(args):
    # Imported only AFTER --execute and completed+archived Stage1 checks.
    from manage_vehicular_dpus import connection
    from manage_review_experiments import privileged
    plan=json.loads((args.output/'freeze.json').read_text());require(protected()==plan['protected_stage1'],'Stage1 identity changed');require(all(sha(ROOT/p)==h for p,h in plan['sources'].items()),'prepared source changed')
    def remote(node,code):
        c=connection(node)
        try:return privileged(c,code)
        finally:c.close()
    def sudo(argv):
        result=subprocess.run(['sudo','-S','-p','',*argv],input=password+'\n',capture_output=True,text=True);require(result.returncode==0,result.stderr)
    def host():return {k:json.loads(subprocess.check_output(v,text=True)) for k,v in {'links':['ip','-j','addr','show','dpu52vf1'],'neighbors':['ip','-j','neigh','show','dev','dpu52vf1'],'tx_neighbor':['ip','-j','neigh','show','to','198.18.53.2','dev','dpu53vf0']}.items()}
    freeze_sha=sha(args.output/'freeze.json');pending=[]
    for batch in selected_batches(plan,args.module):
        directory=args.output/'executions'/batch['batch_id']
        if batch_complete(directory,batch,freeze_sha):print(json.dumps(dict(progress='skip verified restored batch',batch=batch['batch_id'])),flush=True)
        else:pending.append(batch)
    if not pending:return
    credentials=getattr(args,'_credentials',None)
    if credentials is None:credentials=(getpass.getpass('Host sudo password (memory only): '),getpass.getpass('DPU password (memory only): '))
    else:delattr(args,'_credentials')
    password,dpu_password=credentials;os.environ['DPU_SSH_PASSWORD']=dpu_password
    build_cpu(args.output/'host-build');predictors={};image_cache={};common='/tmp/tn2-shared-'+str(time.monotonic_ns())
    upload_build(common,args.output/'shared-builds'/Path(common).name,connection)
    for batch in pending:
        directory=args.output/'executions'/batch['batch_id'];directory.mkdir(parents=True,exist_ok=False);rem=common+'/'+batch['batch_id'];started=[];receiver=None;changed_host=False;before=host();errors=[]
        require(before['links'][0]['addr_info']==[] and 'UP' not in before['links'][0]['flags'] and not before['neighbors'],'host VF in use')
        images,cases=load_images(batch,args,image_cache);task=cases[0]['task'];checkpoint=FIRE/'teacher.pt' if task==1 else ROOT/'results/issue-24/artifacts/obstacle-receiver-repair-20261023/anytime-s2420.pt'
        if task not in predictors:
            if args.device.startswith('cuda'):
                logical=int(args.device.split(':')[1]) if ':' in args.device else 0;visible=os.environ.get('CUDA_VISIBLE_DEVICES');physical=visible.split(',')[logical] if visible else str(logical);uuid=subprocess.check_output(['nvidia-smi','--id='+physical,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip();processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
                require(all(uuid not in line or str(os.getpid()) in line for line in processes.splitlines()),'chosen GPU has another workload')
            predictors[task]=checkpoint_predictor(task,checkpoint,args.device)
        predictor=predictors[task];config=dict(batch,cases=cases);(directory/'config.json').write_text(json.dumps(config,indent=2)+'\n')
        (directory/'host-before.json').write_text(json.dumps(before,indent=2)+'\n')
        def stage(node,action):return remote(node,'import subprocess;subprocess.run('+repr(['python3',common+'/lifecycle.py',action,rem,str(node)])+',check=True)')
        for node in (52,53):
            c=connection(node)
            try:
                sf=c.open_sftp();sf.mkdir(rem);sf.symlink(common+'/source',rem+'/source')
                sf.put(batch['jobs_path'],rem+'/jobs.txt');sf.put(batch['model']['path'],rem+'/model.bin');sf.put(str(directory/'config.json'),rem+'/native-config.json')
                if batch.get('trace'):sf.put(batch['trace']['path'],rem+'/trace.txt')
                sf.close()
            finally:c.close()
            (directory/f'before-{node}.json').write_text(stage(node,'inspect'))
        unit='tn2-'+hashlib.sha256(rem.encode()).hexdigest()[:14]
        try:
            changed_host=True
            for a in [['ip','link','set','dpu52vf1','up'],['ip','addr','add','198.18.52.5/30','dev','dpu52vf1'],['ip','neigh','add','198.18.52.6','lladdr','02:dc:00:00:52:fe','nud','permanent','dev','dpu52vf1'],['ip','neigh','replace','198.18.53.2','lladdr','02:dc:00:00:53:fe','nud','permanent','dev','dpu53vf0']]:sudo(a)
            receiver=Stage2Receiver(cases,images,predictor,('198.18.52.5',23993),('198.18.52.6',23992)).start()
            for node in (52,53):
                remote(node,'import subprocess;subprocess.run('+repr(['systemd-run','--unit='+unit,'--property=RuntimeMaxSec=4800','--property=TimeoutStopSec=30','--property=KillMode=mixed','python3',common+'/lifecycle.py','run',rem,str(node)])+',check=True)');started.append(node);deadline=time.monotonic()+45
                while True:
                    text=remote(node,'from pathlib import Path;p=Path('+repr(rem+'/native.log')+');print(p.read_text() if p.exists() else "")')
                    if '"ready":true' in text:break
                    require(time.monotonic()<deadline,'DPU readiness timeout '+text[-1000:]);time.sleep(.2)
            records=[]
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as application:
                application.bind(('198.18.53.1',0));application.settimeout(75)
                step=4 if cases[0]['queue_policy']>=0 else 1
                for base in range(0,len(cases),step):
                    group=cases[base:base+step];records.extend(submit_group(application,('198.18.53.2',23992),group,images,args.output/'host-build/family.so',batch['model']['path']));pending_frames={c['frame'] for c in group}
                    while pending_frames:
                        raw,peer=application.recvfrom(2048);h,_=decode(raw);require(peer==('198.18.53.2',23992) and h['kind']==READY and h['run']==group[0]['run'],'application READY identity');pending_frames.discard(h['frame'])
            (directory/'host-submissions.json').write_text(json.dumps(records,indent=2)+'\n');(directory/'receiver.json').write_text(json.dumps(receiver.close(),indent=2)+'\n');receiver=None
            for node in (53,52):
                deadline=time.monotonic()+45
                while True:
                    state=json.loads(remote(node,'from pathlib import Path;print(Path('+repr(rem+'/lifecycle.json')+').read_text())'))
                    if state.get('restored'):break
                    require(time.monotonic()<deadline,'device restoration deadline');time.sleep(.3)
        finally:
            if receiver:
                try:(directory/'receiver-incomplete.json').write_text(json.dumps(receiver.close(),indent=2)+'\n')
                except Exception as exc:errors.append('receiver '+repr(exc))
            for node in reversed(started):
                try:
                    remote(node,'import subprocess;state=subprocess.check_output(["systemctl","show",'+repr(unit)+',"-p","LoadState","--value"]).decode().strip();subprocess.run(["systemctl","stop",'+repr(unit)+'],check=True) if state!="not-found" else None')
                    c=connection(node)
                    try:
                        sf=c.open_sftp()
                        for name in ['native.log','lifecycle.json']:sf.get(rem+'/'+name,str(directory/(str(node)+'-'+name)))
                        sf.close()
                    finally:c.close()
                    require(json.loads((directory/f'{node}-lifecycle.json').read_text())['restored'],'device baseline not restored');(directory/f'after-{node}.json').write_text(stage(node,'inspect'))
                except Exception as exc:errors.append(str(node)+' '+repr(exc))
            if changed_host:
                try:
                    for a in [['ip','neigh','del','198.18.52.6','dev','dpu52vf1'],['ip','addr','del','198.18.52.5/30','dev','dpu52vf1'],['ip','link','set','dpu52vf1','down'],['ip','neigh','del','198.18.53.2','dev','dpu53vf0']]:sudo(a)
                    for entry in before['tx_neighbor']:
                        a=['ip','neigh','replace','198.18.53.2','dev','dpu53vf0','nud',entry['state'][0].lower()]
                        if entry.get('lladdr'):a+=['lladdr',entry['lladdr']]
                        sudo(a)
                    after=host();(directory/'host-after.json').write_text(json.dumps(after,indent=2)+'\n');require(after==before,'host baseline not restored')
                except Exception as exc:errors.append('host '+repr(exc))
            (directory/'restoration.json').write_text(json.dumps(dict(restored=not errors,errors=errors),indent=2)+'\n');require(not errors,str(errors))
        rates=[batch['rate_bps']];bin_ns=300000000000
        if batch.get('trace'):
            tokens=Path(batch['trace']['path']).read_text().split();bin_ns=int(tokens[2]);rates=list(map(int,tokens[3:]));require(len(rates)==int(tokens[1]),'trace parse')
        result=audit_runtime(read_events(directory/'53-native.log'),read_events(directory/'52-native.log'),json.loads((directory/'receiver.json').read_text()),cases,images,batch['model']['path'],args.output/'host-build/family.so',rates,bin_ns,predictor,host_submissions=records);result.update(batch_id=batch['batch_id'],freeze_sha256=freeze_sha);(directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(batch=batch['batch_id'],**result)),flush=True)

def execute_modules(args):
    stage1_gate(args.stage1_receipt)
    lock=ROOT/'results/issue-24/maintenance.flag'
    with lock.open('x') as f:f.write('TileNIC Stage2 '+args.module+'\n')
    try:_execute_modules_locked(args)
    finally:
        directories=list((args.output/'executions').glob('*'));receipts=[p/'restoration.json' for p in directories]
        if (not directories or all(p.exists() and json.loads(p.read_text()).get('restored') is True for p in receipts)):
            require(lock.read_text()=='TileNIC Stage2 '+args.module+'\n','maintenance owner changed');lock.unlink()
