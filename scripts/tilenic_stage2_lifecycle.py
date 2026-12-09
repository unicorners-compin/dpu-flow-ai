"""Finite DPU lifecycle for the frozen r_socket panel; restore observed resources."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
if not __debug__:
 raise RuntimeError('Device verification requires assertions; do not use Python -O or -OO')
ROOT=Path(sys.argv[2]);NODE=int(sys.argv[3]);PCI=Path('/sys/bus/pci/devices')
NIC='0002:02:00.0';SSO='0002:04:00.0';VF='0002:0f:00.'+('2' if NODE==53 else '3')
POOL=Path('/run/compin-stage2-'+ROOT.name+'-2m');HP=Path('/sys/kernel/mm/hugepages/hugepages-2048kB')
STATE=ROOT/'lifecycle.json';child=None

def cmd(*a):return subprocess.check_output(a,text=True,stderr=subprocess.STDOUT,timeout=40).strip()
def driver(n):return (PCI/n/'driver').resolve().name if (PCI/n/'driver').exists() else None
def snap():
 names=[NIC,SSO,VF,'0002:0f:00.2','0002:03:00.0']
 link=lambda:[x for x in json.loads(cmd('ip','-j','addr','show','eth0')) if x.get('ifname')=='eth0']
 return dict(boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),drivers={n:driver(n) for n in names},overrides={n:(PCI/n/'driver_override').read_text().strip() for n in names},eth0=link(),fec=cmd('ethtool','--show-fec','eth0'),huge={p.name:{k:int((p/k).read_text()) for k in ['nr_hugepages','free_hugepages','resv_hugepages']} for p in HP.parent.iterdir()},vfs={p.name:(p/'sriov_numvfs').read_text().strip() for p in PCI.iterdir() if (p/'sriov_numvfs').exists()},sso_quota={n:(PCI/n/'limits/ssow').read_text().strip() for n in [SSO,'0002:05:00.0','0002:06:00.0']},allocation=Path('/sys/kernel/debug/octeontx2/rsrc_alloc').read_text(),echo=cmd('systemctl','show','compin-sdp-echo.service','-p','ActiveState','-p','SubState'))
def save(s):STATE.write_text(json.dumps(s,indent=2)+'\n')
def bind(n,d):
 p=PCI/n
 if driver(n): (p/'driver/unbind').write_text(n)
 (p/'driver_override').write_text(d or '\n')
 if d:Path('/sys/bus/pci/drivers/'+d+'/bind').write_text(n)
def stop(signum,frame):
 if child and child.poll() is None:child.terminate()
 else:raise InterruptedError('stage stopped before application')
def restore(s):
 if s.get('restored'):return
 assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==s['before']['boot']
 for n in reversed(s['bound']):
  assert driver(n) in (None,'vfio-pci'),(n,driver(n))
  bind(n,s['before']['drivers'][n] if s['before']['drivers'][n]!='vfio-pci' else None)
  (PCI/n/'driver_override').write_text('\n' if n==VF and s.get('echo_stopped') else (s['before']['overrides'][n] or '\n'))
 if NIC in s['bound']:
  old=s['before']['eth0'][0]
  cmd('ip','link','set','eth0','address',old['address']);cmd('ip','link','set','eth0','mtu',str(old['mtu']))
  fec=next(x.split(':',1)[1].lower().split() for x in s['before']['fec'].splitlines() if x.startswith('Configured FEC encodings:'))
  cmd('ethtool','--set-fec','eth0','encoding',*fec);cmd('ip','link','set','eth0','up' if 'UP' in old['flags'] else 'down')
 if POOL.is_mount():
  assert not list(POOL.iterdir()),'Retain unexpected hugepage files for inspection'
  cmd('umount',str(POOL))
 if POOL.exists():POOL.rmdir()
 if s.get('pool_allocated'):
  assert int((HP/'nr_hugepages').read_text())==s['pages'];(HP/'nr_hugepages').write_text(str(s['before']['huge'][HP.name]['nr_hugepages']))
 if s.get('echo_stopped'):
  cmd('systemctl','reset-failed','compin-sdp-echo.service');cmd('systemctl','start','compin-sdp-echo.service')
  deadline=time.monotonic()+25
  while driver(VF)!='vfio-pci' or int(Path('/sys/kernel/mm/hugepages/hugepages-524288kB/free_hugepages').read_text())!=s['before']['huge']['hugepages-524288kB']['free_hugepages']:
   assert time.monotonic()<deadline,'echo restart deadline';time.sleep(.5)
 time.sleep(4)
 after=snap();s['after']=after
 for k in ['drivers','overrides','huge','vfs','sso_quota','allocation','echo']:assert after[k]==s['before'][k],('baseline mismatch',k)
 for key in ['address','mtu']:
  assert after['eth0'][0][key]==s['before']['eth0'][0][key],key
 assert ('UP' in after['eth0'][0]['flags'])==('UP' in s['before']['eth0'][0]['flags'])
 assert after['fec']==s['before']['fec']
 s['restored']=True;save(s)

assert os.geteuid()==0 and cmd('hostname')==('DPU2' if NODE==53 else 'DPU1')
if sys.argv[1]=='inspect':
 print(json.dumps(snap(),indent=2));sys.exit()
if sys.argv[1]=='restore':
 s=json.loads(STATE.read_text());assert not s.get('pid') or not Path('/proc/'+str(s['pid'])).exists();restore(s);sys.exit()
assert not STATE.exists()
s=dict(before=snap(),bound=[],echo_stopped=False,pool_allocated=False,restored=False);save(s)
assert s['before']['drivers'][NIC]=='octeontx2-nicpf' and s['before']['drivers'][SSO] is None
assert all(a['scope']=='link' for a in s['before']['eth0'][0]['addr_info'])
assert not POOL.is_mount() and (not POOL.exists() or not list(POOL.iterdir())) and s['before']['huge'][HP.name]['nr_hugepages']==0
assert (PCI/VF/'vendor').read_text().strip()=='0x177d' and (PCI/VF/'device').read_text().strip()=='0xa0f7'
# Actual ownership is checked immediately before granting a scoped lease.
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  for f in (p/'fd').iterdir():
   target=str(f.resolve())
   if target.startswith('/dev/vfio/') and target!='/dev/vfio/vfio':
    assert NODE==53 and (p/'comm').read_text().strip()=='sdp_udp_echo_se' and any(line.endswith(':/system.slice/compin-sdp-echo.service') for line in (p/'cgroup').read_text().splitlines()),('unexpected VFIO owner',p.name)
 except FileNotFoundError:
  continue  # The process exited while /proc was being inspected.
 except PermissionError as exc:
  raise RuntimeError('Cannot establish VFIO ownership for PID '+p.name) from exc
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
try:
 if NODE==53 and 'ActiveState=active' in s['before']['echo']:
  s['echo_stopped']=True;save(s);cmd('systemctl','stop','compin-sdp-echo.service')
 assert driver(VF) is None and driver(SSO) is None
 POOL.mkdir(exist_ok=True);cmd('mount','-t','hugetlbfs','-o','pagesize=2M,mode=0700','none',str(POOL))
 s['pages']=128;s['pool_allocated']=True;save(s);(HP/'nr_hugepages').write_text(str(s['pages']));assert int((HP/'free_hugepages').read_text())==s['pages']
 cmd('ip','link','set','eth0','down')
 for n in [SSO,VF,NIC]:
  s['bound'].append(n);save(s);bind(n,'vfio-pci');assert sorted(x.name for x in (PCI/n/'iommu_group/devices').iterdir())==[n]
 config=json.loads((ROOT/'native-config.json').read_text())
 env=dict(os.environ,TILE_LEGACY_MSIX='1')
 app='tilenic_stage2_dpu' if NODE==53 else 'tilenic_stage2_relay'
 args=[str(ROOT/'source/build'/app),'-l','14,15','--main-lcore=14','-a',NIC,'-a',VF,'-a',SSO+',single_ws=1,tim_rings_lmt=1','--file-prefix='+ROOT.name,'--huge-dir='+str(POOL),'--iova-mode=va','--socket-mem=64','--huge-unlink','--no-telemetry','--','--jobs',str(ROOT/'jobs.txt'),'--front','127.0.0.1:1','--back','127.0.0.1:2','--peer-front','127.0.0.1:3','--peer-back','127.0.0.1:4','--model',str(ROOT/'model.bin'),'--sha',config['model']['sha256'],'--crc',config['model']['crc32']]
 args+=['--trace',str(ROOT/'trace.txt')] if config.get('trace') else ['--rate',str(config['rate_bps'])]
 s['command']=args;save(s)
 with (ROOT/'native.log').open('w') as log:
  child=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT);s['pid']=child.pid;save(s);s['exit_code']=child.wait()
 assert s['exit_code']==0,('application failed',s['exit_code'])
finally:
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 if child and child.poll() is None:
  child.terminate()
  try:child.wait(8)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 s.pop('pid',None);save(s);restore(s)
