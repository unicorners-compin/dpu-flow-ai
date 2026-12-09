"""Build only the selected node's app using the SDK's complete pkg-config link set."""
import argparse,json,re,shlex,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
APPS={52:'tilenic_stage2_relay',53:'tilenic_stage2_dpu'}
def compiler_command(output,app,cflags,libs):
    if app not in APPS.values():raise ValueError('Unknown Stage2 app')
    return ['cc','-O3','-std=c11','-Wall','-Wextra','-Werror','-Wno-misleading-indentation','-ffp-contract=off','-D_GNU_SOURCE','-DALLOW_EXPERIMENTAL_API','-DTN_STAGE2_DPDK',*cflags,'src/'+app+'.c']+(['src/scorer_family.c'] if app==APPS[53] else [])+['src/otx2_legacy_msix.c',*libs,'-Wl,--wrap=otx2_mbox_get_rsp','-lm','-pthread','-latomic','-o',str(output/app)]
def build(output,node):
    output.mkdir(parents=True,exist_ok=True)
    cflags=shlex.split(subprocess.check_output(['pkg-config','--cflags','libdpdk'],text=True));libs=shlex.split(subprocess.check_output(['pkg-config','--static','--libs','libdpdk'],text=True));libdir=Path(subprocess.check_output(['pkg-config','--variable=libdir','libdpdk'],text=True).strip())
    if not (libdir/'librte_event_octeontx2.a').is_file():raise RuntimeError('OCTEONTX2 eventdev static PMD missing from SDK')
    app=APPS[node];command=compiler_command(output,app,cflags,libs);started=time.monotonic();result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True);text=result.stdout+result.stderr;log=output/(app+'.log');log.write_text(text)
    if result.returncode or re.search(r'\bwarning:',text,re.I):raise RuntimeError(app+' compile/link failed or warned; full log='+str(log)+'\n'+text[-4000:])
    metadata=dict(node=node,application=app,elapsed_seconds=time.monotonic()-started,command=command,warnings=0,returncode=result.returncode);(output/(app+'.build.json')).write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--node',type=int,choices=[52,53],required=True);a=p.parse_args();build(a.output,a.node)
