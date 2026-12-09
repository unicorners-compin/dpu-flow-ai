#!/usr/bin/env python3
"""Export trained CNN/INT8/BNN weights and verify actual native integer/bit kernels."""
import ctypes,json,struct,subprocess
import numpy as np
import torch
from model_selection import ROOT,RUN,RAM,Scorer,FAMILIES,SEEDS,QLayer,data,split_tiles,tensor,positions,sha,save

def export(m,path):
 kind=FAMILIES.index(m.kind);buf=bytearray(b'SCOREV01');layers=[]
 if kind==2:
  b=m.stem;w=(b.conv.weight.detach().cpu().numpy()>=0).reshape(16,81);packed=np.zeros((16,2),np.uint64)
  for o in range(16):
   for j in range(81):
    if w[o,j]:packed[o,j//64]|=np.uint64(1)<<np.uint64(j%64)
  gain=(b.bn.weight/(b.bn.running_var+b.bn.eps).sqrt()).detach().cpu().numpy();bias=(b.bn.bias-b.bn.running_mean*torch.from_numpy(gain).to(b.bn.bias.device)).detach().cpu().numpy()
 else:layers=list(m.stem) if kind==3 else [m.stem]
 layers=[l for l in layers if isinstance(l,QLayer)]+[m.head1,m.head2]
 buf+=struct.pack('<ii',kind,len(layers))
 if kind==2:buf+=packed.astype('<u8').tobytes()+gain.astype('<f4').tobytes()+bias.astype('<f4').tobytes()
 for q in layers:
  l=q.layer;w=l.weight.detach().cpu().numpy();bias=l.bias.detach().cpu().numpy();ci=w.shape[1]*(l.groups if isinstance(l,torch.nn.Conv2d) else 1);co=w.shape[0];k=w.shape[2] if w.ndim==4 else 1
  stride=l.stride[0] if w.ndim==4 else 1;groups=l.groups if w.ndim==4 else 1
  scales=np.maximum(np.max(np.abs(w).reshape(co,-1),axis=1),1e-8)/127 if q.quant else np.ones(co,np.float32)
  buf+=struct.pack('<6if',ci,co,k,stride,groups,int(q.quant),max(float(q.amax)/127,1e-8))
  buf+=bias.astype('<f4').tobytes()+scales.astype('<f4').tobytes()
  buf+=np.rint(w/scales.reshape((co,)+(1,)*(w.ndim-1))).clip(-127,127).astype('i1').tobytes() if q.quant else w.astype('<f4').tobytes()
 path.write_bytes(buf)

def main():
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 rows,images=data();tiles=split_tiles(np.asarray(images));ix=[i for i,r in enumerate(rows) if r['split']=='val'][:16];rgb=np.ascontiguousarray(tiles[ix].reshape(-1,768));ids=np.tile(np.arange(256,dtype=np.uint32),len(ix));rgb.tofile(RAM/'native-tiles.bin')
 lib=ctypes.CDLL(str(ROOT/'build/scorer_family.so'));lib.family_open.argtypes=[ctypes.c_char_p];lib.family_open.restype=ctypes.c_void_p;lib.family_batch.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint];lib.family_close.argtypes=[ctypes.c_void_p]
 results=[]
 for seed in SEEDS:
  for kind in FAMILIES:
   name=f'{kind}-s{seed}';ck=torch.load(RUN/(name+'.pt'),map_location='cpu',weights_only=True);m=Scorer(kind).cuda().eval();m.load_state_dict(ck['state_dict']);p=RUN/(name+'.bin');export(m,p)
   handle=lib.family_open(str(p).encode());assert handle;native=np.empty(len(rgb),np.float32);lib.family_batch(handle,rgb.ctypes.data,ids.ctypes.data,native.ctypes.data,len(rgb));lib.family_close(handle)
   with torch.no_grad():ref=np.concatenate([m(tensor(rgb[k:k+256].reshape(-1,16,16,3)),positions(ids[k:k+256])).cpu().numpy() for k in range(0,len(rgb),256)])
   err=float(np.max(np.abs(native-ref)));rankdiff=int(np.sum(np.argsort(-native.reshape(-1,256),axis=1,kind='stable')!=np.argsort(-ref.reshape(-1,256),axis=1,kind='stable')))
   r=dict(model=name,max_abs_error=err,rank_position_differences=rankdiff,tiles=len(rgb),binary_bytes=p.stat().st_size,sha256=sha(p));results.append(r);print(json.dumps(r),flush=True)
   np.savez(RUN/(name+'-native-check.npz'),native=native,reference=ref,ids=ids)
   # Export rounding differences are reported; physical ordering must use native reference.
   assert err<.02,(name,err)
 save(RUN/'native-export-check.json',results)
if __name__=='__main__':main()
