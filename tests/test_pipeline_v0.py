import sys
from pathlib import Path
import unittest
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pipeline_v0 import Codec, pack, unpack, block_indices, allocate, tiles, canvas
from pipeline_v0_sim import simulate


class V0Tests(unittest.TestCase):
    def test_roundtrip_and_rejection(self):
        rng=np.random.default_rng(8);h='01'*32
        base=rng.integers(256,size=(16,3),dtype=np.uint8)
        z1=rng.integers(-127,128,size=(16,6),dtype=np.int8);z2=z1[::-1].copy()
        for levels in [np.zeros(16,np.uint8),np.ones(16,np.uint8),np.full(16,2,np.uint8),np.arange(16,dtype=np.uint8)%3]:
            p=pack(1,17,h,base,z1,z2,levels);f,b,bb,a,c,l=unpack(p,h)
            self.assertEqual((f,b),(1,17));np.testing.assert_array_equal(bb,base);np.testing.assert_array_equal(l,levels)
            np.testing.assert_array_equal(a[levels>=1],z1[levels>=1]);np.testing.assert_array_equal(c[levels>=2],z2[levels>=2])
            self.assertEqual(len(p),76+6*int(levels.sum()))
            with self.assertRaises(ValueError):unpack(p[:-1],h)
            with self.assertRaises(ValueError):unpack(p,'02'*32)
            q=bytearray(p);q[-1]^=1
            with self.assertRaises(ValueError):unpack(bytes(q),h)

    def test_sparse_decode_and_layout(self):
        torch.set_num_threads(1);torch.manual_seed(8)
        c=Codec().eval();x=torch.rand(16,3,16,16);levels=torch.arange(16)%3
        with torch.no_grad():
            b,h=c.analyze(x);z1,z2=c.residuals(h)
            s1,s2=c.selected_residuals(h,levels)
            torch.testing.assert_close(s1[levels>=1],z1[levels>=1],atol=0,rtol=0)
            torch.testing.assert_close(s2[levels>=2],z2[levels>=2],atol=0,rtol=0)
            dense=c.decode(b,z1,z2,levels);sparse=c.decode(b,z1,z2,levels,True)
        torch.testing.assert_close(dense,sparse,atol=1e-6,rtol=1e-6)
        im=torch.arange(3*64*64).reshape(1,3,64,64)
        torch.testing.assert_close(canvas(tiles(im),64),im)
        self.assertEqual(len(np.unique(block_indices())),4096)
        calls=[]
        handle=c.e2.register_forward_hook(lambda *args:calls.append(1))
        with torch.no_grad():c.selected_residuals(h,torch.ones(16,dtype=torch.long))
        handle.remove();self.assertEqual(calls,[])

    def test_allocation_constraints(self):
        gain=np.array([[1,5],[2,-1],[-1,8],[3,4]],float)
        levels=allocate(gain,5,stage_caps=(2,1))
        self.assertLessEqual(int(levels.sum()),5)
        self.assertLessEqual(int((levels>=1).sum()),2)
        self.assertLessEqual(int((levels>=2).sum()),1)
        self.assertEqual(levels[2],0)

    def test_link_accounting_and_pipeline_causality(self):
        costs=dict(e1=.001,e2=.002,pack=.0001,unpack=.0001,dlo=.003,dhi=.004,merge=.0001,prepare=.01)
        levels=np.array([np.arange(16)%3]*8)
        sizes=[76+6*int(q.sum()) for q in levels]
        for mapping in ['pipeline','replica']:
            result=simulate(levels,sizes,costs,mapping=mapping)
            self.assertEqual(result['wire_bytes'],sum(sizes)+86*8)
            self.assertGreaterEqual(result['complete_s'],1.024+.01+.02+result['serialization_s'])
            for i in range(8):
                t=[r for r in result['trace'] if r['block']==i]
                self.assertTrue(all(b['start_s']>=a['end_s'] for a,b in zip(t,t[1:])))
        zero=np.zeros((8,16),np.uint8)
        r=simulate(zero,[76]*8,costs)
        self.assertEqual(r['stage_work_s']['e1'],0)
        self.assertEqual(r['stage_work_s']['e2'],0)


if __name__=='__main__':unittest.main()
