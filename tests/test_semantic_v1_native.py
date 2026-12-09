"""Native numerical and allocation contract tests before DPU deployment."""
import sys,unittest,tempfile,subprocess
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from semantic_v1 import Codec,Policy,QUOTAS,allocate,tiles,pool,export

class NativeContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.manual_seed(2419)
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        cls.codec=Codec().eval();cls.local=Policy(True).eval();cls.global_=Policy().eval()
        export(cls.codec,cls.local,cls.global_,.03,cls.root/'model.bin')
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_tile_bytes_and_reconstruction(self):
        data=np.random.default_rng(22).integers(0,256,(24,16,16,3),dtype=np.uint8)
        data[:3]=np.array([0,127,255],np.uint8)[:,None,None,None]
        data.tofile(self.root/'input.rgb');x=torch.from_numpy(data.copy()).permute(0,3,1,2).float()/255
        with torch.no_grad():
            b,h=self.codec.analyze(x)
            for mode in range(3):
                subprocess.run([str(ROOT/'build/sv1_check'),str(self.root/'model.bin'),str(self.root/'input.rgb'),str(self.root/'output.bin'),str(mode)],check=True)
                n=(51,195,768)[mode];out=np.fromfile(self.root/'output.bin',np.uint8).reshape(len(data),n+768)
                if mode==2:expected=data.reshape(len(data),768);rec=expected
                else:
                    z=self.codec.encode(h,mode)
                    expected=np.concatenate([(b.flatten(1)*255).round().byte().numpy(),(z.flatten(1)*127).round().to(torch.int8).numpy().view(np.uint8)],1)
                    rec=(self.codec.decode(b,z,mode).permute(0,2,3,1)*255).round().byte().numpy().reshape(len(data),768)
                np.testing.assert_array_equal(out[:,:n],expected)
                diff=np.abs(out[:,n:].astype(int)-rec.astype(int));self.assertLessEqual(int(diff.max()),1)
                if mode==2:self.assertEqual(int(diff.max()),0)
    def test_global_policy_and_allocator(self):
        rgb=np.random.default_rng(23).integers(0,256,(256,256,3),dtype=np.uint8);rgb.tofile(self.root/'frame.rgb')
        x=torch.from_numpy(rgb.copy()).permute(2,0,1)[None].float()/255
        with torch.no_grad():
            b,h=self.codec.analyze(tiles(x))
            for mode,p in [(5,self.local),(6,self.global_)]:
                subprocess.run([str(ROOT/'build/sv1_check'),str(self.root/'model.bin'),str(self.root/'frame.rgb'),str(self.root/'plan.bin'),str(mode)],check=True)
                raw=(self.root/'plan.bin').read_bytes();actions=np.frombuffer(raw[:256],np.uint8);gain=np.frombuffer(raw[256:],'<f4').reshape(256,2)
                expected=p(x,pool(h)[None],b.reshape(1,256,3),torch.tensor(QUOTAS[2])/256).sinh().mul(.03)[0].numpy()
                np.testing.assert_allclose(gain,expected,atol=2e-6,rtol=2e-4)
                np.testing.assert_array_equal(actions,allocate(gain,QUOTAS[2]))
    def test_invalid_model_rejected(self):
        bad=self.root/'bad.bin';bad.write_bytes((self.root/'model.bin').read_bytes()[:-1])
        r=subprocess.run([str(ROOT/'build/sv1_check'),str(bad),'/dev/null',str(self.root/'bad-output'), '2'])
        self.assertNotEqual(r.returncode,0)

if __name__=='__main__':unittest.main()
