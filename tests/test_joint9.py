import unittest,importlib.util
import numpy as np,pandas as pd
from joint9_data import crop,motion,MOTION_DIM
from joint9_eval import prepare,select
from cv5_split import plan
class TestJoint9(unittest.TestCase):
    def test_crop(self):
        f=np.zeros((100,200,3),np.uint8)
        self.assertEqual(crop(f,[10,20,50,60],1).shape,(40,40,3))
        self.assertIsNone(crop(f,[-100,-100,-50,-50],1))
    def test_motion(self):
        im=np.zeros((32,32),np.uint8)
        a=motion([.1,.1,.3,.5],None,0,None,im,None)
        b=motion([.1,.2,.3,.6],a,.1,0,im+255,im)
        self.assertEqual(b.shape,(MOTION_DIM,));self.assertAlmostEqual(float(b[5]),1.,places=5);self.assertEqual(b[8],1)
        c=motion([.1,.2,.3,.6],b,1,.1,im,im);self.assertEqual(c[9],0)
    def test_selection(self):
        m=pd.DataFrame([dict(video='a',dataset='x',is_fall=1),dict(video='b',dataset='x',is_fall=0),dict(video='c',dataset='x',is_fall=0)])
        d=dict(V=np.repeat(['a','b'],10),T=np.tile(np.arange(10)*.1,2),Y=np.repeat([1,0],10))
        rows=prepare(m,d,np.arange(20));best,_=select(rows,np.repeat([.95,.01],10))
        self.assertEqual(best['sequence_accuracy'],1.);self.assertAlmostEqual(best['accuracy_all_lower_bound'],2/3)
    @unittest.skipUnless(importlib.util.find_spec('torch'),'PyTorch not installed')
    def test_joint(self):
        import torch
        from joint9_model import JointNet,KINDS
        from joint9_train import mil
        x=torch.randn(4,53,68);m=torch.tensor([[1,0,0],[1,1,0],[0,0,0],[1,1,1]],dtype=torch.bool)
        r=torch.randn(4,24,1024);g=torch.randn(4,24,10);q=torch.ones(4,24,dtype=torch.bool);q[3]=False
        for k in KINDS:
            out=JointNet(k)(x,m,r,g,q);self.assertEqual(out.shape,(4,));self.assertTrue(torch.isfinite(out).all());out.mean().backward()
        z=torch.tensor([-2.,2.],requires_grad=True);mil(z,torch.tensor(0.)).backward();self.assertGreater(z.grad[1],0)
if __name__=='__main__':unittest.main()
