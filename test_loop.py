import unittest
import numpy as np
from scene import generate, features, visibility
from learner import initialize, choose, improve, gradient


class TestLoop(unittest.TestCase):
    def test_ray(self):
        b=np.array([[[0.,0.,1.],[0.,-1.,2.]]])
        self.assertEqual(visibility(b,np.array([0]),0)[0],0.)
        self.assertEqual(visibility(b,np.array([0]),4)[0],1.)

    def test_identity_hidden(self):
        b=generate(64,5)
        self.assertTrue(np.all((b.vis>=0)&(b.vis<=1)))
        # 指令侧的三个同形候选交换 ID 后，特征不能泄露哪个是蓝箱。
        q=b.boxes.copy()
        q[:,[0,1]]=q[:,[1,0]]
        np.testing.assert_allclose(features(q,b.side),b.x,atol=1e-12)
        self.assertTrue(np.all(choose(b.x,initialize(10))==0))

    def test_gradient(self):
        rng=np.random.default_rng(3)
        net=initialize(44)
        net[-1]=rng.normal(size=8)
        a,b=rng.random((2,10,4))
        g=gradient(a,b,net)[1]
        for w,d in zip(net,g):
            for ind in np.ndindex(w.shape):
                old=w[ind]
                w[ind]=old+1e-6
                plus=gradient(a,b,net)[0]
                w[ind]=old-1e-6
                minus=gradient(a,b,net)[0]
                w[ind]=old
                self.assertAlmostEqual((plus-minus)/2e-6,d[ind],places=6)

    def test_reject_tie(self):
        x,v=generate(48,36),generate(64,39)
        states,log,_=improve([x,x],v,33,lr=0)
        self.assertFalse(any(t['accepted'] for t in log))
        for w,z in zip(states[0],states[-1]):
            np.testing.assert_array_equal(w,z)

    def test_no_preference(self):
        b=generate(24,1)
        b.vis.fill(1)
        _,log,_=improve([b],generate(24,2),7)
        self.assertEqual(log[0]['pairs'],0)
        self.assertFalse(log[0]['accepted'])


if __name__=='__main__':
    unittest.main()
