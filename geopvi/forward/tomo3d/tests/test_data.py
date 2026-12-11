import tempfile
import unittest
import numpy as np
from geopvi.forward.tomo3d.io import read_csv, write_csv
from geopvi.forward.tomo3d.results import TravelTimeFields, RayResult
from geopvi.forward.tomo3d._internal.inversion import _PickData, ParameterMap


class DataTests(unittest.TestCase):
    def setUp(self):
        self.sources = np.array([[1.1,2.2,1.3],[2.2,1.3,0.7]])
        self.receivers = np.array([[0.2,0.3,0.1],[3.2,2.3,0.2],[1.2,0.4,0.1]])
        self.values = np.full((2,3,2),np.nan)
        self.values[0,0] = [3.,5.]
        self.values[1,2,1] = 7.

    def data(self, **kwargs):
        return _PickData(self.sources,self.receivers,self.values,[.1,.2],phases=('P','S'),**kwargs)

    def test_dense_order_and_ownership(self):
        d = self.data()
        np.testing.assert_equal(d.dense(d.observed), self.values)
        np.testing.assert_array_equal(d.pairs, [[0,0,0],[0,0,1],[1,2,1]])
        self.values[0,0,0] = 99
        self.sources[:] = 0
        self.assertEqual(d.observed[0],3)
        self.assertNotEqual(d.sources[0,0],0)

    def test_missing_and_invalid(self):
        self.values[0,1,0] = 0; self.values[0,2,0] = 100
        d = self.data()
        self.assertIn(0,d.observed); self.assertIn(100,d.observed)
        self.values[0,1,0] = -1
        with self.assertRaises(ValueError): self.data()
        d = self.data(valid=np.isfinite(self.values) & (self.values != -1))
        self.assertEqual(len(d.observed),4)
        self.values[0,0,0] = np.inf
        with self.assertRaises(ValueError): self.data()
        with self.assertRaises(ValueError): self.data(valid=np.ones(self.values.shape,dtype=bool))

    def test_valid_mask_discards_bad_sigma_only_at_missing(self):
        sigma = np.full(self.values.shape,-99.)
        valid = np.isfinite(self.values); sigma[valid] = .2
        d = _PickData(self.sources,self.receivers,self.values,sigma,valid=valid,phases=('P','S'))
        self.assertEqual(len(d.observed),3)
        sigma[0,0,0] = 0
        with self.assertRaises(ValueError):
            _PickData(self.sources,self.receivers,self.values,sigma,valid=valid,phases=('P','S'))

    def test_sparse_pairs_and_time(self):
        for pairs in ([[0,0,0],[0,0,0]], [[0,0,2],[0,0,0]], [[0.,0.,0.],[0.,1.,0.]]):
            with self.assertRaises(ValueError):
                _PickData(self.sources,self.receivers,[1,2],.1,pairs=pairs,phases=('P','S'))
        d = _PickData(self.sources,self.receivers,[-1],.1,pairs=[[0,0,0]],
                      phases=('P',),time_mode='arrival_offset')
        self.assertEqual(d.observed[0],-1)

    def test_csv_roundtrip_arrays_and_metadata(self):
        with tempfile.TemporaryDirectory() as folder:
            write_csv(folder,self.sources,self.receivers,self.values,[.1,.2],
                source_ids=['eq,1','shot2'],receiver_ids=['AA.S1','BB.S1','AA.S3'],
                reference_times=['t1','t2'])
            other = read_csv(folder)
            self.assertIsInstance(other,dict)
            np.testing.assert_array_equal(other['source_ids'], ['eq,1','shot2'])
            np.testing.assert_array_equal(other['reference_times'], ['t1','t2'])
            d = self.data()
            for name in ('sources','receivers','observed','pairs','sigma'):
                np.testing.assert_array_equal(other[name],getattr(d,name))
            write_csv(folder, **other)
            np.testing.assert_array_equal(read_csv(folder)['observed'], d.observed)

    def test_parameter_pack_masks(self):
        d = self.data(time_mode='arrival_offset')
        v = {'P':np.full((4,5,6),5.),'S':np.full((4,5,6),3.)}
        masks = {p:np.zeros(a.shape,dtype=bool) for p,a in v.items()}
        masks['P'][1,2,3] = True; masks['S'][2,1,4] = True
        pm = ParameterMap(d,v,velocity_free=masks,source_free=[True,False],origin_time_free=[False,True])
        self.assertEqual(pm.ndim,6)
        x = pm.pack(); x[0] = 6; x[-1] = .2
        vv,ss,tt = pm.unpack(x)
        self.assertEqual(vv['P'][1,2,3],6)
        self.assertEqual(vv['P'][0,0,0],5)
        self.assertEqual(tt[1],.2)
        np.testing.assert_array_equal(ss[1],d.sources[1])
        np.testing.assert_allclose(pm.pack(vv,ss,tt),x)


class FieldGeometryTests(unittest.TestCase):
    def test_multilinear_sampling_derivative_and_boundaries(self):
        origin = np.array([-2.,3.,-1.]); h=.5
        x,y,z = np.meshgrid(*(origin[i]+h*np.arange(n) for i,n in enumerate((7,8,6))),indexing='ij')
        f = 2*x+3*y-4*z+x*y*z
        fields = TravelTimeFields((f,),np.array([[0.,4.,0.]]),h,origin)
        p = np.array([[-1.3,4.2,.7],[1.,6.5,1.5],[-2.,3.,-1.]])
        a,b,c=p.T
        np.testing.assert_allclose(fields.sample([p])[0],2*a+3*b-4*c+a*b*c,atol=1e-12)
        np.testing.assert_allclose(fields.spatial_gradient([p])[0],np.array([2+b*c,3+a*c,-4+a*b]).T,atol=1e-12)
        f[:] = 0
        self.assertNotEqual(fields.sample([p])[0][0],0)

    def test_cell_intersection_lengths_and_direction(self):
        ray = RayResult(np.array([[0.,.5,.5],[3.,.5,.5]]),'ok',1.,np.zeros(3),(4,4,4))
        self.assertEqual(ray.cell_lengths(),{(0,0,0):1.,(1,0,0):1.,(2,0,0):1.})
        np.testing.assert_allclose(ray.takeoff_direction,[1,0,0])
        np.testing.assert_allclose(ray.incidence_direction,[1,0,0])
        diagonal = RayResult(np.array([[0.,0.,0.],[3.,3.,3.]]),'ok',1.,np.zeros(3),(4,4,4))
        self.assertAlmostEqual(sum(diagonal.cell_lengths().values()),np.sqrt(27))
        self.assertEqual(len(diagonal.cell_lengths()),3)
        face = RayResult(np.array([[1.,0.,0.],[1.,3.,0.]]),'ok',1.,np.zeros(3),(4,4,4))
        self.assertTrue(all(k[0] == 1 for k in face.cell_lengths()))


if __name__ == '__main__':
    unittest.main()
