"""PSS result rows must match the output header before writing."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from ahkab.circuit import Circuit
from ahkab.results import pss_solution


class TestPssResultShape(unittest.TestCase):
    def make_solution(self,path):
        c=Circuit('passive test')
        c.add_vsource('V1','a','0',0.)
        c.add_resistor('R1','a','b',100.)
        c.add_resistor('R2','b','0',100.)
        return pss_solution(c,'test',1.,str(path))

    def test_bad_row_counts_preserve_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'result.csv'
            sentinel=b'previous\n'
            path.write_bytes(sentinel)
            for t,x in [(np.zeros((2,3)),np.ones((3,3))),
                        (np.zeros((1,3)),np.ones((2,3))),
                        (np.zeros((1,3)),np.ones((4,3)))]:
                with self.subTest(time=t.shape,data=x.shape):
                    sol=self.make_solution(path)
                    with self.assertRaises(ValueError):
                        sol.set_results(t,x)
                    self.assertEqual(path.read_bytes(),sentinel)
                    self.assertFalse(sol._init_file_done)

    def test_valid_data_and_bad_followup(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'result.csv'
            sol=self.make_solution(path)
            self.assertEqual(sol.variables,['T','Va','Vb','I(V1)'])
            t=np.array([[0.,.25,.5,1.]])
            x=np.arange(12,dtype=float).reshape(3,4)
            sol.set_results(t,x)
            np.testing.assert_allclose(sol.asarray(),np.concatenate((t,x),axis=0))
            previous=path.read_bytes()
            for badtime,baddata in [(t,np.zeros((2,4))), (np.zeros((2,4)),x),
                                    (t,np.zeros((3,5))), (t.reshape(-1),x), (t,x.ravel())]:
                with self.subTest(time=badtime.shape,data=baddata.shape):
                    with self.assertRaises(ValueError):
                        sol.set_results(badtime,baddata)
                    self.assertEqual(path.read_bytes(),previous)
            np.testing.assert_allclose(sol.asarray(),np.concatenate((t,x),axis=0))
