"""Sweep endpoint contracts for the native utility iterators."""
import numpy as np
from ahkab.utilities import lin_axis_iterator, log_axis_iterator

def test_linear_endpoint_exact():
    for a,b,n in [(-1e6,0.,1000),(-3.,2.,101),(2.,-3.,101),(0.1,0.3,7)]:
        axis=lin_axis_iterator(a,b,n)
        values=list(axis)
        assert len(values)==n
        assert values[0]==a
        assert values[-1]==b
        assert axis[n-1]==b
        assert axis[n] is None
        assert np.allclose(values,np.linspace(a,b,n),atol=2.e-7)
    one=lin_axis_iterator(5.,5.,1)
    assert list(one)==[5.] and one[0]==5.

def test_log_endpoint_exact():
    for a,b,n in [(1e-6,1e6,1000),(1000.,1.,1000),(.1,.3,7),(1.,1000.,101)]:
        axis=log_axis_iterator(a,b,n)
        values=list(axis)
        assert len(values)==n
        assert values[0]==a
        assert values[-1]==b
        assert axis[n-1]==b
        assert axis[n] is None
        assert np.allclose(values,np.geomspace(a,b,n),rtol=1e-10,atol=1e-15)
