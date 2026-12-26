import numpy as np

from scvelo.core._arithmetic import invert


def test_invert_zeros():
    x = np.array([0., 2., -4.])
    with np.errstate(divide="raise", invalid="raise"):
        result = invert(x)
    np.testing.assert_allclose(result, [np.nan, 0.5, -0.25])
