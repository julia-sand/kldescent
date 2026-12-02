import numpy as np

from kldescent.sde.kl import kl_between_gaussians


def test_kl_between_gaussians():
    covariance = np.array([[2.0, 1.0], [1.0, 2.0]])

    assert np.isclose(kl_between_gaussians(covariance, np.linalg.inv(covariance), 3.0), 0.0)
    assert np.isclose(
        kl_between_gaussians(covariance, np.diag([0.5, 1.0]), 2.0),
        (1 + np.log(2 / 3)) / 2,
    )
