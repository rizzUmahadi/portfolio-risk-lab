import numpy as np
import pandas as pd
import pytest

from riskkit import estimators as est
from riskkit import optimize as opt


def _returns(n=120, p=8, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(p, p))
    true_cov = (a @ a.T / p + np.eye(p)) * 1e-4
    x = rng.multivariate_normal(np.zeros(p), true_cov, size=n)
    return pd.DataFrame(x, columns=[f"A{i}" for i in range(p)]), true_cov


def test_ledoit_wolf_identity_matches_sklearn():
    sk = pytest.importorskip("sklearn.covariance")
    r, _ = _returns()
    ours, s = est.ledoit_wolf_identity(r)
    ref = sk.LedoitWolf().fit(r.to_numpy())
    assert np.allclose(ours.to_numpy(), ref.covariance_, rtol=1e-10, atol=1e-14)
    assert s == pytest.approx(ref.shrinkage_)


@pytest.mark.parametrize("fn", [est.ledoit_wolf_identity, est.ledoit_wolf_constant_correlation])
def test_shrunk_covariance_is_valid(fn):
    r, _ = _returns(n=20, p=30)          # fewer days than assets: sample cov is singular
    cov, s = fn(r)
    assert 0 <= s <= 1
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov.to_numpy()).min() > 0      # well-conditioned
    assert np.linalg.matrix_rank(r.cov().to_numpy()) < 30     # the sample one is not


def test_constant_correlation_preserves_variances():
    r, _ = _returns()
    cov, _ = est.ledoit_wolf_constant_correlation(r)
    sample = r.cov(ddof=0).to_numpy()
    assert np.allclose(np.diag(cov), np.diag(sample))


def test_shrinkage_reduces_estimation_error_on_average():
    errs_sample, errs_lw = [], []
    for seed in range(20):
        r, true_cov = _returns(n=60, p=15, seed=seed)
        errs_sample.append(np.linalg.norm(r.cov(ddof=0).to_numpy() - true_cov))
        errs_lw.append(np.linalg.norm(est.ledoit_wolf_constant_correlation(r)[0].to_numpy() - true_cov))
    assert np.mean(errs_lw) < np.mean(errs_sample)


def test_lots_of_data_means_little_shrinkage():
    r, _ = _returns(n=20_000, p=5)
    assert est.ledoit_wolf_constant_correlation(r)[1] < 0.05
    assert est.ledoit_wolf_identity(r)[1] < 0.05


def test_estimate_inputs_dispatch():
    r, _ = _returns()
    for m in ["sample", "lw_cc", "lw_identity"]:
        mu, cov = opt.estimate_inputs(r, cov_method=m)
        assert cov.shape == (8, 8)
    with pytest.raises(ValueError):
        opt.estimate_inputs(r, cov_method="nope")
