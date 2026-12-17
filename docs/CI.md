# CI speed: what changed and how it was measured

## Changes (v2.2.0)

1. **Dependency caching with uv.** `astral-sh/setup-uv` restores uv's wheel cache from the
   GitHub Actions cache (key: runner, Python version, hash of `requirements*.txt`) and saves
   it after the run. `uv pip install` then links packages from the cache instead of
   downloading and unpacking them. The old workflow used `setup-python`'s `cache: pip`,
   which saves pip's download cache but still unpacks and installs every wheel with pip.
2. **Parallel tests.** `pytest -n auto` (pytest-xdist) starts one worker per CPU.
3. **One math thread per worker.** NumPy/SciPy (OpenBLAS) and scikit-learn use every core by
   default. With four workers that is sixteen threads on four cores, and the first parallel
   run was *slower* than serial (9 min 56 s vs 5 min 12 s). `OMP_NUM_THREADS=1` (and the
   OpenBLAS/MKL equivalents) in CI, plus `tests/conftest.py` for local `-n auto` runs, fixes it.

No test needed changing for parallel runs: the API tests point `RISKKIT_DB` and
`RISKKIT_HEARTBEAT` at `tmp_path`, the research runner writes to `tmp_path`, and offline mode
(`RISKKIT_OFFLINE=1`) never writes the price cache.

## Local measurements

Measured on 2026-12-17 in a 4-vCPU Linux sandbox, Python 3.13, `requirements-lock.txt` +
ruff, arch, hmmlearn, `RISKKIT_OFFLINE=1`. GitHub's standard `ubuntu-latest` runner for a
public repository also has 4 vCPUs, but these are **not** GitHub Actions numbers.

| Step | Before | After | Runs |
|---|---|---|---|
| Test suite (394 tests) | 5 min 1 s serial (5:14, 5:01, 4:56) | 1 min 57 s with `-n auto` (1:57, 1:57, 1:54) | 3 each |
| Install, warm cache | 12-15 s (pip, warm pip cache) | 0.2 s (uv, warm uv cache) | 2 / 1 |
| Install, cold cache | 7 min 6 s (pip) | 15 s (uv) | 1 each |

- The cold-install numbers are dominated by this sandbox's slow network proxy; GitHub runners
  download much faster, so don't quote them.
- On GitHub the cached install also pays for restoring the cache archive (roughly 300 MB
  compressed), typically 5-20 s.
- The thread limit alone, without parallelism, gives 4 min 17 s (one run), so most of the
  gain comes from running in parallel.
- The parallel run can't go below ~80 s on 4 CPUs: `test_forecast_tab_out_of_sample_comparison`
  alone takes that long. Splitting it is the next step if more speed is wanted.

Reproduce: `time pytest -q -p no:cacheprovider` vs `time pytest -q -p no:cacheprovider -n auto`.

## Getting the real GitHub Actions numbers

1. Before pushing this change, open the repository's **Actions** tab, click **CI**, and open the
   last few successful runs on `main`. Each run's summary shows its total duration; click a
   job (for example `test (3.11, requirements-lock.txt)`) to see per-step times, including
   "Install dependencies" (old: the `pip install` step) and the `pytest` step.
2. Push this change. The **first** run fills the uv cache, so its install step is a cold one.
3. Push any small change (or use "Re-run all jobs" on the run) to get a run with a warm cache.
4. Compare the median of 3 runs before and after: the run's total duration (wall clock, what a
   developer waits for) and the `test` job duration. Runner speed varies by tens of seconds
   between runs, so don't compare single runs.
5. To export them: `gh run list --workflow ci.yml --limit 10 --json databaseId,createdAt,updatedAt,conclusion`
   gives start and end times of each run.

The `docker` job runs alongside the test jobs and was not changed, so if it is the slowest
job, the run's total duration is limited by it; quote the `test` job time in that case.
