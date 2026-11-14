import pytest

import mwrl


def make_config(sigma0=2.5, amax=0.1, temp=20.0, beam=0.04, width=5.0, cal=0.0, npix=512, pix=0.002,
                inference=None, **kw):
    bands = tuple(
        mwrl.ObservationBand(n, f, beam, rms, cal)
        for n, f, rms in (("B3", 100.0, 0.02), ("B6", 230.0, 0.04), ("B7", 345.0, 0.08))
    )
    return mwrl.ExperimentConfig(
        source=mwrl.RingModel(sigma0, amax, temp, 40.0, width),
        bands=bands,
        image=mwrl.ImageGrid(npix, pix),
        inference=inference or mwrl.InferenceConfig(
            mwrl.GridAxis(-3.0, 1.0, 41), mwrl.GridAxis(-2.0, 1.0, 46), mwrl.GridAxis(5.0, 80.0, 31)),
        **kw,
    )


@pytest.fixture(scope="session")
def opacity():
    return mwrl.OpacityTable.load()


@pytest.fixture(scope="session")
def benchmark_sim():
    return mwrl.simulate(make_config())
