from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import mwrl  # noqa: E402

BEAM = "Beam FWHM [″]"


@pytest.fixture()
def app():
    script = Path(mwrl.__file__).parent / "interface" / "app.py"
    return AppTest.from_file(str(script), default_timeout=60).run()


def ring_over_beam(app):
    return float(next(m.value for m in app.metric if m.label == "Ring FWHM / beam"))


def test_common_beam_sets_every_band(app):
    field = app.number_input(key="beam_all")
    assert field.value == 0.04
    before = ring_over_beam(app)
    field.set_value(0.08).run()
    assert not app.exception and not app.error
    assert list(app.session_state["band_table"][BEAM]) == [0.08] * 3
    assert app.number_input(key="beam_all").value == 0.08
    assert ring_over_beam(app) == pytest.approx(before / 2, abs=0.01)


def test_common_beam_follows_the_table(app):
    table = app.session_state["band_table"].copy()
    table[BEAM] = [0.08, 0.04, 0.03]
    app.session_state["band_table"] = table
    app.session_state["band_editor_version"] += 1
    app.run()
    assert not app.exception
    assert app.number_input(key="beam_all").value is None
    assert list(app.session_state["band_table"][BEAM]) == [0.08, 0.04, 0.03]  # left alone
    app.number_input(key="beam_all").set_value(0.05).run()
    assert list(app.session_state["band_table"][BEAM]) == [0.05] * 3


def test_too_large_beam_explains_the_fix(app):
    app.number_input(key="beam_all").set_value(0.3).run()
    assert "field of view too small" in app.error[0].value
    assert any("Image size" in i.value for i in app.info)
    next(s for s in app.select_slider if s.label == "Image size [pixels]").set_value(1024).run()
    assert not app.error and not app.exception
