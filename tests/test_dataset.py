"""Tests for the Dataset accessor — ds.tp.quiver_html / compare_html."""
import json
import re

import numpy as np
import pytest
import xarray as xr

import pyterraplot  # noqa: F401 — registers the .tp accessors


def layer_opts(html: str, call: str) -> list[dict]:
    """The options object of every ``<call>(…)`` statement in the emitted page."""
    return [json.loads(m) for m in re.findall(re.escape(call) + r"\([^{;]*(\{[^;]*\})\);", html)]


def shared_scale(html: str) -> tuple[float, float]:
    """(vmin, vmax) of compare_html's two panels, which must agree."""
    a, b = (layer_opts(html, f"map{i}.pcolormesh")[0] for i in (0, 1))
    assert (a["vmin"], a["vmax"]) == (b["vmin"], b["vmax"])
    return a["vmin"], a["vmax"]


def make_ds():
    lats = np.linspace(90, -90, 25)
    lons = np.linspace(-180, 175, 48)
    LON, LAT = np.meshgrid(lons, lats)
    u = 20 * np.cos(np.deg2rad(LAT))
    v = 8 * np.sin(np.deg2rad(2 * LON))
    ds = xr.Dataset(
        {"u10": (("lat", "lon"), u),
         "v10": (("lat", "lon"), v),
         "wspd": (("lat", "lon"), np.hypot(u, v)),
         "wspd_b": (("lat", "lon"), np.hypot(u, v) * 1.1)},
        coords={"lat": lats, "lon": lons},
    )
    ds["wspd"].attrs = {"units": "m s-1", "long_name": "10 m wind speed"}
    ds["wspd_b"].attrs = {"units": "m s-1", "long_name": "10 m wind speed (model)"}
    return ds


class TestQuiverHtml:
    def test_basic_structure(self, tmp_path):
        html = make_ds().tp.quiver_html(tmp_path / "q.html",
                                        u="u10", v="v10").read_text()
        assert 'new GeoMap("#map"' in html
        assert "map.quiver(P0.lons, P0.lats, P0.field, P1.field" in html
        assert html.count("await unpackField(") == 2      # u and v

    def test_background_field_is_drawn(self, tmp_path):
        html = make_ds().tp.quiver_html(tmp_path / "q.html", u="u10", v="v10",
                                        background="wspd", cmap="magma").read_text()
        assert layer_opts(html, "map.pcolormesh")[0]["cmap"] == "magma"
        assert html.count("await unpackField(") == 3      # u, v and background

    def test_background_gets_a_colorbar(self, tmp_path):
        """Regression: the colorbar block used to be built and never inserted,
        so a background field rendered with no colour scale at all."""
        html = make_ds().tp.quiver_html(tmp_path / "q.html", u="u10", v="v10",
                                        background="wspd").read_text()
        assert '<div id="colorbar"></div>' in html
        assert "new Colorbar(document.getElementById('colorbar'), cbarOpts)" in html
        assert "[P0.field].map(fieldExtent)" in html     # ranges over the background

    def test_no_dangling_placeholder_or_empty_import(self, tmp_path):
        """The old block imported Colorbar from an empty data: URL, which would
        have thrown in the browser. Colorbar comes from the inlined bundle."""
        html = make_ds().tp.quiver_html(tmp_path / "q.html", u="u10", v="v10",
                                        background="wspd").read_text()
        assert "data:text/javascript;base64,';" not in html
        assert "CBAR_OPTS" not in html

    def test_colorbar_label_from_attrs(self, tmp_path):
        html = make_ds().tp.quiver_html(tmp_path / "q.html", u="u10", v="v10",
                                        background="wspd").read_text()
        assert "10 m wind speed [m s-1]" in html

    def test_cbar_opts_are_honoured(self, tmp_path):
        html = make_ds().tp.quiver_html(
            tmp_path / "q.html", u="u10", v="v10", background="wspd",
            cbar_opts={"orientation": "vertical", "position": "right",
                       "ticks": [0, 10, 20]},
        ).read_text()
        assert '"orientation": "vertical"' in html
        assert '"position": "right"' in html
        assert '"ticks": [0, 10, 20]' in html

    def test_no_background_means_no_colorbar(self, tmp_path):
        html = make_ds().tp.quiver_html(tmp_path / "q.html",
                                        u="u10", v="v10").read_text()
        assert '<div id="colorbar">' not in html
        assert "new Colorbar(" not in html

    def test_vmin_vmax_reach_the_colorbar(self, tmp_path):
        html = make_ds().tp.quiver_html(tmp_path / "q.html", u="u10", v="v10",
                                        background="wspd", vmin=0, vmax=25).read_text()
        assert '"vmin": 0' in html and '"vmax": 25' in html

    def test_label_without_background(self, tmp_path):
        html = make_ds().tp.quiver_html(tmp_path / "q.html",
                                        u="u10", v="v10").read_text()
        assert '<div id="label">u10 / v10</div>' in html

    def test_projection_extent_and_coastlines(self, tmp_path):
        html = make_ds().tp.quiver_html(
            tmp_path / "q.html", u="u10", v="v10", projection="orthographic",
            center=(-95, 60), extent=(-141, -52, 41, 84), coastlines=True,
        ).read_text()
        ctor = layer_opts(html, "new GeoMap")[0]
        assert ctor["projection"] == "orthographic"
        assert ctor["extent"] == [-141, -52, 41, 84]
        assert 'map.addFeature("coastlines"' in html

    def test_coastlines_off(self, tmp_path):
        html = make_ds().tp.quiver_html(tmp_path / "q.html", u="u10", v="v10",
                                        coastlines=False).read_text()
        assert 'addFeature("coastlines"' not in html

    def test_quiver_styling_options(self, tmp_path):
        html = make_ds().tp.quiver_html(
            tmp_path / "q.html", u="u10", v="v10",
            quiver_cmap="plasma", quiver_density=3, quiver_scale=30,
        ).read_text()
        opts = layer_opts(html, "map.quiver")[0]
        assert (opts["density"], opts["scale"], opts["cmap"]) == (3, 30, "plasma")

    def test_missing_variable_raises(self, tmp_path):
        with pytest.raises(KeyError):
            make_ds().tp.quiver_html(tmp_path / "q.html", u="nope", v="v10")


class TestCompareHtml:
    def test_two_panels_share_a_scale(self, tmp_path):
        html = make_ds().tp.compare_html(tmp_path / "c.html",
                                         a="wspd", b="wspd_b").read_text()
        assert html.count("new GeoMap(") == 2
        assert '<div class="tp-panel-title">wspd</div>' in html
        assert '<div class="tp-panel-title">wspd_b</div>' in html
        assert "new Colorbar(document.getElementById('fig-cbar')" in html

    def test_symmetric_scale_is_centred_on_zero(self, tmp_path):
        html = make_ds().tp.compare_html(tmp_path / "c.html", a="wspd",
                                         b="wspd_b", symmetric=True).read_text()
        vmin, vmax = shared_scale(html)
        assert vmin == pytest.approx(-vmax)

    def test_explicit_range_respected(self, tmp_path):
        html = make_ds().tp.compare_html(tmp_path / "c.html", a="wspd",
                                         b="wspd_b", vmin=-5, vmax=5).read_text()
        assert shared_scale(html) == (-5.0, 5.0)
