import json

import numpy as np
import pytest
import xarray as xr

import pyterraplot as tp
from pyterraplot import Axes


def make_da(name="air", units="degC", seed=1):
    rng = np.random.default_rng(seed)
    lats = np.linspace(90, -90, 24)
    lons = np.linspace(-180, 180, 48)
    LON, LAT = np.meshgrid(lons, lats)
    return xr.DataArray(
        20 * np.cos(np.deg2rad(LAT)) + rng.standard_normal((24, 48)) * 0.1,
        dims=("lat", "lon"), coords={"lat": lats, "lon": lons},
        name=name, attrs={"units": units, "long_name": "test field"},
    )


class TestAxesGlobe:
    def test_contourf_plus_contour_overlay(self, tmp_path):
        da = make_da()
        ax = Axes(spin=False, earth_surface="none")
        ax.contourf(da, levels=14, cmap="viridis", vmin=-30, vmax=30)
        ax.contour(da, levels=14, color="#000000", linewidth=1.5, vmin=-30, vmax=30)
        out = ax.to_html(tmp_path / "plot.html")
        html = out.read_text()
        assert "map.contourf(P0.lons" in html
        assert "map.contour(P0.lons" in html
        assert '"color": "#000000"' in html
        assert '"linewidth": 1.5' in html
        assert '"earthSurface": "none"' in html
        assert '"autoRotate": false' in html

    def test_payload_deduped_for_shared_field(self, tmp_path):
        da = make_da()
        ax = Axes()
        ax.contourf(da, levels=8, cmap="viridis")
        ax.contour(da, levels=8, color="#000")
        html = ax.to_html(tmp_path / "dedup.html").read_text()
        script = html.rsplit("const map = ", 1)[1]   # user script only, not the bundle
        assert script.count("await unpackField(") == 1
        assert "const P1" not in script and "P1." not in script

    def test_distinct_fields_two_payloads(self, tmp_path):
        a, b = make_da("a"), make_da("b")
        ax = Axes()
        ax.contourf(a, levels=8, cmap="viridis")
        ax.contour(b, levels=4, color="#fff")
        html = ax.to_html(tmp_path / "two.html").read_text()
        assert html.count("await unpackField(") == 2
        assert "P0" in html and "P1" in html

    def test_coastlines_styling(self, tmp_path):
        ax = Axes()
        ax.contourf(make_da(), cmap="viridis")
        ax.coastlines(color="#00F0FF", width=3)
        html = ax.to_html(tmp_path / "cl.html").read_text()
        assert 'addFeature("coastlines", {"color": "#00F0FF"' in html
        assert '"linewidth": 3' in html

    def test_title_in_label_and_doctitle(self, tmp_path):
        ax = Axes()
        ax.contourf(make_da(), cmap="viridis")
        ax.title("my plot")
        html = ax.to_html(tmp_path / "t.html", title="page").read_text()
        assert "my plot" in html

    def test_json_mode_no_unpack(self, tmp_path):
        ax = Axes()
        ax.contourf(make_da(), cmap="viridis")
        html = ax.to_html(tmp_path / "json.html", binary=False).read_text()
        script = html.rsplit("const map = ", 1)[1]
        assert "unpackField" not in script
        assert '"lons"' in script

    def test_repr_html_is_iframe(self):
        ax = Axes()
        ax.contourf(make_da(), cmap="viridis")
        assert ax._repr_html_().startswith("<iframe srcdoc=")

    def test_colorbar_primitive(self, tmp_path):
        da = make_da()
        ax = Axes()
        ax.pcolormesh(da, cmap="plasma")
        ax.colorbar(orientation="vertical", position="right", scale="sqrt", ticks=[0, 5, 10, 20])
        html = ax.to_html(tmp_path / "cbar.html").read_text()
        assert "new Colorbar(document.getElementById('colorbar'), cbarOpts)" in html
        assert '"orientation": "vertical"' in html
        assert '"position": "right"' in html
        assert '"scale": "sqrt"' in html
        assert '"ticks": [0, 5, 10, 20]' in html

    def test_cities_feature(self, tmp_path):
        ax = Axes()
        ax.cities(color="#ffffff", opacity=0.8)
        html = ax.to_html(tmp_path / "cities.html").read_text()
        assert 'addFeature("cities", {"color": "#ffffff", "opacity": 0.8})' in html

    def test_empty_axes_still_renders(self, tmp_path):
        out = Axes().to_html(tmp_path / "empty.html")
        assert "GeoSphere" in out.read_text()


def cbar_opts(html: str) -> str:
    """The options literal of the page's colorbar statement."""
    return html.split("const cbarOpts = ")[1].split(";")[0]


class TestColorbar:
    def test_follows_a_banded_field(self, tmp_path):
        ax = Axes()
        ax.contourf(make_da(), levels=[0, 5, 10, 20], cmap="YlGnBu", scale="sqrt")
        opts = json.loads(cbar_opts(ax.to_html(tmp_path / "c.html").read_text()))
        assert opts["levels"] == [0, 5, 10, 20]
        assert (opts["cmap"], opts["scale"]) == ("YlGnBu", "sqrt")

    def test_contourf_level_count_reaches_the_bar(self, tmp_path):
        ax = Axes()
        ax.contourf(make_da())
        assert json.loads(cbar_opts(ax.to_html(tmp_path / "c.html").read_text()))["levels"] == 12

    def test_smooth_field_bar_is_not_banded(self, tmp_path):
        ax = Axes()
        ax.pcolormesh(make_da(), levels=8)
        assert "levels" not in json.loads(cbar_opts(ax.to_html(tmp_path / "c.html").read_text()))

    def test_explicit_options_win(self, tmp_path):
        ax = Axes()
        ax.pcolormesh(make_da(), cmap="viridis", vmin=0, vmax=30)
        ax.colorbar(cmap="magma", vmax=40, format=".0f", position="right")
        opts = json.loads(cbar_opts(ax.to_html(tmp_path / "c.html").read_text()))
        assert opts | {"label": None} == {"cmap": "magma", "vmin": 0, "vmax": 40, "format": ".0f",
                                          "position": "right", "label": None}

    def test_colorbar_of_a_named_field(self, tmp_path):
        a, b = make_da(name="a", units="K"), make_da(name="b", units="hPa")
        ax = Axes()
        ax.pcolormesh(a, cmap="viridis")
        ax.contourf(b, cmap="magma", levels=6)
        ax.colorbar(a)
        opts = json.loads(cbar_opts(ax.to_html(tmp_path / "c.html").read_text()))
        assert (opts["cmap"], opts["label"]) == ("viridis", "test field [K]")
        assert "levels" not in opts

    def test_docked_by_default_pinned_when_positioned(self, tmp_path):
        ax = Axes()
        ax.pcolormesh(make_da())
        assert '<div class="tp-dock"><div id="colorbar"></div></div>' in \
            ax.to_html(tmp_path / "d.html").read_text()
        ax.colorbar(position="right", orientation="vertical")
        html = ax.to_html(tmp_path / "p.html").read_text()
        assert '<div id="colorbar"></div><div class="tp-dock"></div>' in html

    def test_contour_only_axes_has_no_default_bar(self, tmp_path):
        ax = Axes()
        ax.contour(make_da(), color="#000")
        assert "new Colorbar(" not in ax.to_html(tmp_path / "c.html").read_text()

    def test_colorbar_without_any_field_raises(self, tmp_path):
        ax = Axes()
        ax.colorbar()
        with pytest.raises(ValueError, match="needs a field layer"):
            ax.to_html(tmp_path / "c.html")


class TestEscaping:
    def test_title_and_label_are_escaped(self, tmp_path):
        ax = Axes()
        ax.pcolormesh(make_da(name="</title><script>x()</script>", units="a&b"))
        ax.set_title("<b>T</b>")
        html = ax.to_html(tmp_path / "e.html").read_text()
        assert "<title>&lt;b&gt;T&lt;/b&gt;</title>" in html
        assert "<script>x()" not in html.split("<script")[0] + html.split("</script>")[-1]
        assert "a&amp;b" in html

    def test_js_strings_are_json(self, tmp_path):
        ax = Axes(earth_surface="it's")
        ax.coastlines(color="o'clock")
        html = ax.to_html(tmp_path / "e.html").read_text()
        assert '"earthSurface": "it\'s"' in html
        assert 'addFeature("coastlines", {"color": "o\'clock"' in html


def test_repr_html_errors_are_raised():
    ax = Axes()
    ax.colorbar()
    with pytest.raises(ValueError):
        ax._repr_html_()


class TestAxes2D:
    def test_projection_uses_geomap(self, tmp_path):
        ax = Axes(projection="naturalEarth")
        ax.pcolormesh(make_da(), cmap="RdBu_r")
        ax.contour(make_da(seed=2), levels=6, color="#222", linewidth=1.5)
        ax.coastlines()
        html = ax.to_html(tmp_path / "map.html").read_text()
        assert 'new GeoMap("#map"' in html
        assert "map.pcolormesh(" in html
        assert "map.contour(" in html
        assert 'addFeature("coastlines"' in html

    def test_marker(self, tmp_path):
        ax = Axes(projection="mercator")
        ax.marker(52, -106, label="Prairies")
        html = ax.to_html(tmp_path / "m.html").read_text()
        assert "map.marker(52.0, -106.0" in html

    def test_marker_on_globe(self, tmp_path):
        ax = Axes()
        ax.marker(49.18, -117.72, label="Birchbank", tooltip={"Q": 1940})
        html = ax.to_html(tmp_path / "globe_marker.html").read_text()
        assert "map.marker(49.18, -117.72" in html
        assert "Birchbank" in html
        u = make_da("u"); v = make_da("v")
        with pytest.raises(NotImplementedError):
            ax.quiver(u, v)


class TestAxesAnimate:
    def test_animation_with_static_overlay(self, tmp_path):
        da = make_da().expand_dims(step=range(3))
        ax = Axes(spin=False, earth_surface="none")
        ax.coastlines(color="#39FF14")
        ax.animate(da, dim="step", kind="contourf", levels=10, cmap="viridis")
        html = ax.to_html(tmp_path / "anim.html").read_text()
        assert "await unpackFrames(" in html
        assert "map.animate(F0" in html
        assert 'addFeature("coastlines"' in html

    def test_controls_and_handle(self, tmp_path):
        da = make_da().expand_dims(step=range(3))
        ax = Axes()
        ax.animate(da, dim="step", interval=400, loop=False)
        html = ax.to_html(tmp_path / "anim.html").read_text()
        assert ('const A0 = map.animate(F0, {"type": "pcolormesh", "interval": 400, '
                '"loop": false, "layerOptions": {}});') in html
        assert "new AnimationControls(document.getElementById('controls'), A0" in html

    def test_controls_can_be_left_out(self, tmp_path):
        ax = Axes()
        ax.animate(make_da().expand_dims(step=range(2)), dim="step", controls=False)
        html = ax.to_html(tmp_path / "anim.html").read_text()
        assert "new AnimationControls(" not in html
        assert '<div id="controls">' not in html

    def test_colorbar_spans_every_frame(self, tmp_path):
        ax = Axes()
        ax.animate(make_da().expand_dims(step=range(2)), dim="step", cmap="magma")
        html = ax.to_html(tmp_path / "anim.html").read_text()
        assert "F0.frames.map(f => f.field).map(fieldExtent)" in html
        assert '"cmap": "magma"' in cbar_opts(html)

    def test_second_animate_rejected(self):
        da = make_da().expand_dims(step=range(2))
        ax = Axes()
        ax.animate(da, dim="step")
        with pytest.raises(ValueError):
            ax.animate(da, dim="step")


def test_exported_from_package():
    assert tp.Axes is Axes
