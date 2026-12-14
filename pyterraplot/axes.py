"""
Axes — matplotlib/cartopy-style compositional API for terraplot HTML exports.

Instead of exporting one field with one render style, an Axes collects a
sequence of layer primitives (filled contours, isolines, coastlines, …) and
renders them stacked in call order — the same mental model as matplotlib::

    import pyterraplot as tp
    import pyterraplot.crs as ccrs
    import pyterraplot.feature as cfeature

    ax = tp.Axes(projection=ccrs.Robinson(central_longitude=-100))
    ax.contourf(air, levels=14, cmap="RdBu_r")
    ax.contour(air, levels=14, color="black", linewidth=1.5)
    ax.add_feature(cfeature.LAND)
    ax.coastlines(resolution="50m")
    ax.gridlines(draw_labels=True)
    ax.set_extent([-141, -52, 41, 84])
    ax.set_title("2 m air temperature")
    ax.to_html("plot.html")

Passing a projection object switches to a 2D map; the default (no projection,
or ``ccrs.Globe3D()``) renders the interactive 3D globe.

Layers render stacked in call order, and passing the same DataArray to several
primitives embeds the payload only once.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Iterable
from typing import Any, Sequence

import numpy as np
import xarray as xr

from . import crs as _crs
from . import feature as _feature
from . import geodesy
from .binary import pack_field, pack_frames
from .frames import frame_labels
from .page import IMPORTMAP, SHARED_CSS, colorbar_js, esc, iframe, load_bundle

_FIELD_KINDS = ("pcolormesh", "contourf", "contour")

# matplotlib single-letter colour shorthands.
_COLOR_CODES = {
    "b": "#1f77b4", "g": "#2ca02c", "r": "#d62728", "c": "#17becf",
    "m": "#e377c2", "y": "#bcbd22", "k": "#000000", "w": "#ffffff",
}
_LINESTYLES = ("--", "-.", ":", "-")
_MARKERS = "o.,^v<>sp*+xdD|_"


class Axes:
    """Composable plot container. See the module docstring for usage.

    Parameters
    ----------
    projection : CRS instance, projection name, or None
        ``None`` (default) or :class:`~pyterraplot.crs.Globe3D` renders the
        interactive 3D globe. Any other :mod:`pyterraplot.crs` projection, or
        a terraplot projection name such as ``"naturalEarth"``, renders a flat
        2D map.
    center : (lon, lat), optional
        Map centre; defaults to the projection's central longitude/latitude.
    extent : (lon0, lon1, lat0, lat1), optional
        Initial regional extent, as in cartopy's ``set_extent``.
    spin : bool
        3D globe only — auto-rotate. Default True.
    earth_surface : str
        ``'satellite'`` (default), ``'shaded_relief'`` / ``'stock'``,
        ``'none'`` / ``'outline'``, or an image URL.
    background : str, optional
        Page/map background colour.
    height_px : int, optional
        Fixed map height; defaults to the full viewport.
    tooltip : bool
        2D only — hover readout of lat/lon/value. Default True.
    graticule : bool, optional
        Draw terraplot's default 10° grid. Defaults to True for 2D unless
        :meth:`gridlines` is called, which replaces it.
    """

    def __init__(
        self,
        projection: "_crs.CRS | str | None" = None,
        *,
        center: tuple[float, float] | None = None,
        extent: tuple[float, float, float, float] | None = None,
        spin: bool = True,
        earth_surface: str = "satellite",
        background: str | None = None,
        height_px: int | None = None,
        tooltip: bool = True,
        graticule: bool | None = None,
        _payloads: dict[int, dict[str, Any]] | None = None,
    ):
        self.crs, self.projection, self.globe = self._resolve_projection(projection)

        if center is None and self.crs is not None and not self.crs.is_globe:
            center = self.crs.center
        self.center = center or (0.0, 0.0)

        if extent is None and self.crs is not None:
            extent = getattr(self.crs, "default_extent", None)
        self.extent = extent

        self.spin = spin
        self.earth_surface = earth_surface
        self.background = background
        self.height_px = height_px
        self.tooltip = tooltip
        self.graticule = graticule

        # id(da) -> {"da": da, "var": "P0", "payload": dict} — dedupes payloads
        # shared between primitives (e.g. contourf + contour of one field).
        # A Figure passes its own dict so panels share one registry.
        self._payloads: dict[int, dict[str, Any]] = (
            _payloads if _payloads is not None else {}
        )
        self._calls: list[tuple] = []          # sequential JS-generating ops
        self._title: str | None = None
        self._legend: dict[str, Any] | None = None
        self._legend_entries: list[dict[str, Any]] = []
        self._anim: dict[str, Any] | None = None

    # ── projection resolution ────────────────────────────────────────────────

    @staticmethod
    def _resolve_projection(projection) -> tuple["_crs.CRS | None", str | None, bool]:
        """Normalise the projection argument into (CRS|None, name|None, is_globe)."""
        if isinstance(projection, _crs.CRS):
            if projection.is_transform_only:
                raise TypeError(
                    f"{type(projection).__name__}() is a transform, not a map "
                    "projection — pass it as transform=... to plot()/text(), "
                    "not as projection= to Axes()."
                )
            is_globe = projection.is_globe
            return (projection, None if is_globe else projection.tp_name, is_globe)

        if isinstance(projection, str):
            # A name matching a CRS brings that CRS's parallels and clip angles;
            # any other name goes to terraplot as-is.
            try:
                resolved = _crs.get(projection)
            except ValueError:
                resolved = None
            if resolved is not None and (resolved.is_globe or resolved.is_transform_only):
                resolved = None          # not a drawable flat projection
            return (resolved, projection, False)

        if projection is None:
            return (None, None, True)

        raise TypeError(
            "projection must be a pyterraplot.crs CRS, a projection name, or None; "
            f"got {type(projection).__name__}"
        )

    def _require_2d(self, what: str) -> None:
        if self.globe:
            raise NotImplementedError(
                f"{what} is currently 2D-projection only — construct the Axes "
                "with e.g. projection=ccrs.PlateCarree()"
            )

    # ── field primitives ─────────────────────────────────────────────────────

    def pcolormesh(self, da: xr.DataArray, **opts) -> "Axes":
        """Smooth gradient fill. opts: cmap, alpha, vmin, vmax."""
        return self._field("pcolormesh", da, opts)

    def contourf(self, da: xr.DataArray, **opts) -> "Axes":
        """Banded contour fill. opts: cmap, alpha, vmin, vmax, levels."""
        return self._field("contourf", da, opts)

    def contour(self, da: xr.DataArray, **opts) -> "Axes":
        """Unfilled isolines. opts: levels, cmap or color, alpha, vmin, vmax,
        linewidth (px, >1 = fat line), zorder."""
        return self._field("contour", da, opts)

    def imshow(self, da: xr.DataArray, **opts) -> "Axes":
        """Alias for :meth:`pcolormesh` — matplotlib's name for a raster field."""
        return self._field("pcolormesh", da, opts)

    def quiver(self, u: xr.DataArray, v: xr.DataArray, **opts) -> "Axes":
        """Vector arrows (2D projections only). opts: color, cmap, scale,
        density, linewidth, headSize."""
        self._require_2d("quiver")
        self._check_vector(u, v, "quiver")
        self._register(u)
        self._register(v)
        self._calls.append(("quiver", id(u), id(v), _js_keys(opts)))
        return self

    def barbs(self, u: xr.DataArray, v: xr.DataArray, **opts) -> "Axes":
        """Wind barbs in the standard meteorological convention — a pennant per
        50, a full barb per 10, a half barb per 5, in the units of ``u``/``v``.

        opts: color, cmap, length, density, linewidth, flip (southern-hemisphere
        barb side), and the ``pennant``/``full``/``half`` speed thresholds.
        """
        self._require_2d("barbs")
        self._check_vector(u, v, "barbs")
        self._register(u)
        self._register(v)
        self._calls.append(("barbs", id(u), id(v), _js_keys(opts)))
        return self

    def streamplot(self, u: xr.DataArray, v: xr.DataArray, *, density: float = 1.0,
                   color: str = "rgba(190,215,255,0.85)", linewidth: float = 1.0,
                   step_deg: float = 0.5, max_steps: int = 400,
                   label: str | None = None, **opts) -> "Axes":
        """Streamlines through a vector field.

        Streamlines are integrated in Python (RK4 over the lon/lat grid, see
        :func:`pyterraplot.geodesy.streamlines`) and embedded as geometry, so
        the browser only has to project and draw them.
        """
        self._require_2d("streamplot")
        self._check_vector(u, v, "streamplot")
        lons, lats, uu, vv = _vector_grid(u, v)
        lines = geodesy.streamlines(
            lons, lats, uu, vv,
            density=density, step_deg=step_deg, max_steps=max_steps,
        )
        if not lines:
            return self
        geom = {"type": "MultiLineString", "coordinates": lines}
        style = {"color": color, "linewidth": linewidth, **_js_keys(opts)}
        self._calls.append(("geojson", geom, style))
        self._add_legend_entry(label, "line", style)
        return self

    # ── geographic features ──────────────────────────────────────────────────

    def add_feature(self, feature: "_feature.Feature | str", **style) -> "Axes":
        """Add a cartopy-style map feature.

        ``feature`` is a :mod:`pyterraplot.feature` constant (``cfeature.LAND``)
        or a bare name (``"coastlines"``). Style keywords override the feature's
        own: ``edgecolor``/``color``, ``facecolor``, ``linewidth``, ``alpha``.
        """
        if isinstance(feature, str):
            feature = _feature.Feature(feature)
        opts = feature.to_js(**style)
        if opts.get("scale") == "110m":
            opts.pop("scale")                      # the default needs no mention
        self._calls.append(("feature", feature.name, opts))
        return self

    def coastlines(self, resolution: str = "110m", *, color: str = "#39FF14",
                   linewidth: float | None = None, alpha: float = 0.9,
                   width: float = 2.0) -> "Axes":
        """Continental outlines. ``resolution`` is ``'110m'``, ``'50m'`` or ``'10m'``."""
        return self._line_feature("coastlines", resolution, color,
                                  linewidth if linewidth is not None else width, alpha)

    def borders(self, resolution: str = "110m", *,
                color: str = "rgba(180,180,210,0.5)",
                linewidth: float | None = None, alpha: float = 1.0,
                width: float = 1.0) -> "Axes":
        """National boundaries."""
        return self._line_feature("borders", resolution, color,
                                  linewidth if linewidth is not None else width, alpha)

    def states(self, resolution: str = "110m", *,
               color: str = "rgba(180,180,200,0.35)",
               linewidth: float = 0.5, alpha: float = 1.0) -> "Axes":
        """State / province boundaries."""
        return self._line_feature("states", resolution, color, linewidth, alpha)

    def rivers(self, resolution: str = "110m", *,
               color: str = "rgba(120,170,230,0.7)",
               linewidth: float = 0.6, alpha: float = 1.0) -> "Axes":
        """River centrelines."""
        return self._line_feature("rivers", resolution, color, linewidth, alpha)

    def lakes(self, resolution: str = "110m", *, facecolor: str = "#22406b",
              alpha: float = 1.0) -> "Axes":
        """Filled lakes."""
        return self.add_feature(_feature.LAKES.with_scale(resolution),
                                facecolor=facecolor, alpha=alpha)

    def land(self, resolution: str = "110m", *, facecolor: str = "#3b3b32",
             alpha: float = 1.0) -> "Axes":
        """Filled land polygons, drawn beneath the field layers."""
        return self.add_feature(_feature.LAND.with_scale(resolution),
                                facecolor=facecolor, alpha=alpha)

    def ocean(self, resolution: str = "110m", *, facecolor: str = "#1a2a45",
              alpha: float = 1.0) -> "Axes":
        """Filled ocean polygons, drawn beneath the field layers."""
        return self.add_feature(_feature.OCEAN.with_scale(resolution),
                                facecolor=facecolor, alpha=alpha)

    def cities(self, color: str = "#ffffff", opacity: float = 0.9,
               resolution: str = "110m") -> "Axes":
        """Major cities and populated places, with text labels."""
        opts: dict[str, Any] = {"color": color, "opacity": opacity}
        if resolution != "110m":
            opts["scale"] = resolution
        self._calls.append(("feature", "cities", opts))
        return self

    def stock_img(self) -> "Axes":
        """Blue-marble background image, as in cartopy's ``ax.stock_img()``."""
        self.earth_surface = "shaded_relief"
        return self

    def background_img(self, url: str) -> "Axes":
        """Use an arbitrary equirectangular image as the map background."""
        self.earth_surface = url
        return self

    def _line_feature(self, name: str, resolution: str, color: str,
                      linewidth: float, alpha: float) -> "Axes":
        # Key order matters: colour first keeps the emitted JS readable and
        # stable for callers that assert on it.
        opts: dict[str, Any] = {"color": color, "linewidth": linewidth,
                                "opacity": alpha}
        if resolution != "110m":
            opts["scale"] = resolution
        self._calls.append(("feature", name, opts))
        return self

    # ── gridlines ────────────────────────────────────────────────────────────

    def gridlines(self, *, draw_labels: bool = False,
                  xlocs: Sequence[float] | None = None,
                  ylocs: Sequence[float] | None = None,
                  xstep: float = 30.0, ystep: float = 30.0,
                  color: str = "rgba(255,255,255,0.25)",
                  linewidth: float = 0.6,
                  linestyle: str | None = None,
                  alpha: float = 1.0,
                  dms: bool = False,
                  label_size: float = 10,
                  label_color: str = "rgba(226,232,240,0.92)") -> "Axes":
        """Draw a lat/lon graticule, cartopy-style.

        ``xlocs``/``ylocs`` give explicit meridian/parallel positions; without
        them the grid is regular at ``xstep``/``ystep`` degrees. ``draw_labels``
        annotates each line where it meets the map edge. ``linestyle`` accepts
        matplotlib spellings (``'--'``, ``':'``, ``'-.'``).

        Replaces terraplot's default graticule rather than drawing over it.
        """
        self._require_2d("gridlines")
        opts: dict[str, Any] = {
            "color": color, "linewidth": linewidth, "opacity": alpha,
            "drawLabels": draw_labels, "labelSize": label_size,
            "labelColor": label_color, "dms": dms,
        }
        if xlocs is not None:
            opts["xlocs"] = [float(x) for x in xlocs]
        else:
            opts["xstep"] = float(xstep)
        if ylocs is not None:
            opts["ylocs"] = [float(y) for y in ylocs]
        else:
            opts["ystep"] = float(ystep)
        if linestyle:
            opts["linestyle"] = linestyle
        self._calls.append(("gridlines", opts))
        return self

    # ── point / line / text primitives ───────────────────────────────────────

    def plot(self, lons: Sequence[float] | float, lats: Sequence[float] | float,
             fmt: str | None = None, *,
             transform: "_crs.CRS | None" = None,
             color: str | None = None, linewidth: float | None = None,
             linestyle: str | None = None, alpha: float | None = None,
             marker: str | None = None, markersize: float | None = None,
             fill: str | None = None, closed: bool = False,
             label: str | None = None, **opts) -> "Axes":
        """Draw a line through geographic coordinates.

        ``fmt`` accepts matplotlib's shorthand (``'r--o'``). Pass
        ``transform=ccrs.Geodetic()`` to follow great circles between vertices
        instead of straight lines in lon/lat.
        """
        f_color, f_style, f_marker = _parse_fmt(fmt)
        coords = _as_coords(lons, lats)

        style: dict[str, Any] = {
            "color": color or f_color or "#fbbf24",
            "linewidth": 1.5 if linewidth is None else linewidth,
        }
        ls = linestyle or f_style
        if ls:
            style["linestyle"] = ls
        mk = marker or f_marker
        if mk:
            style["marker"] = mk
            style["markerSize"] = 4 if markersize is None else markersize
        if alpha is not None:
            style["opacity"] = alpha
        if fill:
            style["fill"] = fill
        if closed:
            style["closed"] = True
        if _is_geodetic(transform):
            style["geodesic"] = True
        style.update(_js_keys(opts))

        self._calls.append(("plot", coords, style))
        self._add_legend_entry(label, "line", style)
        return self

    def scatter(self, lons: Sequence[float] | float, lats: Sequence[float] | float,
                *, c: Sequence[float] | None = None,
                s: float | Sequence[float] | None = None,
                color: str | None = None, cmap: str | None = None,
                vmin: float | None = None, vmax: float | None = None,
                alpha: float | None = None, marker: str = "o",
                style_3d: str = "vertical_line", height: float | None = None,
                tooltip: str | dict | None = None,
                tooltips: Sequence[str | dict] | None = None,
                edgecolor: str | None = None, edgewidth: float | None = None,
                label: str | None = None, **opts) -> "Axes":
        """Scatter points or 3D markers at geographic coordinates.

        ``c`` colours points by value through ``cmap``; ``s`` sets the radius.
        ``tooltips`` / ``tooltip`` adds interactive hover metadata cards.
        On 3D globes, ``style_3d`` selects ``'vertical_line'`` (needle), ``'dot'``,
        or ``'pin'``.
        """
        lon_list = [float(x) for x in np.atleast_1d(np.asarray(lons, dtype=float))]
        lat_list = [float(y) for y in np.atleast_1d(np.asarray(lats, dtype=float))]

        style: dict[str, Any] = {"marker": marker, "style": style_3d}
        if height is not None:
            style["height"] = float(height)
        if tooltips is not None:
            style["tooltips"] = list(tooltips)
        elif tooltip is not None:
            style["tooltip"] = tooltip

        if c is not None:
            style["values"] = [float(v) for v in np.asarray(c, dtype=float).ravel()]
            style["cmap"] = cmap or "viridis"
            if vmin is not None:
                style["vmin"] = vmin
            if vmax is not None:
                style["vmax"] = vmax
        else:
            style["color"] = color or "#ef4444"
        if s is not None:
            arr = np.atleast_1d(np.asarray(s, dtype=float))
            if arr.size == 1:
                style["size"] = float(arr[0])
            else:
                style["sizes"] = [float(x) for x in arr]
        if alpha is not None:
            style["alpha"] = alpha
        if edgecolor:
            style["edgeColor"] = edgecolor
        if edgewidth is not None:
            style["edgeWidth"] = edgewidth
        style.update(_js_keys(opts))

        self._calls.append(("scatter", lon_list, lat_list, style))
        self._add_legend_entry(label, "point", style)
        return self

    def text(self, lon: float, lat: float, s: str, *,
             color: str = "#e2e8f0", fontsize: float = 12,
             weight: str | None = None, ha: str = "center",
             va: str = "middle", rotation: float | None = None,
             dx: float = 0, dy: float = 0, outline: bool = True,
             **opts) -> "Axes":
        """Place a text label at a geographic position (2D maps and 3D globe)."""
        anchor = {"center": "middle", "left": "start", "right": "end"}.get(ha, ha)
        baseline = {"center": "middle", "top": "hanging",
                    "bottom": "auto"}.get(va, va)
        style: dict[str, Any] = {
            "color": color, "fontSize": fontsize, "anchor": anchor,
            "baseline": baseline, "dx": dx, "dy": dy, "outline": outline,
        }
        if weight:
            style["fontWeight"] = weight
        if rotation:
            style["rotation"] = rotation
        style.update(_js_keys(opts))
        self._calls.append(("text", float(lon), float(lat), str(s), style))
        return self

    def annotate(self, text: str, xy: tuple[float, float], *,
                 xytext: tuple[float, float] | None = None, **kw) -> "Axes":
        """Label the point ``xy = (lon, lat)``, optionally offset in pixels."""
        dx, dy = xytext if xytext else (0, -12)
        return self.text(xy[0], xy[1], text, dx=dx, dy=dy, **kw)

    def marker(self, lat: float, lon: float, label: str | None = None,
               tooltip: str | dict | None = None,
               style: str = "vertical_line",
               height: float = 2.4,
               color: str = "#ef4444", size: float = 0.22, **opts) -> "Axes":
        """Point or 3D vertical needle marker with optional tooltip and label."""
        m_opts = {
            "lat": float(lat),
            "lon": float(lon),
            "label": label,
            "tooltip": tooltip,
            "style": style,
            "height": height,
            "color": color,
            "size": size,
            **_js_keys(opts)
        }
        self._calls.append(("marker", m_opts))
        return self

    def tissot(self, rad_km: float = 500.0, *,
               lons: Sequence[float] | None = None,
               lats: Sequence[float] | None = None,
               n_samples: int = 80, color: str = "rgba(255,120,120,0.9)",
               facecolor: str = "rgba(255,120,120,0.25)",
               linewidth: float = 1.0, **opts) -> "Axes":
        """Tissot's indicatrices — circles of constant ground radius.

        Distortion shows up as the departure of each projected circle from a
        circle. Defaults to a 30° × 30° global lattice.
        """
        self._require_2d("tissot")
        if lons is None:
            lons = np.arange(-180, 180, 30, dtype=float)
        if lats is None:
            lats = np.arange(-60, 90, 30, dtype=float)
        lon_arr = np.atleast_1d(np.asarray(lons, dtype=float))
        lat_arr = np.atleast_1d(np.asarray(lats, dtype=float))
        if lon_arr.size != lat_arr.size:
            centres = [(x, y) for y in lat_arr for x in lon_arr]
        else:
            centres = list(zip(lon_arr, lat_arr))

        rings = [[geodesy.geodesic_circle(float(x), float(y),
                                          rad_km * 1000.0, n_samples)]
                 for x, y in centres]
        geom = {"type": "MultiPolygon", "coordinates": rings}
        style = {"color": color, "fill": facecolor, "linewidth": linewidth,
                 **_js_keys(opts)}
        self._calls.append(("geojson", geom, style))
        return self

    def add_geometries(self, geoms, crs: "_crs.CRS | None" = None, *,
                       facecolor: str = "none",
                       edgecolor: str = "rgba(200,220,255,0.85)",
                       linewidth: float = 1.0, alpha: float | None = None,
                       label: str | None = None, **opts) -> "Axes":
        """Draw arbitrary geometries through the map projection or 3D globe.

        Accepts a GeoJSON mapping, anything exposing ``__geo_interface__``
        (shapely geometries, geopandas rows), or an iterable of either.
        ``crs`` is accepted for cartopy parity and must describe lon/lat
        coordinates, which is all terraplot consumes.
        """
        if crs is not None and not isinstance(crs, (_crs.PlateCarree, _crs.Geodetic)):
            raise NotImplementedError(
                "add_geometries only reads lon/lat coordinates — pass "
                "crs=ccrs.PlateCarree() (the default) and reproject beforehand "
                f"if your geometries are in {type(crs).__name__}."
            )
        geojson = _to_geojson(geoms)
        style: dict[str, Any] = {"color": edgecolor, "fill": facecolor,
                                 "linewidth": linewidth}
        if alpha is not None:
            style["opacity"] = alpha
        style.update(_js_keys(opts))
        self._calls.append(("geojson", geojson, style))
        self._add_legend_entry(label, "patch", style)
        return self

    # ── extent / view ────────────────────────────────────────────────────────

    def set_extent(self, extents: Sequence[float],
                   crs: "_crs.CRS | None" = None) -> "Axes":
        """Zoom to ``[lon0, lon1, lat0, lat1]``, as in cartopy."""
        if len(extents) != 4:
            raise ValueError(
                "extents must be [lon0, lon1, lat0, lat1]; got "
                f"{len(extents)} values"
            )
        if crs is not None and not isinstance(crs, (_crs.PlateCarree, _crs.Geodetic)):
            raise NotImplementedError(
                "set_extent reads lon/lat degrees — pass crs=ccrs.PlateCarree() "
                f"(the default) rather than {type(crs).__name__}."
            )
        self.extent = tuple(float(x) for x in extents)  # type: ignore[assignment]
        return self

    def get_extent(self) -> tuple[float, float, float, float] | None:
        """The current extent, or None when the view is global."""
        return self.extent

    def set_global(self) -> "Axes":
        """Drop any regional extent and show the whole world."""
        self.extent = None
        return self

    def set_center(self, lon: float, lat: float = 0.0) -> "Axes":
        """Recentre the projection (or the globe's point of view)."""
        self.center = (float(lon), float(lat))
        return self

    # ── labels ───────────────────────────────────────────────────────────────

    def title(self, text: str) -> "Axes":
        """Set the plot title (page title and overlay label)."""
        self._title = text
        return self

    def set_title(self, text: str) -> "Axes":
        """matplotlib spelling of :meth:`title`."""
        return self.title(text)

    def legend(self, *, loc: str = "upper right", title: str | None = None,
               background: str = "rgba(8,8,20,0.78)") -> "Axes":
        """Show a legend for every layer that was given a ``label=``.

        ``loc`` is one of ``'upper left'``, ``'upper right'``, ``'lower left'``,
        ``'lower right'``.
        """
        self._legend = {"loc": loc, "title": title, "background": background}
        return self

    def colorbar(self, da: xr.DataArray | None = None, **opts) -> "Axes":
        """Add a colorbar.

        Parameters
        ----------
        da : optional DataArray whose label (long_name [units]) and data range
             the bar uses. Without it the bar follows the most recent field
             layer, or the animation.
        **opts : terraplot Colorbar options. ``cmap``, ``vmin``, ``vmax``,
            ``scale`` (with ``power``/``linthresh``) and, for a contourf
            layer, ``levels`` default to the field's own, so the bar shows
            exactly the colours on the map.

            orientation : 'horizontal' | 'vertical'
            position    : 'bottom' | 'top' | 'left' | 'right' pins the bar to
                          that edge; by default it sits in the page's bottom
                          dock, above any animation controls
            ticks       : tick count (round values are chosen) or explicit values
            format      : tick labels — '.Nf' (N decimals), '.Ng', 'd' or '.N%'
            label       : title text
            width, height, panel, background

        Example
        -------
        >>> ax.pcolormesh(precip, cmap='YlGnBu', scale='sqrt', vmin=0, vmax=35)
        >>> ax.colorbar(orientation='vertical', position='right',
        ...             ticks=[0, 1, 2, 5, 10, 20, 35], format='.0f')
        """
        target_id = None
        if da is not None:
            if not hasattr(da, "tp"):
                raise TypeError("colorbar(da) expects an xarray DataArray")
            self._register(da)
            target_id = id(da)
        self._calls.append(("colorbar", target_id, opts))
        return self

    def animate(self, da: xr.DataArray, dim: str, *, kind: str = "pcolormesh",
                interval: int = 800, loop: bool = True, controls: bool = True,
                labels: str | Sequence[str] | None = None,
                lon_dim: str | None = None, lat_dim: str | None = None,
                wrap_lon: bool = True, **layer_opts) -> "Axes":
        """Animate a DataArray along ``dim``; static layers stay on top.

        ``kind`` is 'pcolormesh', 'contourf' or 'contour', and ``layer_opts``
        are its options (cmap, vmin, vmax, levels, …). ``controls`` adds a
        play/pause button, a keyboard-operable time slider and a readout of
        the frame label. ``labels`` names the frames: a strftime format for a
        datetime coordinate (``"%a %d %b %H:%M UTC"``), or one string per
        frame; by default datetimes read "2026-12-14 12:00", timedeltas
        "+6 h", and anything else its plain value.
        """
        if self._anim is not None:
            raise ValueError("Only one animate() per Axes")
        if kind not in _FIELD_KINDS:
            raise ValueError(f"kind must be one of {_FIELD_KINDS}, got {kind!r}")
        compact = da.tp.frames_compact(dim=dim, lon_dim=lon_dim, lat_dim=lat_dim,
                                       wrap_lon=wrap_lon)
        if labels is not None:
            for frame, text in zip(compact["frames"], frame_labels(da[dim].values, labels)):
                frame["coord_value"] = text
        self._anim = dict(compact=compact, kind=kind, interval=interval, loop=loop,
                          controls=controls, layer_opts=_js_keys(layer_opts))
        return self

    # ── rendering ────────────────────────────────────────────────────────────

    def to_html(self, path: str | Path, *, title: str = "terraplot",
                binary: bool = True, terraplot_bundle: str | Path | None = None) -> Path:
        html = self._render_html(title=title, binary=binary,
                                 terraplot_bundle=terraplot_bundle)
        p = Path(path)
        p.write_text(html)
        return p

    def savefig(self, path: str | Path, **kw) -> Path:
        """matplotlib spelling of :meth:`to_html`."""
        return self.to_html(path, **kw)

    def _repr_html_(self) -> str:
        return iframe(self._render_html(title=self._title or "terraplot", height_px=420), 440)

    # ── internals ────────────────────────────────────────────────────────────

    def _register(self, da: xr.DataArray, **serialize_kw) -> str:
        key = id(da)
        if key not in self._payloads:
            self._payloads[key] = {
                "da": da,                                   # pin the object: keeps id() valid
                "var": f"P{len(self._payloads)}",
                "payload": da.tp.to_dict(**serialize_kw),
            }
        return self._payloads[key]["var"]

    def _field(self, kind: str, da: xr.DataArray, opts: dict,
               serialize_kw: dict[str, Any] | None = None) -> "Axes":
        if kind not in _FIELD_KINDS:
            raise ValueError(f"unknown field kind {kind!r}")
        if not hasattr(da, "tp"):
            raise TypeError(f"{kind}() expects an xarray DataArray")
        label = opts.pop("label", None)
        var = self._register(da, **(serialize_kw or {}))
        js_opts = _js_keys(opts)
        self._calls.append(("field", kind, var, js_opts))
        self._add_legend_entry(label, "line" if kind == "contour" else "patch",
                               js_opts)
        return self

    @staticmethod
    def _check_vector(u, v, what: str) -> None:
        for arr in (u, v):
            if not hasattr(arr, "tp"):
                raise TypeError(f"{what}(u, v) expects xarray DataArrays")

    def _add_legend_entry(self, label, kind: str, style: dict) -> None:
        if not label:
            return
        self._legend_entries.append({
            "label": label,
            "kind": kind,
            "color": style.get("color") or style.get("fill") or "#fbbf24",
            "linestyle": style.get("linestyle"),
        })

    # ── JS emission ──────────────────────────────────────────────────────────

    def _ctor_js(self, map_var: str, selector: str) -> str:
        """The `const <map_var> = new GeoMap(...)` (or GeoSphere) statement."""
        if self.globe:
            cen_lon, cen_lat = self.center
            alt = 2.5
            if self.extent:
                cen_lon = (self.extent[0] + self.extent[1]) / 2.0
                cen_lat = (self.extent[2] + self.extent[3]) / 2.0
                span = max(abs(self.extent[1] - self.extent[0]), abs(self.extent[3] - self.extent[2]))
                alt = max(1.06, min(2.5, 1.02 + (span / 60.0) * 0.8))   # close-up for regional extents
            opts: dict[str, Any] = {"earthSurface": self.earth_surface, "autoRotate": self.spin}
            if self.background:
                opts["background"] = self.background
            pov = {"lat": round(cen_lat, 2), "lng": round(cen_lon, 2), "altitude": round(alt, 2)}
            return (f"const {map_var} = new GeoSphere({json.dumps(selector)}, {json.dumps(opts)});\n"
                    f"{map_var}.setPointOfView({json.dumps(pov)});")

        opts = {}
        if self.crs is not None:
            opts.update(self.crs.to_js())
        else:
            opts["projection"] = self.projection or "equirectangular"
        # An explicit center= argument wins over the projection's own.
        if "rotate" not in opts:
            opts["center"] = [self.center[0], self.center[1]]
        if self.extent:
            opts["extent"] = list(self.extent)
        opts["background"] = self.background or "transparent"
        opts["earthSurface"] = self.earth_surface
        opts["tooltip"] = bool(self.tooltip)
        if self.graticule is not None:
            opts["graticule"] = bool(self.graticule)
        elif any(c[0] == "gridlines" for c in self._calls):
            # gridlines() supersedes the built-in grid; don't draw both.
            opts["graticule"] = False
        return f"const {map_var} = new GeoMap({json.dumps(selector)}, {json.dumps(opts)});"

    def _layers_js(self, map_var: str, cbar_host_js: str) -> tuple[list[str], dict]:
        """Emit the per-layer statements. Returns (lines, colorbar metadata)."""
        lines: list[str] = []
        for call in self._calls:
            op = call[0]
            if op == "field":
                _, kind, var, opts = call
                lines.append(f"{map_var}.{kind}({var}.lons, {var}.lats, {var}.field, "
                             f"{json.dumps(opts)});")
            elif op == "feature":
                _, name, opts = call
                lines.append(f"{map_var}.addFeature({json.dumps(name)}, {json.dumps(opts)});")
            elif op == "gridlines":
                lines.append(f"{map_var}.gridlines({json.dumps(call[1])});")
            elif op in ("quiver", "barbs"):
                _, uid, vid, opts = call
                u = self._payloads[uid]["var"]
                v = self._payloads[vid]["var"]
                lines.append(f"{map_var}.{op}({u}.lons, {u}.lats, {u}.field, "
                             f"{v}.field, {json.dumps(opts)});")
            elif op == "plot":
                _, coords, style = call
                lines.append(f"{map_var}.plot({json.dumps(coords)}, {json.dumps(style)});")
            elif op == "scatter":
                _, lon_list, lat_list, style = call
                lines.append(f"{map_var}.scatter({json.dumps(lon_list)}, "
                             f"{json.dumps(lat_list)}, {json.dumps(style)});")
            elif op == "text":
                _, lon, lat, text, style = call
                lines.append(f"{map_var}.text({lon}, {lat}, {json.dumps(text)}, "
                             f"{json.dumps(style)});")
            elif op == "geojson":
                _, geom, style = call
                lines.append(f"{map_var}.addGeoJSON({json.dumps(geom)}, "
                             f"{json.dumps(style)});")
            elif op == "marker":
                m = call[1]
                lines.append(f"{map_var}.marker({m['lat']}, {m['lon']}, {json.dumps(m)});")
            elif op == "colorbar":
                _, target_id, cbar_opts = call
                target = self._payloads.get(target_id) if target_id is not None else None
                source = self._colorbar_source(map_var, target)
                if source is None:
                    raise ValueError("colorbar() needs a field layer, an animation, or a DataArray")
                lines.append(self._colorbar_stmt(cbar_host_js, cbar_opts, *source))

        meta = {
            "has_explicit_cbar": any(c[0] == "colorbar" for c in self._calls),
            "fallback": self._colorbar_source(map_var, contours=False),
        }
        return lines, meta

    def _colorbar_source(self, map_var: str, target: dict | None = None,
                         contours: bool = True) -> tuple[dict, dict, str] | None:
        """(field options, payload metadata, JS array of fields) behind a
        colorbar: the target DataArray's, else the newest filled layer's (or,
        with ``contours``, isoline layer's), else the animation's."""
        fields = [c for c in self._calls if c[0] == "field"]
        if target is not None:
            match = next((c for c in reversed(fields) if c[2] == target["var"]), None)
            opts = {**match[3], "_kind": match[1]} if match else {}
            return opts, target["payload"], f"[{target['var']}.field]"
        fills = [c for c in fields if c[1] != "contour"] or (fields if contours else [])
        if fills:
            _, kind, var, opts = fills[-1]
            payload = next(e["payload"] for e in self._payloads.values() if e["var"] == var)
            return {**opts, "_kind": kind}, payload, f"[{var}.field]"
        if self._anim:
            a = self._anim
            return ({**a["layer_opts"], "_kind": a["kind"]}, a["compact"],
                    f"{_anim_vars(map_var)[0]}.frames.map(f => f.field)")
        return None

    @staticmethod
    def _colorbar_stmt(host_js: str, cbar_opts: dict, field_opts: dict,
                       payload: dict, fields_js: str) -> str:
        """Colorbar statement whose colours, range and banding follow the field."""
        cfg = dict(cbar_opts)
        for key in ("cmap", "vmin", "vmax", "scale", "power", "linthresh"):
            if key not in cfg and key in field_opts:
                cfg[key] = field_opts[key]
        if field_opts.get("_kind") == "contourf" and "levels" not in cfg:
            cfg["levels"] = field_opts.get("levels", 12)
        cfg.setdefault("cmap", "viridis")
        cfg.setdefault("label", _payload_label(payload))
        cfg.setdefault("position", None)      # sits in the page's bottom dock
        return colorbar_js(host_js, cfg, fields_js)

    def _colorbar_pinned(self) -> bool:
        """Whether a colorbar is pinned to an edge, rather than docked at the bottom."""
        return any(c[0] == "colorbar" and c[2].get("position") for c in self._calls)

    def _controls_div(self, host_id: str) -> str:
        return f'<div id="{host_id}"></div>' if self._anim and self._anim["controls"] else ""

    def _anim_decl_js(self, map_var: str) -> str:
        """`const F0 = await unpackFrames(…)`, before any layer may read it."""
        if not self._anim:
            return ""
        return f'const {_anim_vars(map_var)[0]} = await unpackFrames("{pack_frames(self._anim["compact"])}");'

    def _anim_start_js(self, map_var: str, controls_host_js: str) -> str:
        if not self._anim:
            return ""
        a = self._anim
        frames_var, anim_var = _anim_vars(map_var)
        opts = {"type": a["kind"], "interval": a["interval"], "loop": a["loop"],
                "layerOptions": a["layer_opts"]}
        js = f"const {anim_var} = {map_var}.animate({frames_var}, {json.dumps(opts)});"
        if a["controls"]:
            js += f"\nnew AnimationControls({controls_host_js}, {anim_var}, {{ position: null }});"
        return js

    def _label_text(self) -> str:
        """The page label: the title, then the main field's "long_name [units]"."""
        source = self._colorbar_source("map")
        parts = [self._title, _payload_label(source[1]) if source else None]
        return " — ".join(p for p in parts if p)

    def _legend_html(self) -> str:
        if not self._legend or not self._legend_entries:
            return ""
        loc = self._legend["loc"]
        vert, horiz = (loc.split() + ["right"])[:2]
        pos = (f"{'top' if vert == 'upper' else 'bottom'}: 3.2rem; "
               f"{'left' if horiz == 'left' else 'right'}: 1rem;")
        rows = []
        for e in self._legend_entries:
            if e["kind"] == "point":
                swatch = (f'<span class="tp-swatch-dot" '
                          f'style="background:{e["color"]}"></span>')
            elif e["kind"] == "line":
                dash = "dashed" if e.get("linestyle") in ("--", "dashed") else \
                       "dotted" if e.get("linestyle") in (":", "dotted") else "solid"
                swatch = (f'<span class="tp-swatch-line" '
                          f'style="border-top:2px {dash} {e["color"]}"></span>')
            else:
                swatch = (f'<span class="tp-swatch-box" '
                          f'style="background:{e["color"]}"></span>')
            rows.append(f'<div class="tp-legend-row">{swatch}'
                        f'<span>{esc(e["label"])}</span></div>')
        title = (f'<div class="tp-legend-title">{esc(self._legend["title"])}</div>'
                 if self._legend.get("title") else "")
        return (f'<div class="tp-legend" style="{pos} '
                f'background:{self._legend["background"]}">{title}'
                + "".join(rows) + "</div>")

    def _render_html(self, *, title: str = "terraplot", binary: bool = True,
                     terraplot_bundle=None, height_px: int | None = None) -> str:
        cbar_host = "document.getElementById('colorbar')"
        lines, meta = self._layers_js("map", cbar_host)
        fallback = ""
        if not meta["has_explicit_cbar"] and meta["fallback"] is not None:
            fallback = self._colorbar_stmt(cbar_host, {}, *meta["fallback"])
        cbar_div = '<div id="colorbar"></div>' if meta["has_explicit_cbar"] or fallback else ""
        pinned = self._colorbar_pinned()
        dock = ("" if pinned else cbar_div) + self._controls_div("controls")
        map_height = f"{height_px or self.height_px}px" if (height_px or self.height_px) else "100vh"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{esc(self._title or title)}</title>
<style>
{SHARED_CSS}
{_LEGEND_CSS}
  #map {{ width: 100vw; height: {map_height}; }}
</style>
</head>
<body>
<div id="map"></div>
<div id="label">{esc(self._label_text())}</div>
{cbar_div if pinned else ""}<div class="tp-dock">{dock}</div>
{self._legend_html()}
{IMPORTMAP}
<script type="module">
{load_bundle(terraplot_bundle)}

{self._ctor_js("map", "#map")}
{chr(10).join(_payload_decls(self._payloads, binary))}
{self._anim_decl_js("map")}
{chr(10).join(lines)}
{self._anim_start_js("map", "document.getElementById('controls')")}
{fallback}
</script>
</body>
</html>"""


# ── shared rendering helpers (also used by Figure) ───────────────────────────

_LEGEND_CSS = """
  .tp-legend {
    position: fixed; z-index: 120; padding: .5rem .7rem; border-radius: 6px;
    border: 1px solid rgba(255,255,255,.14); font-size: .74rem; line-height: 1.6;
    pointer-events: none; color: #e2e8f0;
  }
  .tp-legend-title { font-weight: 600; margin-bottom: .25rem; opacity: .85; }
  .tp-legend-row { display: flex; align-items: center; gap: .45rem; }
  .tp-swatch-dot  { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .tp-swatch-box  { width: 12px; height: 9px; border-radius: 2px; display: inline-block; }
  .tp-swatch-line { width: 14px; height: 0; display: inline-block; }
"""


def _payload_decls(payloads: dict[int, dict[str, Any]], binary: bool) -> list[str]:
    """`const P0 = …` declarations for every registered field payload."""
    decls = []
    for entry in payloads.values():
        if binary:
            decls.append(f'const {entry["var"]} = '
                         f'await unpackField("{pack_field(entry["payload"])}");')
        else:
            decls.append(f'const {entry["var"]} = {json.dumps(entry["payload"])};')
    return decls


def _anim_vars(map_var: str) -> tuple[str, str]:
    """Frames and animation variable names: "map" → F0/A0, "map3" → F3/A3."""
    n = map_var[3:] or "0"
    return f"F{n}", f"A{n}"


def _payload_label(payload: dict) -> str:
    """"long_name [units]" from a field or frames payload."""
    name = payload.get("long_name") or payload.get("name") or ""
    units = payload.get("units", "")
    return f"{name} [{units}]" if units else name


def _js_keys(opts: dict[str, Any]) -> dict[str, Any]:
    """Translate snake_case Python keywords into terraplot's camelCase options."""
    mapping = {
        "line_width": "linewidth",
        "head_size": "headSize",
        "marker_size": "markerSize",
        "edge_color": "edgeColor",
        "edge_width": "edgeWidth",
        "font_size": "fontSize",
        "font_weight": "fontWeight",
        "draw_labels": "drawLabels",
        "label_size": "labelSize",
        "label_color": "labelColor",
        "facecolor": "fill",
        "edgecolor": "color",
    }
    return {mapping.get(k, k): v for k, v in opts.items()}


def _parse_fmt(fmt: str | None) -> tuple[str | None, str | None, str | None]:
    """Split a matplotlib format string like ``'r--o'`` into its three parts."""
    if not fmt:
        return (None, None, None)
    rest = fmt
    color = linestyle = marker = None

    # A colour code only counts in matplotlib's leading position, so 'k--o' is
    # black-dashed-circle while 'o' alone stays a marker.
    if rest and rest[0] in _COLOR_CODES:
        color = _COLOR_CODES[rest[0]]
        rest = rest[1:]
    for ls in _LINESTYLES:                      # '--' before '-' matters
        if ls in rest:
            linestyle = ls
            rest = rest.replace(ls, "", 1)
            break
    for ch in rest:
        if ch in _MARKERS:
            marker = ch
            break
    return (color, linestyle, marker)


def _as_coords(lons, lats) -> list[list[float]]:
    """Zip lon/lat sequences (or scalars) into ``[[lon, lat], …]``."""
    lon_arr = np.atleast_1d(np.asarray(lons, dtype=float))
    lat_arr = np.atleast_1d(np.asarray(lats, dtype=float))
    if lon_arr.size != lat_arr.size:
        raise ValueError(
            f"lons and lats must be the same length; got {lon_arr.size} and "
            f"{lat_arr.size}"
        )
    return [[float(a), float(b)] for a, b in zip(lon_arr, lat_arr)]


def _is_geodetic(transform) -> bool:
    if transform is None:
        return False
    if isinstance(transform, _crs.Geodetic):
        return True
    if isinstance(transform, _crs.PlateCarree):
        return False
    raise NotImplementedError(
        "transform must be ccrs.PlateCarree() (straight in lon/lat) or "
        f"ccrs.Geodetic() (great circles); got {type(transform).__name__}."
    )


def _to_geojson(geoms) -> dict[str, Any]:
    """Coerce GeoJSON mappings, ``__geo_interface__`` objects, or an iterable
    of either into a single GeoJSON object."""
    if hasattr(geoms, "__geo_interface__"):
        return dict(geoms.__geo_interface__)
    if isinstance(geoms, dict):
        return geoms
    if isinstance(geoms, Iterable) and not isinstance(geoms, (str, bytes)):
        parts = [_to_geojson(g) for g in geoms]
        if not parts:
            raise ValueError("add_geometries got an empty geometry collection")
        if len(parts) == 1:
            return parts[0]
        return {"type": "GeometryCollection",
                "geometries": [p.get("geometry", p) for p in parts]}
    raise TypeError(
        "add_geometries expects GeoJSON, an object with __geo_interface__ "
        f"(e.g. a shapely geometry), or an iterable of those; got "
        f"{type(geoms).__name__}"
    )


def _vector_grid(u: xr.DataArray, v: xr.DataArray):
    """Extract aligned (lons, lats, u, v) numpy arrays from two DataArrays."""
    pu = u.tp.to_dict()
    pv = v.tp.to_dict()
    lons = np.asarray(pu["lons"], dtype=float)
    lats = np.asarray(pu["lats"], dtype=float)
    uu = np.array([[np.nan if x is None else x for x in row] for row in pu["field"]],
                  dtype=float)
    vv = np.array([[np.nan if x is None else x for x in row] for row in pv["field"]],
                  dtype=float)
    if uu.shape != vv.shape:
        raise ValueError(
            f"u and v must share a grid; got {uu.shape} and {vv.shape}"
        )
    return lons, lats, uu, vv
