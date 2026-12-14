"""
xarray accessor: da.tp.*

Registered automatically when pyterraplot is imported.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import xarray as xr

from .axes import Axes
from .frames import frame_labels
from .page import iframe
from .serialize import serialize


@xr.register_dataarray_accessor("tp")
class TerraplotAccessor:
    """
    Cartopy-style plotting on a terraplot 3D globe, from xarray.

    Usage
    -----
    import pyterraplot                # registers .tp accessor
    import xarray as xr

    ds  = xr.open_dataset("ecmwf_s2s.nc")
    t2m = ds["2m_temperature"].isel(time=0)

    # Export for the browser
    t2m.tp.to_json("field.json")

    # Live-serve from Python (requires pyterraplot[serve])
    t2m.tp.serve(port=8765)

    # Get raw dict (pass directly to your own FastAPI route etc.)
    payload = t2m.tp.to_dict()
    """

    def __init__(self, da: xr.DataArray) -> None:
        self._da = da

    # ── Serialisation ──────────────────────────────────────────────────────────

    def to_dict(
        self,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
    ) -> dict[str, Any]:
        """Return the terraplot JSON payload as a Python dict."""
        return serialize(self._da, lon_dim=lon_dim, lat_dim=lat_dim, wrap_lon=wrap_lon)

    def to_json(
        self,
        path: str | Path,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
    ) -> Path:
        """Write JSON file consumable by terraplot FieldLayer."""
        p = Path(path)
        serialize(self._da, lon_dim=lon_dim, lat_dim=lat_dim, wrap_lon=wrap_lon, path=p)
        return p

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
        crs: str = "EPSG:4326",
    ):
        """Export to a Cloud-Optimized GeoTIFF (requires ``pyterraplot[raster]``).

        Returns the output ``Path`` when ``path`` is given, else the COG bytes.
        """
        from .cog import to_cog as _to_cog
        return _to_cog(self._da, path, lon_dim=lon_dim, lat_dim=lat_dim,
                       wrap_lon=wrap_lon, crs=crs)

    # ── Live server ───────────────────────────────────────────────────────────

    def serve(
        self,
        port: int = 8765,
        host: str = "127.0.0.1",
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
        open_browser: bool = False,
    ) -> None:
        """
        Start a local HTTP server that serves this field at GET /field.
        The browser fetches it and passes directly to terraplot FieldLayer.

        Requires: pip install pyterraplot[serve]
        """
        from .server import serve as _serve

        payload = self.to_dict(lon_dim=lon_dim, lat_dim=lat_dim, wrap_lon=wrap_lon)
        _serve(payload, host=host, port=port, open_browser=open_browser)

    # ── Multi-step / ensemble helpers ─────────────────────────────────────────

    def frames(
        self,
        dim: str,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Serialise each slice along `dim` as a separate frame dict.
        Useful for forecast lead-time animation.

        Example
        -------
        # Returns list of dicts, one per lead time
        steps = ds["t2m"].tp.frames(dim="time")
        json.dump(steps, open("frames.json", "w"))
        """
        slices = [
            serialize(
                self._da.isel({dim: i}),
                lon_dim=lon_dim,
                lat_dim=lat_dim,
                wrap_lon=wrap_lon,
            )
            for i in range(self._da.sizes[dim])
        ]
        for i, (s, label) in enumerate(zip(slices, frame_labels(self._da[dim].values))):
            s["frame"] = i
            s["coord_value"] = label
        return slices

    def frames_to_json(
        self,
        path: str | Path,
        dim: str,
        **kwargs,
    ) -> Path:
        """Write all frames to a single JSON file."""
        p = Path(path)
        p.write_text(json.dumps(self.frames(dim=dim, **kwargs)))
        return p

    def frames_compact(
        self,
        dim: str,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
    ) -> dict[str, Any]:
        """
        Compact multi-frame format: lons/lats stored once, only fields repeated.

        Returns { lons, lats, frames: [{ field, frame, coord_value }, ...] }

        This is what terraplot's animate() compact-format branch expects.
        Useful for S2S lead-time animations — avoids duplicating the grid
        per frame, cutting payload size by ~60 %.

        Example
        -------
        payload = ds["t2m"].tp.frames_compact(dim="time")
        json.dump(payload, open("frames_compact.json", "w"))
        """
        slices = self.frames(dim, lon_dim=lon_dim, lat_dim=lat_dim, wrap_lon=wrap_lon)
        first = slices[0]
        return {
            "lons":      first["lons"],
            "lats":      first["lats"],
            "name":      first["name"],
            "units":     first["units"],
            "long_name": first["long_name"],
            "frames":    [{"field": s["field"], "frame": s["frame"], "coord_value": s["coord_value"]}
                          for s in slices],
        }

    def frames_compact_to_json(
        self,
        path: str | Path,
        dim: str,
        **kwargs,
    ) -> Path:
        """Write compact frames to a single JSON file."""
        p = Path(path)
        p.write_text(json.dumps(self.frames_compact(dim=dim, **kwargs)))
        return p

    # ── HTML export ──────────────────────────────────────────────────────────

    def _repr_html_(self) -> str | None:
        """Inline globe in Jupyter for a 2-D array; None lets xarray show its own repr."""
        if self._da.ndim != 2:
            return None
        ax = Axes()
        ax.pcolormesh(self._da, cmap="viridis", alpha=0.85)
        return iframe(ax._render_html(title=str(self._da.name or "field"), height_px=420), 440)

    def to_html(
        self,
        path: str | Path,
        *,
        kind: str = "pcolormesh",
        title: str = "terraplot",
        cmap: str = "viridis",
        alpha: float = 0.7,
        vmin: float | None = None,
        vmax: float | None = None,
        levels: int | Sequence[float] = 12,
        projection: str | None = None,
        coastlines: bool | None = None,
        coastline_color: str = "#39FF14",
        coastline_width: float = 2.0,
        center: tuple[float, float] = (0, 0),
        extent: tuple[float, float, float, float] | None = None,
        binary: bool = True,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
        terraplot_bundle: str | Path | None = None,
        earth_surface: str = "satellite",
        spin: bool = True,
        colorbar: dict | None = None,
        borders: bool = False,
        borders_color: str = "#000000",
        borders_width: float = 0.8,
        cities: bool = False,
        cities_color: str = "#ffffff",
    ) -> Path:
        """
        Export a self-contained HTML page of the field — a one-call shortcut
        for the matching :class:`~pyterraplot.Axes` plot.

        Parameters
        ----------
        path        : output file path (.html)
        kind        : 'pcolormesh' (smooth), 'contourf' (banded) or 'contour'
        title       : page title
        cmap        : colormap name (any terraplot Colormaps key)
        alpha       : field opacity (0-1)
        vmin, vmax  : colormap range; from the data if None
        levels      : contourf/contour band count or explicit edges (default 12)
        projection  : 2D map projection name, or None for the 3D globe.
                      Supported: 'equirectangular' (= 'PlateCarree'), 'mercator',
                      'orthographic', 'naturalEarth', 'stereographic',
                      'azimuthalEqualArea', 'albers', 'lambertConformal',
                      'gnomonic'.
        coastlines  : draw continental outlines (default True for 2D maps,
                      False for the 3D globe — pass True for the neon-outline
                      look over a plain globe).
        coastline_color, coastline_width : coastline stroke (width > 1 draws
                      thick lines).
        center      : (lon, lat) map centre
        extent      : (lon0, lon1, lat0, lat1) regional zoom, like cartopy set_extent
        binary      : embed gzip-compressed float32 rather than JSON (default
                      True; 3-6× smaller pages).
        terraplot_bundle : path to terraplot dist/terraplot.js; auto-detected
                           if None (looks for sibling repo ../terraplot)
        earth_surface : 'satellite' (night lights, default), 'shaded_relief' |
                      'stock' (blue marble), 'outline' | 'none' (plain sphere),
                      or an image URL.
        spin        : auto-rotate the 3D globe (default True).
        colorbar    : terraplot Colorbar options — see :meth:`Axes.colorbar`.
        borders, borders_color, borders_width : country borders.
        cities, cities_color : city labels.
        """
        ax = _shortcut_axes(projection, center, extent, earth_surface, spin, coastlines,
                            coastline_color, coastline_width, borders, borders_color,
                            borders_width, cities, cities_color)
        ax._field(kind, self._da, _shortcut_field_opts(kind, cmap, alpha, vmin, vmax, levels),
                  {"lon_dim": lon_dim, "lat_dim": lat_dim, "wrap_lon": wrap_lon})
        ax.colorbar(**(colorbar or {}))
        return ax.to_html(path, title=title, binary=binary, terraplot_bundle=terraplot_bundle)

    def frames_to_html(
        self,
        path: str | Path,
        dim: str,
        *,
        kind: str = "pcolormesh",
        title: str = "terraplot",
        cmap: str = "viridis",
        alpha: float = 0.7,
        vmin: float | None = None,
        vmax: float | None = None,
        levels: int | Sequence[float] = 12,
        projection: str | None = None,
        coastlines: bool | None = None,
        center: tuple[float, float] = (0, 0),
        extent: tuple[float, float, float, float] | None = None,
        interval: int = 700,
        labels: str | Sequence[str] | None = None,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
        terraplot_bundle: str | Path | None = None,
        earth_surface: str = "satellite",
        spin: bool = True,
        coastline_color: str = "#39FF14",
        coastline_width: float = 2.0,
        colorbar: dict | None = None,
        borders: bool = False,
        borders_color: str = "#000000",
        borders_width: float = 0.8,
        cities: bool = False,
        cities_color: str = "#ffffff",
    ) -> Path:
        """
        Export a self-contained animated HTML page, with a play/pause button,
        a keyboard-operable time slider and a frame readout. Frames travel as
        gzip-compressed float32, so a year of global fields stays a few MB.

        ``dim`` is the dimension to animate over, ``interval`` the ms between
        frames, and ``labels`` a strftime format or one label per frame (see
        :meth:`Axes.animate`). The other parameters are as for :meth:`to_html`.
        """
        ax = _shortcut_axes(projection, center, extent, earth_surface, spin, coastlines,
                            coastline_color, coastline_width, borders, borders_color,
                            borders_width, cities, cities_color)
        ax.animate(self._da, dim, kind=kind, interval=interval, labels=labels,
                   lon_dim=lon_dim, lat_dim=lat_dim, wrap_lon=wrap_lon,
                   **_shortcut_field_opts(kind, cmap, alpha, vmin, vmax, levels))
        ax.colorbar(**(colorbar or {}))
        return ax.to_html(path, title=title, terraplot_bundle=terraplot_bundle)


def _shortcut_axes(projection, center, extent, earth_surface, spin, coastlines,
                   coastline_color, coastline_width, borders, borders_color,
                   borders_width, cities, cities_color) -> Axes:
    """The Axes behind the to_html/frames_to_html shortcuts, features included."""
    ax = Axes(projection, center=center, extent=extent, earth_surface=earth_surface, spin=spin)
    if coastlines if coastlines is not None else projection is not None:
        ax.coastlines(color=coastline_color, linewidth=coastline_width)
    if borders:
        ax.borders(color=borders_color, linewidth=borders_width, alpha=0.8)
    if cities:
        ax.cities(color=cities_color)
    return ax


def _shortcut_field_opts(kind: str, cmap: str, alpha: float, vmin: float | None,
                         vmax: float | None, levels: int | Sequence[float]) -> dict[str, Any]:
    opts: dict[str, Any] = {"cmap": cmap, "alpha": alpha}
    if vmin is not None:
        opts["vmin"] = float(vmin)
    if vmax is not None:
        opts["vmax"] = float(vmax)
    if kind != "pcolormesh":
        opts["levels"] = levels if isinstance(levels, int) else [float(x) for x in levels]
    return opts
