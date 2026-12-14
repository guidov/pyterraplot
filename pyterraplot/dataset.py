"""
xarray Dataset accessor — `ds.tp`.

For wider operations than DataArray.tp:
  - vector field plotting (u, v components together)
  - side-by-side comparison plots (two variables, e.g. model vs reanalysis)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from .axes import Axes
from .figure import Figure


@xr.register_dataset_accessor("tp")
class TerraplotDatasetAccessor:
    """
    Dataset-level helpers complementing DataArray.tp.

    Examples
    --------
    >>> ds = xr.open_dataset("era5_winds.nc")
    >>> ds.tp.quiver_html("winds.html", u="u10", v="v10",
    ...                   background="t2m", projection="orthographic")

    >>> ds.tp.compare_html("compare.html", a="t2m_model", b="t2m_era5",
    ...                    projection="naturalEarth")
    """

    def __init__(self, ds: xr.Dataset) -> None:
        self._ds = ds

    def serve_viewer(
        self,
        port: int = 8765,
        host: str = "127.0.0.1",
        open_browser: bool = True,
    ) -> None:
        """
        Start an interactive visual NetCDF viewer server for this dataset.
        """
        from .server import start_viewer
        start_viewer(self._ds, host=host, port=port, open_browser=open_browser)

    # ── Vector field (quiver) HTML export ────────────────────────────────────

    def quiver_html(
        self,
        path: str | Path,
        *,
        u: str,
        v: str,
        background: str | None = None,
        title: str = "terraplot quiver",
        cmap: str = "viridis",
        quiver_color: str = "rgba(255,255,255,0.85)",
        quiver_cmap: str | None = None,
        quiver_density: int | None = None,
        quiver_scale: float = 22,
        alpha: float = 0.7,
        vmin: float | None = None,
        vmax: float | None = None,
        projection: str = "equirectangular",
        coastlines: bool = True,
        center: tuple[float, float] = (0, 0),
        extent: tuple[float, float, float, float] | None = None,
        terraplot_bundle: str | Path | None = None,
        cbar_opts: dict | None = None,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
    ) -> Path:
        """
        Render an HTML page showing wind/current arrows over an optional
        scalar background field.

        Parameters
        ----------
        path           : output .html path
        u, v           : variable names of east-west / north-south components
        background     : optional scalar variable name (e.g. wind speed, temperature)
        quiver_color   : single colour for all arrows
        quiver_cmap    : cmap name to colour arrows by magnitude (overrides quiver_color)
        quiver_density : subsample factor (1 = every grid point); auto if None
        quiver_scale   : pixels per max-magnitude arrow
        projection     : 2-D projection (defaults to equirectangular)
        cbar_opts      : Colorbar widget options (orientation, position, scale,
                         ticks, ...); only used when `background` is given

        See `da.tp.to_html` for descriptions of the colour-field params.
        """
        ds = self._ds
        kw = {"lon_dim": lon_dim, "lat_dim": lat_dim, "wrap_lon": wrap_lon}
        ax = Axes(projection, center=center, extent=extent)
        if coastlines:
            ax.add_feature("coastlines")
        if background is not None:
            ax._field("pcolormesh", ds[background],
                      {k: v for k, v in dict(cmap=cmap, alpha=alpha, vmin=vmin, vmax=vmax).items()
                       if v is not None}, kw)
            ax.colorbar(**(cbar_opts or {}))
        u_da, v_da = ds[u], ds[v]
        ax._register(u_da, **kw)        # registered first so quiver reuses these payloads
        ax._register(v_da, **kw)
        quiver_opts = dict(density=quiver_density, scale=quiver_scale,
                           color=quiver_color, cmap=quiver_cmap)
        ax.quiver(u_da, v_da, **{k: v for k, v in quiver_opts.items() if v is not None})
        if background is None:
            ax.set_title(f"{u} / {v}")
        return ax.to_html(path, title=title, terraplot_bundle=terraplot_bundle)

    # ── Two-panel side-by-side comparison ────────────────────────────────────

    def compare_html(
        self,
        path: str | Path,
        *,
        a: str,
        b: str,
        title: str = "terraplot comparison",
        cmap: str = "RdBu_r",
        alpha: float = 0.85,
        vmin: float | None = None,
        vmax: float | None = None,
        symmetric: bool = True,
        projection: str = "equirectangular",
        coastlines: bool = True,
        center: tuple[float, float] = (0, 0),
        extent: tuple[float, float, float, float] | None = None,
        terraplot_bundle: str | Path | None = None,
        lon_dim: str | None = None,
        lat_dim: str | None = None,
        wrap_lon: bool = True,
    ) -> Path:
        """
        Render two GeoMaps side-by-side: variable `a` on the left, `b` on the right.
        Useful for model-vs-reanalysis comparisons.

        Sets a single shared color scale across both panels.
        """
        ds = self._ds
        if vmin is None or vmax is None:
            both = np.concatenate([np.ravel(ds[a].values), np.ravel(ds[b].values)])
            lo, hi = float(np.nanmin(both)), float(np.nanmax(both))
            if symmetric:
                lo, hi = -max(abs(lo), abs(hi)), max(abs(lo), abs(hi))
            vmin = lo if vmin is None else vmin
            vmax = hi if vmax is None else vmax

        fig = Figure(nrows=1, ncols=2)
        kw = {"lon_dim": lon_dim, "lat_dim": lat_dim, "wrap_lon": wrap_lon}
        for name in (a, b):
            ax = fig.add_subplot(1, 2, len(fig.axes) + 1, projection=projection,
                                 center=center, extent=extent)
            ax.set_title(name)
            ax._field("pcolormesh", ds[name],
                      {"cmap": cmap, "alpha": alpha, "vmin": float(vmin), "vmax": float(vmax)}, kw)
            if coastlines:
                ax.add_feature("coastlines")
        units = ds[a].attrs.get("units") or ds[b].attrs.get("units") or ""
        fig.colorbar(label=f"shared scale [{units}]" if units else "shared scale")
        return fig.to_html(path, title=title, terraplot_bundle=terraplot_bundle)
