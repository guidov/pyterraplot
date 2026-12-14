"""
Figure — matplotlib-style multi-panel layout for terraplot HTML exports.

``subplots()`` mirrors ``matplotlib.pyplot.subplots``, including the
``subplot_kw={"projection": ...}`` spelling cartopy users reach for::

    import pyterraplot as tp
    import pyterraplot.crs as ccrs

    fig, axes = tp.subplots(1, 2, figsize=(14, 6),
                            subplot_kw={"projection": ccrs.Robinson()})
    for ax, (name, da) in zip(axes.flat, fields.items()):
        ax.contourf(da, levels=14, cmap="RdBu_r", vmin=-30, vmax=30)
        ax.coastlines()
        ax.set_title(name)
    fig.suptitle("Ensemble mean vs reanalysis")
    fig.colorbar(label="2 m temperature [°C]", vmin=-30, vmax=30, cmap="RdBu_r")
    fig.savefig("panels.html")

Every panel is an independent terraplot map with its own projection, extent and
layers. Panels share one payload registry, so a DataArray drawn in several
panels is embedded once.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .axes import Axes, _LEGEND_CSS, _anim_vars, _payload_decls
from .page import IMPORTMAP, SHARED_CSS, esc, iframe, load_bundle

__all__ = ["Figure", "figure", "subplots"]

#: Pixels per inch used to turn a matplotlib-style ``figsize`` into a canvas.
DEFAULT_DPI = 100


class Figure:
    """A grid of :class:`~pyterraplot.Axes` panels rendered into one HTML page."""

    def __init__(self, figsize: tuple[float, float] | None = None, *,
                 dpi: int = DEFAULT_DPI, nrows: int = 1, ncols: int = 1,
                 background: str = "#090912", title: str | None = None):
        self.figsize = figsize
        self.dpi = dpi
        self.nrows = nrows
        self.ncols = ncols
        self.background = background
        self._suptitle = title
        self._axes: list[Axes] = []
        self._positions: list[tuple[int, int, int, int]] = []   # row, col, rowspan, colspan
        # One registry for the whole figure so a field shared between panels
        # is packed into the page a single time.
        self._payloads: dict[int, dict[str, Any]] = {}
        self._cbar: tuple[Axes, dict[str, Any]] | None = None

    # ── panel construction ───────────────────────────────────────────────────

    def add_subplot(self, *args, projection=None, rowspan: int = 1,
                    colspan: int = 1, **kw) -> Axes:
        """Add a panel, matplotlib-style.

        Accepts ``add_subplot(nrows, ncols, index)`` or the three-digit
        ``add_subplot(221)`` shorthand; ``index`` is 1-based and runs across
        rows. With no positional arguments the panel is appended to the next
        free cell of the current grid.
        """
        if len(args) == 1 and isinstance(args[0], int) and args[0] >= 100:
            spec = args[0]
            nrows, ncols, index = spec // 100, (spec // 10) % 10, spec % 10
        elif len(args) == 3:
            nrows, ncols, index = (int(a) for a in args)
        elif not args:
            nrows, ncols = self.nrows, self.ncols
            index = len(self._axes) + 1
        else:
            raise TypeError(
                "add_subplot takes (nrows, ncols, index), a three-digit code "
                f"like 221, or no positional arguments; got {args!r}"
            )

        self.nrows = max(self.nrows, nrows)
        self.ncols = max(self.ncols, ncols)
        row, col = divmod(index - 1, ncols)

        ax = Axes(projection, _payloads=self._payloads, **kw)
        self._axes.append(ax)
        self._positions.append((row, col, rowspan, colspan))
        return ax

    @property
    def axes(self) -> list[Axes]:
        """The panels, in creation order."""
        return list(self._axes)

    # ── figure-level decoration ──────────────────────────────────────────────

    def suptitle(self, text: str) -> "Figure":
        """Set the figure-wide title."""
        self._suptitle = text
        return self

    def colorbar(self, ax: Axes | None = None, *, cmap: str | None = None,
                 vmin: float | None = None, vmax: float | None = None,
                 label: str | None = None, **opts) -> "Figure":
        """Add one colorbar for the whole figure, below the panel grid.

        Colours, scale and banding follow the newest filled field (or the
        animation) of ``ax``, by default the first panel that has one, unless
        given here; the range spans every field in the figure. ``opts`` are
        further terraplot Colorbar options, as for :meth:`Axes.colorbar`.
        """
        source = ax or next((a for a in self._axes if a._colorbar_source("map") is not None), None)
        if source is None:
            raise ValueError("Figure.colorbar() needs a panel with a field layer or an animation")
        given = dict(opts, cmap=cmap, vmin=vmin, vmax=vmax, label=label)
        self._cbar = (source, {k: v for k, v in given.items() if v is not None})
        return self

    # ── rendering ────────────────────────────────────────────────────────────

    def to_html(self, path: str | Path, *, title: str | None = None,
                binary: bool = True,
                terraplot_bundle: str | Path | None = None) -> Path:
        html = self._render_html(title=title, binary=binary,
                                 terraplot_bundle=terraplot_bundle)
        p = Path(path)
        p.write_text(html)
        return p

    def savefig(self, path: str | Path, **kw) -> Path:
        """matplotlib spelling of :meth:`to_html`."""
        return self.to_html(path, **kw)

    def _repr_html_(self) -> str:
        return iframe(self._render_html(title=self._suptitle, height_px=460), 480)

    def _render_html(self, *, title: str | None = None, binary: bool = True,
                     terraplot_bundle=None, height_px: int | None = None) -> str:
        if not self._axes:
            raise ValueError(
                "Figure has no panels — call fig.add_subplot(...) or use "
                "pyterraplot.subplots(nrows, ncols)."
            )
        page_title = title or self._suptitle or "terraplot"

        panels, ctors, layer_lines, anim_lines = [], [], [], []
        for i, (ax, (row, col, rspan, cspan)) in enumerate(
                zip(self._axes, self._positions)):
            map_id = f"map{i}"
            style = (f"grid-row: {row + 1} / span {rspan}; "
                     f"grid-column: {col + 1} / span {cspan};")
            panel_title = (f'<div class="tp-panel-title">{esc(ax._title)}</div>'
                           if ax._title else "")
            cbar_div = (f'<div id="cbar-{map_id}"></div>'
                        if any(c[0] == "colorbar" for c in ax._calls) else "")
            pinned = ax._colorbar_pinned()
            panels.append(
                f'<div class="tp-panel" style="{style}">{panel_title}'
                f'<div class="tp-map" id="{map_id}"></div>'
                f'{cbar_div if pinned else ""}'
                f'<div class="tp-panel-dock">{"" if pinned else cbar_div}'
                f'{ax._controls_div(f"anim-{map_id}")}</div>'
                f'{ax._legend_html()}</div>'
            )
            ctors.append(ax._ctor_js(map_id, f"#{map_id}"))
            ctors.append(ax._anim_decl_js(map_id))
            lines, _ = ax._layers_js(map_id, f"document.getElementById('cbar-{map_id}')")
            layer_lines.extend(lines)
            anim_lines.append(ax._anim_start_js(map_id, f"document.getElementById('anim-{map_id}')"))

        decls = _payload_decls(self._payloads, binary)

        cbar_js = ""
        if self._cbar is not None:
            source, cfg = self._cbar
            map_var = f"map{self._axes.index(source)}"
            field_opts, payload, _ = source._colorbar_source(map_var)
            fields = [f"{e['var']}.field" for e in self._payloads.values()]
            fields += [f"...{_anim_vars(f'map{i}')[0]}.frames.map(f => f.field)"
                       for i, ax in enumerate(self._axes) if ax._anim]
            cbar_js = Axes._colorbar_stmt("document.getElementById('fig-cbar')", cfg,
                                          field_opts, payload, f"[{', '.join(fields)}]")

        # Figure geometry: an explicit figsize pins a canvas, otherwise the grid
        # fills the viewport.
        if self.figsize:
            w = int(self.figsize[0] * self.dpi)
            h = int(height_px or self.figsize[1] * self.dpi)
            frame_css = (f"width: min(100vw, {w}px); height: {h}px; "
                         f"margin: 0 auto;")
        else:
            frame_css = f"width: 100vw; height: {height_px or 0}px;" if height_px \
                else "width: 100vw; height: 100vh;"

        suptitle_html = (f'<div id="suptitle">{esc(self._suptitle)}</div>'
                         if self._suptitle else "")
        cbar_html = '<div id="fig-cbar"></div>' if self._cbar is not None else ""

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>{esc(page_title)}</title>
<style>
{SHARED_CSS}
{_LEGEND_CSS}
  body {{ background: {self.background}; display: flex; flex-direction: column;
         align-items: center; }}
  #suptitle {{
    padding: .7rem 1rem .2rem; font-size: 1rem; font-weight: 600;
    color: #e2e8f0; text-align: center;
  }}
  #figure {{
    {frame_css}
    display: grid;
    grid-template-rows: repeat({self.nrows}, 1fr);
    grid-template-columns: repeat({self.ncols}, 1fr);
    gap: 6px; padding: 6px; min-height: 0;
  }}
  .tp-panel {{ position: relative; min-width: 0; min-height: 0;
               border: 1px solid rgba(255,255,255,.08); border-radius: 4px;
               overflow: hidden; contain: layout; }}  /* pins a positioned colorbar to the panel */
  .tp-map {{ position: absolute; inset: 0; }}
  .tp-panel-title {{
    position: absolute; top: .4rem; left: 50%; transform: translateX(-50%);
    z-index: 110; background: rgba(0,0,0,.55); padding: .2rem .6rem;
    border-radius: 4px; font-size: .74rem; color: #e2e8f0;
    white-space: nowrap; pointer-events: none;
  }}
  .tp-panel-dock {{
    position: absolute; bottom: .4rem; left: 50%; transform: translateX(-50%);
    display: flex; flex-direction: column; align-items: center; gap: .4rem;
    z-index: 110; max-width: calc(100% - .8rem);
  }}
  #fig-cbar {{ padding: .4rem 0 1rem; }}
</style>
</head>
<body>
{suptitle_html}
<div id="figure">
{chr(10).join(panels)}
</div>
{cbar_html}
{IMPORTMAP}
<script type="module">
{load_bundle(terraplot_bundle)}

{chr(10).join(decls)}
{chr(10).join(ctors)}
{chr(10).join(layer_lines)}
{chr(10).join(anim_lines)}
{cbar_js}
</script>
</body>
</html>"""


# ── module-level constructors ────────────────────────────────────────────────

def figure(figsize: tuple[float, float] | None = None, *,
           dpi: int = DEFAULT_DPI, background: str = "#090912",
           title: str | None = None) -> Figure:
    """Create an empty :class:`Figure`, matplotlib-style."""
    return Figure(figsize, dpi=dpi, background=background, title=title)


def subplots(nrows: int = 1, ncols: int = 1, *,
             figsize: tuple[float, float] | None = None,
             dpi: int = DEFAULT_DPI,
             projection=None,
             subplot_kw: dict[str, Any] | None = None,
             squeeze: bool = True,
             background: str = "#090912",
             title: str | None = None):
    """Create a figure and a grid of panels.

    Returns ``(fig, axes)``. With ``squeeze=True`` (the default) a 1×1 grid
    returns a bare :class:`~pyterraplot.Axes` and a single row or column
    returns a 1D array, matching matplotlib.

    ``projection`` applies to every panel; ``subplot_kw`` takes the same
    keywords :class:`~pyterraplot.Axes` does, including a per-call
    ``projection``, and is the spelling cartopy users will recognise.
    """
    kw = dict(subplot_kw or {})
    proj = kw.pop("projection", projection)

    fig = Figure(figsize, dpi=dpi, nrows=nrows, ncols=ncols,
                 background=background, title=title)
    grid = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            grid[r, c] = fig.add_subplot(nrows, ncols, r * ncols + c + 1,
                                         projection=proj, **kw)

    if squeeze:
        if nrows == 1 and ncols == 1:
            return fig, grid[0, 0]
        if nrows == 1 or ncols == 1:
            return fig, grid.ravel()
    return fig, grid
