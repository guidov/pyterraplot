"""
The HTML page plumbing every export shares: the inlined terraplot bundle,
the three.js import map, the base CSS, and the colorbar statement.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

# Every exported HTML file embeds the whole terraplot bundle, which carries
# third-party code under permissive licences. Those licences require the
# notices to travel with the distributed copy, so the banner goes into the
# generated page rather than living only in this repository.
_LICENSE_BANNER = """\
/*!
 * Bundled third-party code, embedded by pyterraplot.
 *
 * terraplot — MIT License — https://github.com/guidov/terraplot
 * d3-geo, d3-geo-projection, d3-contour, d3-scale-chromatic, d3-array
 *   — ISC License — Copyright Mike Bostock — https://d3js.org
 *
 * Permission to use, copy, modify, and/or distribute this software for any
 * purpose with or without fee is hereby granted, provided that the above
 * copyright notice and this permission notice appear in all copies.
 * Full licence texts: https://github.com/d3/d3-geo/blob/main/LICENSE
 */
"""

# three.js is a peer dependency of terraplot, loaded by the viewer's browser.
IMPORTMAP = """\
<script type="importmap">
{"imports": {
  "three": "https://cdn.jsdelivr.net/npm/three@0.184.0/build/three.module.js",
  "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.184.0/examples/jsm/"
}}
</script>"""

SHARED_CSS = """
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: #090912; color: #e0e0e0; font-family: system-ui, sans-serif; }
  #map { width: 100vw; height: 100vh; position: relative; }
  #label {
    position: fixed; top: .8rem; left: 50%; transform: translateX(-50%);
    background: rgba(0,0,0,.6); padding: .35rem .9rem; border-radius: 6px;
    font-size: .82rem; white-space: nowrap; pointer-events: none;
    border: 1px solid rgba(255,255,255,.12);
    z-index: 100;
  }
  .tp-dock {
    position: fixed; bottom: 1rem; left: 50%; transform: translateX(-50%);
    display: flex; flex-direction: column; align-items: center; gap: .5rem;
    z-index: 120; max-width: calc(100vw - 2rem);
  }
  .tp-dock:empty { display: none; }
  .tp-colorbar { z-index: 100; }
"""


def load_bundle(bundle_path: str | Path | None) -> str:
    """
    The terraplot ESM bundle, rewritten for an inline module script: the
    trailing ``export { … }`` block becomes plain ``const`` declarations so
    every public name is in scope.

    Search order when ``bundle_path`` is None:
      1. the TERRAPLOT_BUNDLE environment variable
      2. the sibling repo: ``<this package>/../../terraplot/dist/terraplot.js``
    """
    if bundle_path is None:
        bundle_path = os.environ.get("TERRAPLOT_BUNDLE")
    if bundle_path is None:
        candidate = Path(__file__).resolve().parents[2] / "terraplot" / "dist" / "terraplot.js"
        if candidate.exists():
            bundle_path = candidate
    if bundle_path is None:
        raise FileNotFoundError(
            "Cannot find terraplot bundle. Pass terraplot_bundle='/path/to/terraplot/dist/terraplot.js' "
            "or set the TERRAPLOT_BUNDLE environment variable."
        )

    js = _LICENSE_BANNER + Path(bundle_path).read_text()
    m = re.search(r'export\s*\{([^}]+)\}\s*;?\s*$', js, re.DOTALL)
    if not m:
        raise ValueError(f"{bundle_path} has no trailing export block — is it terraplot's ES build?")
    aliases = []
    for entry in m.group(1).split(","):
        entry = entry.strip()
        if not entry:
            continue
        local, _, public = entry.partition(" as ")
        aliases.append(f"const {(public or local).strip()} = {local.strip()};")
    return js[:m.start()].rstrip() + "\n" + "\n".join(aliases)


def esc(text: Any) -> str:
    """Escape text for HTML element content and attribute values."""
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def iframe(html: str, height: int) -> str:
    """Wrap a page in an iframe for Jupyter's rich display."""
    return (f'<iframe srcdoc="{esc(html)}" width="100%" height="{height}" '
            f'style="border:1px solid rgba(255,255,255,.1); border-radius:6px;"></iframe>')


def colorbar_js(host_js: str, cfg: dict[str, Any], fields_js: str) -> str:
    """
    A statement that draws a terraplot Colorbar into ``host_js``. A vmin or
    vmax missing from ``cfg`` comes from the finite range of ``fields_js``, a
    JS expression for an array of fields (all of an animation's frames, say).
    """
    return f"""(() => {{
  const cbarOpts = {json.dumps(cfg)};
  if (cbarOpts.vmin == null || cbarOpts.vmax == null) {{
    const ranges = {fields_js}.map(fieldExtent);
    cbarOpts.vmin ??= Math.min(...ranges.map(r => r[0]));
    cbarOpts.vmax ??= Math.max(...ranges.map(r => r[1]));
  }}
  new Colorbar({host_js}, cbarOpts);
}})();"""
