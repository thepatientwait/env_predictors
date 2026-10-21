"""World maps without cartopy: Natural Earth land polygons + pyproj projection.

Only needs numpy, matplotlib and pyproj. The land layer (public domain) is vendored in
`assets/natural_earth/` so rules work offline.
"""
import struct

import numpy as np
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from pyproj import Transformer

PROJ = "+proj=robin +lon_0=0 +datum=WGS84"
_TO_MAP = Transformer.from_crs("EPSG:4326", PROJ, always_xy=True)


def read_polygons(shp_path):
    """Parse an ESRI polygon shapefile into a list of rings (each an (n, 2) lon/lat array)."""
    data = open(shp_path, "rb").read()
    rings, pos = [], 100
    while pos + 8 <= len(data):
        content_len = struct.unpack(">i", data[pos + 4:pos + 8])[0] * 2
        rec = data[pos + 8:pos + 8 + content_len]
        pos += 8 + content_len
        if struct.unpack("<i", rec[:4])[0] not in (5, 15, 25):   # polygon types
            continue
        n_parts, n_points = struct.unpack("<ii", rec[36:44])
        parts = list(struct.unpack(f"<{n_parts}i", rec[44:44 + 4 * n_parts])) + [n_points]
        offset = 44 + 4 * n_parts
        pts = np.frombuffer(rec, dtype="<f8", count=2 * n_points, offset=offset).reshape(-1, 2)
        rings += [pts[a:b] for a, b in zip(parts[:-1], parts[1:])]
    return rings


def project(lon, lat):
    x, y = _TO_MAP.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x), np.asarray(y)


def draw_basemap(ax, shp_path, land="#e6e6e6", edge="#9a9a9a", graticule=True, grid="0.85"):
    """Draw land + outline on `ax` in Robinson coordinates and hide the axes."""
    for ring in read_polygons(shp_path):
        x, y = project(ring[:, 0], ring[:, 1])
        ax.add_patch(PathPatch(Path(np.column_stack([x, y])), fc=land, ec=edge, lw=0.3, zorder=1))
    if graticule:
        for lat in (-60, -30, 0, 30, 60):
            x, y = project(np.linspace(-180, 180, 100), np.full(100, lat))
            ax.plot(x, y, color=grid, lw=0.3, zorder=0)
        for lon in range(-120, 180, 60):
            x, y = project(np.full(100, lon), np.linspace(-90, 90, 100))
            ax.plot(x, y, color=grid, lw=0.3, zorder=0)
    x, y = project(np.concatenate([np.full(100, -180), np.linspace(-180, 180, 200), np.full(100, 180), np.linspace(180, -180, 200)]),
                   np.concatenate([np.linspace(-90, 90, 100), np.full(200, 90), np.linspace(90, -90, 100), np.full(200, -90)]))
    ax.plot(x, y, color=edge, lw=0.5, zorder=1)
    ax.set_aspect("equal")
    ax.set_xlim(x.min() * 1.01, x.max() * 1.01)
    ax.set_ylim(y.min() * 1.02, y.max() * 1.02)
    ax.axis("off")
