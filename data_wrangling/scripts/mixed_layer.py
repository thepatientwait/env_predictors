"""
Is a point (latitude, longitude, depth[, month]) inside the ocean mixed layer?

Standalone: needs only numpy and netCDF4 (plus the standard library). It does not depend on anything else in this
repository, so this single file can be copied into another project.

Data
----
World Ocean Atlas 2018 mixed layer depth (MLD) climatology, 1 degree grid, 2005-2017 average
(NOAA NCEI, https://www.ncei.noaa.gov/data/oceans/woa/WOA18/DATA/mld/netcdf/A5B7/1.00/).
WOA23 has no MLD product, so WOA18 is the current source.
The MLD is the depth (m) where potential density has increased by 0.125 kg m-3 relative to 10 m.
The files are expected in one directory as jan.nc ... dec.nc (annual.nc and the seasonal files are not used);
`download_woa_mld` fetches them under those names.

Usage
-----
    from mixed_layer import download_woa_mld, in_mixed_layer, mixed_layer_depth_at

    download_woa_mld('data/woa18/mld')                       # once; needs network

    # list of (lat, lon, depth_m) or (lat, lon, depth_m, month) tuples
    in_mixed_layer([(-30.0, 150.0, 5.0), (-30.0, 150.0, 800.0)], 'data/woa18/mld')
    # -> array([ True, False])

    # DataFrame (polars or pandas); columns default to latitude, longitude, depth_m and, if present, month
    df['in_mld'] = in_mixed_layer(df, 'data/woa18/mld')

    # the MLD itself (m; NaN where unknown)
    mixed_layer_depth_at(df, 'data/woa18/mld')

Rules
-----
* In the mixed layer means depth <= MLD at the nearest 1 degree cell (longitude wraps at +-180).
* Month (1-12) selects the monthly climatology. A missing/null month (or no month column) uses the mean of the 12
  monthly MLDs. An explicit `month=` argument applies to every point and overrides the column.
* The grid is an ocean grid: land, sea ice and freshwater lakes (Great Lakes, Baikal, Victoria, ...) have no MLD.
  Enclosed seas (Caspian, Black, Baltic, Mediterranean) do. For a point in a cell without an MLD,
  `on_missing='nearest'` (default) uses the closest cell that has one, provided it is within `max_distance_deg`
  (default 2 degrees, ~220 km; coastal points get the offshore MLD, inland lakes stay unknown).
  `on_missing='false'` leaves such points unknown. Unknown means False in `in_mixed_layer` and NaN in
  `mixed_layer_depth_at`.
* Invalid rows (non-finite or out-of-range lat/lon, missing or negative depth, month not an integer in 1-12) are
  unknown too; they are logged, or raise ValueError with `strict=True`.

Command line
------------
    python mixed_layer.py download OUT_DIR
    python mixed_layer.py query MLD_DIR points.csv [-o out.csv]   # csv with latitude, longitude, depth_m[, month]
"""

import argparse
import csv
import logging
import os
import shutil
import sys
import urllib.request
import warnings

from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Union

import netCDF4 as nc
import numpy as np


logger = logging.getLogger(__name__)

BASE_URL = 'https://www.ncei.noaa.gov/data/oceans/woa/WOA18/DATA/mld/netcdf/A5B7/1.00'
MONTHS   = ['jan', 'feb', 'mar', 'apr', 'may', 'jun',
            'jul', 'aug', 'sep', 'oct', 'nov', 'dec']
SEASONS  = ['winter', 'spring', 'summer', 'autumn']

# remote woa18_A5B7_M02<nn>_01.nc : nn 00 = annual, 01-12 = months, 13-16 = seasons
REMOTE_NUMBER = {'annual': 0}
REMOTE_NUMBER.update({name: i + 1 for i, name in enumerate(MONTHS)})
REMOTE_NUMBER.update({name: 13 + i for i, name in enumerate(SEASONS)})

DEFAULT_MAX_DISTANCE_DEG = 2.0
_MAGIC = (b'\x89HDF', b'CDF\x01', b'CDF\x02', b'CDF\x05')


# download
# --------
def remote_name(local_name: str) -> str:
    return f'woa18_A5B7_M02{REMOTE_NUMBER[local_name]:02d}_01.nc'


def download_woa_mld(
    out_dir:            str,
    overwrite:          bool = False,
    include_annual:     bool = False,
    include_seasons:    bool = False,
    base_url:           str = BASE_URL,
    timeout:            float = 120,
    ) ->                List[str]:
    """
    Downloads the WOA18 MLD climatology into `out_dir`, renamed to jan.nc ... dec.nc
    (optionally also annual.nc and winter/spring/summer/autumn.nc). Existing files are kept
    unless `overwrite`. Files are written to a .part file first, so an interrupted download is
    never mistaken for a finished one. Returns the paths of all requested files.
    """
    names = list(MONTHS)
    if include_annual:
        names.append('annual')
    if include_seasons:
        names.extend(SEASONS)

    os.makedirs(out_dir, exist_ok=True)
    paths = []

    for name in names:
        path = os.path.join(out_dir, f'{name}.nc')
        paths.append(path)

        if os.path.exists(path) and not overwrite:
            logger.info('%s exists, skipping', path)
            continue

        url = f'{base_url}/{remote_name(name)}'
        part = path + '.part'
        logger.info('downloading %s -> %s', url, path)

        try:
            with urllib.request.urlopen(url, timeout=timeout) as response, open(part, 'wb') as handle:
                head = response.read(4)
                if head not in _MAGIC:
                    raise IOError(f'{url} did not return a netCDF file (got {head!r})')
                handle.write(head)
                shutil.copyfileobj(response, handle)
            os.replace(part, path)
        finally:
            if os.path.exists(part):
                os.remove(part)

    return paths


# data
# ----
class MixedLayerDepth:
    """
    MLD climatology. `data` is [13, lat, lon] in metres with NaN where there is no MLD;
    slot 0 is the mean of the 12 monthly fields, slots 1-12 are January-December.
    """
    def __init__(self, data: np.ndarray, lat: np.ndarray, lon: np.ndarray):
        lat = np.asarray(lat, dtype=float)
        lon = np.asarray(lon, dtype=float)

        if lat[0] > lat[-1]:
            lat, data = lat[::-1], data[:, ::-1, :]

        self.data = data
        self.lat = lat
        self.lon = lon

        self.dlat = float(lat[1] - lat[0])
        self.dlon = float(lon[1] - lon[0])

        if abs(self.dlon * len(lon) - 360.0) > 1e-6:
            raise ValueError('longitude axis must span 360 degrees on a regular grid')

        self._valid_cache: Dict[int, tuple] = {}

    def cell_index(self, lat: np.ndarray, lon: np.ndarray):
        i = np.clip(np.rint((lat - self.lat[0]) / self.dlat), 0, len(self.lat) - 1).astype(np.int64)
        j = np.rint(((lon - self.lon[0]) % 360.0) / self.dlon).astype(np.int64) % len(self.lon)
        return i, j

    def _valid(self, slot: int):
        if slot not in self._valid_cache:
            vy, vx = np.nonzero(~np.isnan(self.data[slot]))
            self._valid_cache[slot] = (vy, vx, _unit_vectors(self.lat[vy], self.lon[vx]))
        return self._valid_cache[slot]

    def nearest_valid(
        self,
        slot:           int,
        cell_i:         np.ndarray,
        cell_j:         np.ndarray,
        max_distance:   float,
        ) ->            np.ndarray:
        """MLD of the closest cell that has one (great-circle), NaN if farther than max_distance degrees."""
        vy, vx, vectors = self._valid(slot)
        out = np.full(len(cell_i), np.nan)

        if len(vy) == 0:
            return out

        queries = _unit_vectors(self.lat[cell_i], self.lon[cell_j])
        chunk = max(1, 5_000_000 // len(vy))

        for start in range(0, len(queries), chunk):
            dots = queries[start:start + chunk] @ vectors.T
            best = dots.argmax(axis=1)
            angle = np.degrees(np.arccos(np.clip(dots[np.arange(len(best)), best], -1.0, 1.0)))
            values = self.data[slot][vy[best], vx[best]]
            out[start:start + chunk] = np.where(angle <= max_distance, values, np.nan)

        return out


def _unit_vectors(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def load_mld(mld_dir: str, var_name: str = 'M_an') -> MixedLayerDepth:
    """Reads jan.nc ... dec.nc from `mld_dir` (see `download_woa_mld`)."""
    paths = [os.path.join(mld_dir, f'{name}.nc') for name in MONTHS]
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} monthly MLD file(s) missing in {mld_dir} (first: {missing[0]}); '
            f'run download_woa_mld({mld_dir!r})')

    fields = []
    for i, path in enumerate(paths):
        with nc.Dataset(path) as ds:
            if i == 0:
                lat, lon = ds.variables['lat'][:].filled(np.nan), ds.variables['lon'][:].filled(np.nan)
            fields.append(np.squeeze(ds.variables[var_name][:].astype(float).filled(np.nan)))

    monthly = np.stack(fields)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # cells with no MLD in any month
        mean = np.nanmean(monthly, axis=0)

    return MixedLayerDepth(np.concatenate([mean[None], monthly]), lat, lon)


@lru_cache(maxsize=4)
def _load_cached(mld_dir: str) -> MixedLayerDepth:
    return load_mld(mld_dir)


# points
# ------
def _parse_points(
    points,
    lat_col:    str,
    lon_col:    str,
    depth_col:  str,
    month_col:  str,
    ) ->        tuple:
    """Returns float arrays (lat, lon, depth, month); month is NaN where absent."""
    if hasattr(points, 'columns') and hasattr(points, 'to_numpy'):
        def col(name):
            return np.asarray(points[name].to_numpy(), dtype=float)

        lat, lon, depth = col(lat_col), col(lon_col), col(depth_col)
        month = col(month_col) if month_col in list(points.columns) else np.full(len(lat), np.nan)
        return lat, lon, depth, month

    if not isinstance(points, np.ndarray):
        rows = list(points)
        if rows and not np.isscalar(rows[0]):
            rows = [tuple(r) + (np.nan,) * (4 - len(r)) if len(r) == 3 else tuple(r) for r in rows]
        points = rows

    array = np.asarray(points, dtype=float)
    if array.ndim == 1 and len(array) in (3, 4):
        array = array[None, :]
    if array.size == 0:
        return (np.empty(0),) * 4
    if array.ndim != 2 or array.shape[1] not in (3, 4):
        raise ValueError('points must be a DataFrame or (lat, lon, depth[, month]) rows')

    month = array[:, 3] if array.shape[1] == 4 else np.full(len(array), np.nan)
    return array[:, 0], array[:, 1], array[:, 2], month


def mixed_layer_depth_at(
    points,
    mld:                Union[str, os.PathLike, MixedLayerDepth],
    month:              Optional[int] = None,
    on_missing:         str = 'nearest',
    max_distance_deg:   float = DEFAULT_MAX_DISTANCE_DEG,
    lat_col:            str = 'latitude',
    lon_col:            str = 'longitude',
    depth_col:          str = 'depth_m',
    month_col:          str = 'month',
    strict:             bool = False,
    ) ->                np.ndarray:
    """
    MLD (m) at each point; NaN where unknown (invalid input, or no MLD within reach, see module docstring).
    `points` and `mld` as in `in_mixed_layer`.
    """
    if on_missing not in ('nearest', 'false'):
        raise ValueError("on_missing must be 'nearest' or 'false'")

    if not isinstance(mld, MixedLayerDepth):
        mld = _load_cached(os.path.abspath(os.fspath(mld)))

    lat, lon, _, month_values = _parse_points(points, lat_col, lon_col, depth_col, month_col)
    n = len(lat)

    if month is not None:
        month_values = np.full(n, float(month))

    with np.errstate(invalid='ignore'):
        bad_month = ~np.isnan(month_values) & ~(
            (month_values >= 1) & (month_values <= 12) & (month_values == np.rint(month_values)))
        bad = ~(np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90)) | bad_month

    if bad.any():
        message = f'{int(bad.sum())} of {n} points have an invalid latitude, longitude or month'
        if strict:
            raise ValueError(message)
        logger.warning(message)

    ok = ~bad
    slot = np.where(ok & ~np.isnan(month_values), np.nan_to_num(month_values), 0).astype(np.int64)
    i, j = mld.cell_index(np.where(ok, lat, 0.0), np.where(ok, lon, 0.0))

    result = np.where(ok, mld.data[slot, i, j], np.nan)

    if on_missing == 'nearest':
        todo = np.nonzero(ok & np.isnan(result))[0]
        if len(todo):
            key = (slot[todo] * len(mld.lat) + i[todo]) * len(mld.lon) + j[todo]
            unique_key, first, inverse = np.unique(key, return_index=True, return_inverse=True)
            filled = np.full(len(unique_key), np.nan)

            for s in np.unique(slot[todo][first]):
                sel = slot[todo][first] == s
                filled[sel] = mld.nearest_valid(
                    int(s), i[todo][first][sel], j[todo][first][sel], max_distance_deg)

            result[todo] = filled[inverse]

    return result


def in_mixed_layer(
    points,
    mld:                Union[str, os.PathLike, MixedLayerDepth],
    month:              Optional[int] = None,
    on_missing:         str = 'nearest',
    max_distance_deg:   float = DEFAULT_MAX_DISTANCE_DEG,
    lat_col:            str = 'latitude',
    lon_col:            str = 'longitude',
    depth_col:          str = 'depth_m',
    month_col:          str = 'month',
    strict:             bool = False,
    ) ->                np.ndarray:
    """
    Boolean array (input order): True where depth <= MLD.

    points : polars/pandas DataFrame (columns lat_col, lon_col, depth_col and optionally month_col),
             or rows of (lat, lon, depth_m) / (lat, lon, depth_m, month); latitude/longitude in degrees,
             depth in metres below the surface (>= 0).
    mld    : directory with jan.nc ... dec.nc (loaded once and cached), or a `load_mld` result.
    month  : 1-12 for every point; None uses the month column, else the mean of the 12 months.

    Unknown MLD (see module docstring) gives False. Use `mixed_layer_depth_at` to tell unknown from deep.
    """
    _, _, depth, _ = _parse_points(points, lat_col, lon_col, depth_col, month_col)

    mld_values = mixed_layer_depth_at(
        points, mld, month=month, on_missing=on_missing, max_distance_deg=max_distance_deg,
        lat_col=lat_col, lon_col=lon_col, depth_col=depth_col, month_col=month_col, strict=strict)

    with np.errstate(invalid='ignore'):
        bad_depth = ~np.isfinite(depth) | (depth < 0)

    if bad_depth.any():
        message = f'{int(bad_depth.sum())} of {len(depth)} points have a missing or negative depth'
        if strict:
            raise ValueError(message)
        logger.warning(message)

    with np.errstate(invalid='ignore'):
        return (depth <= mld_values) & ~bad_depth


# command line
# ------------
def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    sub = parser.add_subparsers(dest='command', required=True)

    down = sub.add_parser('download', help='download the WOA18 MLD files as jan.nc ... dec.nc')
    down.add_argument('out_dir')
    down.add_argument('--overwrite', action='store_true')

    query = sub.add_parser('query', help='add an in_mixed_layer column to a csv')
    query.add_argument('mld_dir')
    query.add_argument('points_csv')
    query.add_argument('-o', '--output', help='output csv (default: stdout)')

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')

    if args.command == 'download':
        download_woa_mld(args.out_dir, overwrite=args.overwrite)
        return 0

    with open(args.points_csv, newline='') as handle:
        rows = list(csv.DictReader(handle))

    def column(name):
        return [float(r[name]) if r.get(name) not in (None, '') else np.nan for r in rows]

    lat, lon, depth = column('latitude'), column('longitude'), column('depth_m')
    cols = [lat, lon, depth] + ([column('month')] if rows and 'month' in rows[0] else [])
    flags = in_mixed_layer(np.array(cols).T, args.mld_dir)

    out = open(args.output, 'w', newline='') if args.output else sys.stdout
    writer = csv.writer(out)
    writer.writerow(list(rows[0].keys()) + ['in_mixed_layer'] if rows else ['in_mixed_layer'])
    for row, flag in zip(rows, flags):
        writer.writerow(list(row.values()) + [bool(flag)])
    if args.output:
        out.close()

    return 0


if __name__ == '__main__':
    sys.exit(_main())
