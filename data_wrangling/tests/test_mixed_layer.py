"""Tests for scripts/mixed_layer.py. Run from data_wrangling/ with the annotation env:
    .pixi/envs/annotation/bin/python tests/test_mixed_layer.py [mld_dir]
(mld_dir defaults to data/climatology/woa/woa18/mld; the download test uses a mocked server)."""
import io, os, sys, tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
import mixed_layer as ml

MLD_DIR = sys.argv[1] if len(sys.argv) > 1 else 'data/climatology/woa/woa18/mld'
mld = ml.load_mld(MLD_DIR)


def test_grid():
    assert mld.data.shape == (13, 180, 360)
    assert np.allclose(mld.data[0], np.nanmean(mld.data[1:], axis=0), equal_nan=True)  # noqa


def test_basic():
    pts = [(-30.0, 160.0, 5.0), (-30.0, 160.0, 5000.0), (0.0, -150.0, 0.0)]
    assert ml.in_mixed_layer(pts, mld).tolist() == [True, False, True]


def test_boundary():
    lat, lon = -30.0, 160.0
    i, j = mld.cell_index(np.array([lat]), np.array([lon]))
    m = mld.data[0, i[0], j[0]]
    assert np.isfinite(m)
    assert ml.in_mixed_layer([(lat, lon, m)], mld)[0]
    assert not ml.in_mixed_layer([(lat, lon, m + 0.01)], mld)[0]
    assert ml.mixed_layer_depth_at([(lat, lon, 1.0)], mld)[0] == m


def test_month():
    lat, lon = 50.0, -30.0   # North Atlantic: deep winter, shallow summer MLD
    jan = ml.mixed_layer_depth_at([(lat, lon, 0, 1)], mld)[0]
    jul = ml.mixed_layer_depth_at([(lat, lon, 0, 7)], mld)[0]
    mean = ml.mixed_layer_depth_at([(lat, lon, 0)], mld)[0]
    assert jan > jul
    assert abs(mean - np.nanmean(mld.data[1:, mld.cell_index(np.array([lat]), np.array([lon]))[0][0],
                                         mld.cell_index(np.array([lat]), np.array([lon]))[1][0]])) < 1e-3
    assert ml.mixed_layer_depth_at([(lat, lon, 0)], mld, month=1)[0] == jan


def test_longitude_wrap():
    a = ml.mixed_layer_depth_at([(0.0, 179.6, 0), (0.0, -180.4, 0), (0.0, 539.6, 0)], mld)
    assert np.isfinite(a).all() and np.allclose(a, a[0])


def test_inputs_agree():
    import polars as pl
    rows = [(-30.0, 160.0, 5.0, 3), (50.0, -30.0, 2000.0, 1), (10.0, 20.0, 1.0, None)]
    cols = dict(latitude=[r[0] for r in rows], longitude=[r[1] for r in rows],
                depth_m=[r[2] for r in rows], month=[r[3] for r in rows])
    expected = ml.in_mixed_layer(rows, mld)
    try:
        import pandas as pd
        assert (ml.in_mixed_layer(pd.DataFrame(cols), mld) == expected).all()
    except ImportError:
        print('  (pandas not installed, skipped)')
    assert (ml.in_mixed_layer(pl.DataFrame(cols), mld) == expected).all()
    no_month = pl.DataFrame({k: v for k, v in cols.items() if k != 'month'})
    assert len(ml.in_mixed_layer(no_month, mld)) == 3
    assert (ml.in_mixed_layer(pl.DataFrame(cols).rename({'depth_m': 'z'}), mld, depth_col='z') == expected).all()


def test_missing_cells():
    lakes = [(47.7, -87.5, 1.0), (-1.0, 33.0, 1.0), (53.5, 108.5, 1.0), (41.0, -112.5, 1.0)]  # Superior, Victoria, Baikal, Great Salt
    assert not np.isnan(ml.mixed_layer_depth_at([(41.5, 50.5, 0)], mld)[0])    # Caspian has an MLD
    assert np.isnan(ml.mixed_layer_depth_at(lakes, mld)).all()
    assert not ml.in_mixed_layer(lakes, mld).any()
    # a coastal cell without an MLD borrows the nearest one, or stays unknown with on_missing='false'
    i, j = np.nonzero(np.isnan(mld.data[0]))
    coastal = None
    for a, b in zip(i, j):
        pt = (mld.lat[a], mld.lon[b], 1.0)
        if np.isfinite(ml.mixed_layer_depth_at([pt], mld, max_distance_deg=1.5)[0]):
            coastal = pt
            break
    assert coastal is not None
    assert np.isnan(ml.mixed_layer_depth_at([coastal], mld, on_missing='false')[0])
    assert ml.in_mixed_layer([coastal], mld)[0]


def test_invalid():
    bad = [(95.0, 0.0, 1.0), (np.nan, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, np.nan), (0.0, -150.0, 1.0, 13), (0.0, -150.0, 1.0, 1.5)]
    assert not ml.in_mixed_layer(bad, mld).any()
    for row in bad:
        try:
            ml.in_mixed_layer([row], mld, strict=True)
        except ValueError:
            continue
        raise AssertionError(f'strict should reject {row}')
    assert ml.in_mixed_layer([], mld).shape == (0,)


def test_directory_argument():
    assert ml.in_mixed_layer([(-30.0, 160.0, 5.0)], MLD_DIR)[0]


def test_download_mocked():
    served = {}

    def fake_urlopen(url, timeout=None):
        name = url.rsplit('/', 1)[1]
        served[name] = served.get(name, 0) + 1
        return io.BytesIO(b'\x89HDF' + name.encode()) if 'M0205' not in name else io.BytesIO(b'<html>404</html>')

    real = ml.urllib.request.urlopen
    ml.urllib.request.urlopen = fake_urlopen
    try:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                ml.download_woa_mld(tmp)
                raise AssertionError('html response should fail')
            except IOError:
                pass
            assert sorted(os.listdir(tmp)) == ['apr.nc', 'feb.nc', 'jan.nc', 'mar.nc']   # May failed; no .part left
            assert open(f'{tmp}/jan.nc', 'rb').read() == b'\x89HDFwoa18_A5B7_M0201_01.nc'
            try:
                ml.download_woa_mld(tmp)
            except IOError:
                pass
            assert served['woa18_A5B7_M0201_01.nc'] == 1   # existing files are skipped
    finally:
        ml.urllib.request.urlopen = real

    assert [ml.remote_name(n) for n in ('annual', 'jan', 'dec', 'winter', 'autumn')] == [
        f'woa18_A5B7_M02{k}_01.nc' for k in ('00', '01', '12', '13', '16')]


def test_matches_old_mask():
    """Old soft mask == 1 means grid level <= first level >= MLD. The new rule (depth <= MLD) is stricter:
    it can only differ at the one level that is at or just below the MLD."""
    levels = np.array([0, 10, 20, 30, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200,
                       1300, 1400, 1500, 1750, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500], dtype=float)
    rng = np.random.default_rng(0)
    n = 2000
    lat, lon, month = rng.uniform(-60, 60, n), rng.uniform(-180, 180, n), rng.integers(1, 13, n)
    i, j = mld.cell_index(lat, lon)
    m = np.nan_to_num(mld.data[month, i, j])
    first_ge = np.clip(np.searchsorted(levels, m, side='left'), 0, len(levels) - 1)

    for k, d in enumerate(levels):
        new = ml.in_mixed_layer(np.stack([lat, lon, np.full(n, d), month], axis=1), mld, on_missing='false')
        old = k <= first_ge
        assert not (new & ~old).any()
        assert (old[new != old] & (first_ge[new != old] == k)).all()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
