"""
local_slope.py
─────────────────────────────────────────────────────────────────────────────
Pente LOCALE signée par point GPS, depuis le MNT LiDAR HD IGN (0,5 m).

Alternative à la pente par polygone de enrich_road_slope.py (une seule valeur
par rue/place/parc) : ici la pente varie le long du trajet.

Méthode, à ~1 Hz (fixes GPS regroupés par seconde) :
  1. plan robuste (enrich_road_slope.fit_plane_robust) ajusté sur les pixels du
     MNT LiDAR HD dans un disque de RADIUS_M autour du point, en EXCLUANT les
     emprises de bâtiments BD TOPO (sous un bâtiment, le MNT est interpolé) ;
  2. gradient du plan projeté sur le cap (positions à ±HEADING_HALF_S s) →
     positif = montée dans le sens du déplacement ;
  3. |pente| > MAX_ABS_PCT → NaN (ponts / trémies : le MNT donne le sol SOUS
     l'ouvrage, pas le tablier) ; cap indéfini (déplacement < MIN_DISP_M) → NaN.
Les valeurs 1 Hz sont ensuite interpolées (dans le temps) sur toutes les lignes.

Validation (56 clips trottinette, 3 452 points, 2026-12-01) :
  - estimateur indépendant (profil d'altitude le long de la trace, ±10 m) :
    Spearman 0,84, |écart| médian 0,28 point, même signe 95 % si |pente| > 1 % ;
  - point décalé de 3 m latéralement (erreur GPS) : r = 0,85–0,87 ;
  - corrélation avec la pente par polygone : 0,68 ; 55 % de la variance est
    INTRA-polygone (invisible avec la pente par polygone) ;
  - rayon 4 m trop bruité (bordures, marches) ; 8 m retenu.

Caches : MNT → elevation_cache_raster/ (partagé avec enrich_road_slope.py),
bâtiments BD TOPO (WFS Géoplateforme) → bdtopo_cache/.
─────────────────────────────────────────────────────────────────────────────
"""
import os
import json
import importlib.util
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
RADIUS_M = 8.0          # rayon du disque d'ajustement du plan
HEADING_HALF_S = 2      # cap = position(t+2 s) − position(t−2 s)
MIN_DISP_M = 2.0        # déplacement minimal sur la fenêtre de cap
MAX_ABS_PCT = 15.0      # au-delà : artefact (pont, trémie) → NaN
MIN_PIXELS = 20
TILE_M = 300.0          # tuiles MNT (cache) ; marge = RADIUS_M + 2
BDTOPO_CACHE_DIR = os.path.join(BASE, 'bdtopo_cache')
WFS_URL = 'https://data.geopf.fr/wfs/ows'

_spec = importlib.util.spec_from_file_location(
    'enrich_road_slope', os.path.join(BASE, 'enrich_road_slope.py'))
ers = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ers)
LAYER = ers.RASTER_SOURCES['lidarhd']['layer']
RES = ers.RASTER_SOURCES['lidarhd']['res_m']

_tiles = {}


def _tile(key):
    if key not in _tiles:
        m = RADIUS_M + 2
        x0, y0 = key[0] * TILE_M - m, key[1] * TILE_M - m
        z, xc, yc = ers.fetch_dem_raster(
            (x0, y0, x0 + TILE_M + 2 * m, y0 + TILE_M + 2 * m), LAYER, RES)
        _tiles[key] = (z, xc, yc)
    return _tiles[key]


def _disc(x, y, r):
    """Pixels MNT (xs, ys, zs) dans le disque de rayon r autour de (x, y)."""
    z, xc, yc = _tile((int(x // TILE_M), int(y // TILE_M)))
    j0 = max(int((x - r - xc[0]) / RES), 0)
    i0 = max(int((yc[0] - y - r) / RES), 0)
    n = int(2 * r / RES) + 3
    zz = z[i0:i0 + n, j0:j0 + n]
    XX, YY = np.meshgrid(xc[j0:j0 + n], yc[i0:i0 + n])
    m = ((XX - x) ** 2 + (YY - y) ** 2 <= r * r) & ~np.isnan(zz)
    return XX[m], YY[m], zz[m]


def buildings(bbox):
    """Union des emprises de bâtiments BD TOPO (EPSG:2154) sur bbox, en cache."""
    from shapely.geometry import shape
    from shapely.ops import unary_union
    os.makedirs(BDTOPO_CACHE_DIR, exist_ok=True)
    b = [round(v) for v in bbox]
    f = os.path.join(BDTOPO_CACHE_DIR, 'batiment_{}_{}_{}_{}.json'.format(*b))
    if not os.path.exists(f):
        feats, start = [], 0
        while True:
            r = ers.get_with_retry(WFS_URL, params=dict(
                SERVICE='WFS', VERSION='2.0.0', REQUEST='GetFeature',
                TYPENAMES='BDTOPO_V3:batiment', SRSNAME='EPSG:2154',
                BBOX='{},{},{},{},EPSG:2154'.format(*b),
                OUTPUTFORMAT='application/json', COUNT=5000,
                STARTINDEX=start), timeout=180)
            fs = r.json()['features']
            feats += [{'geometry': x['geometry']} for x in fs]
            if len(fs) < 5000:
                break
            start += 5000
        with open(f, 'w') as fh:
            json.dump(feats, fh)
    with open(f) as fh:
        feats = json.load(fh)
    with np.errstate(invalid='ignore'):
        return unary_union([shape(x['geometry']).buffer(0)
                            for x in feats if x['geometry']])


def _gradient(x, y, bld):
    from shapely.vectorized import contains
    xs, ys, zs = _disc(x, y, RADIUS_M)
    if bld is not None and not bld.is_empty and len(xs):
        k = ~contains(bld, xs, ys)
        xs, ys, zs = xs[k], ys[k], zs[k]
    if len(xs) < MIN_PIXELS:
        return np.nan, np.nan
    a, b, _c, _r2, _keep = ers.fit_plane_robust(xs, ys, zs)
    return 100 * a, 100 * b


def local_slope_1hz(x, y):
    """x, y : positions EPSG:2154 à ~1 Hz, dans l'ordre du trajet.
    Retourne la pente signée (%) à chaque position (NaN si indéfinie)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    out = np.full(n, np.nan)
    if n < 2 * HEADING_HALF_S + 1:
        return out
    m = RADIUS_M + 10
    bld = buildings((x.min() - m, y.min() - m, x.max() + m, y.max() + m))
    i = np.arange(n)
    a = np.maximum(0, i - HEADING_HALF_S)
    b = np.minimum(n - 1, i + HEADING_HALF_S)
    dx, dy = x[b] - x[a], y[b] - y[a]
    L = np.hypot(dx, dy)
    for k in range(n):
        if L[k] < MIN_DISP_M:
            continue
        gx, gy = _gradient(x[k], y[k], bld)
        s = (gx * dx[k] + gy * dy[k]) / L[k]
        out[k] = s if abs(s) <= MAX_ABS_PCT else np.nan
    return out


def local_slope_for_track(x, y, frame, fps=30.0):
    """Pente locale pour toutes les lignes d'un trajet (positions répétées à la
    cadence IMU). Regroupe par seconde vidéo (frame // fps), calcule à 1 Hz,
    puis interpole linéairement dans le temps sur chaque ligne.
    Retourne (pente par ligne, nombre de secondes valides, nombre écartées)."""
    x, y, frame = (np.asarray(v, float) for v in (x, y, frame))
    sec = np.floor(frame / fps)
    secs, inv = np.unique(sec, return_inverse=True)
    cnt = np.bincount(inv)
    xm = np.bincount(inv, x) / cnt
    ym = np.bincount(inv, y) / cnt
    fm = np.bincount(inv, frame) / cnt
    s1 = local_slope_1hz(xm, ym)
    ok = ~np.isnan(s1)
    if ok.sum() == 0:
        return np.full(len(x), np.nan), 0, len(s1)
    return np.interp(frame, fm[ok], s1[ok]), int(ok.sum()), int((~ok).sum())
