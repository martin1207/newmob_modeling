#!/usr/bin/env python3
"""Recalcul robuste de road_width — méthode OBB (rectangle orienté minimal).

Corrige les 3 défauts de build_clean_dataset.py (polygon_width_at_point) :
  1. plus de perpendiculaire de 200 m coupée obliquement (inflation 1/sin θ) ;
  2. plus de `inter.length` sommant les segments d'un polygone concave ;
  3. plus de repli "polygone le plus proche" + interpolation.

Principe :
  - largeur d'un polygone = petit côté de son rectangle orienté minimal (OBB) ;
  - un point GPS ne reçoit une largeur QUE s'il est CONTENU dans un polygone
    de type `street` (sinon NaN) ;
  - les places / parcs sont marqués `space_type` (espace ouvert), pas une rue.

Sortie : road_width_fixed.csv  (source, frame, road_width_obb_m, space_type)
Pur numpy / matplotlib.path — aucune dépendance geopandas/shapely.
"""
import os, glob, json, math
import numpy as np
import pandas as pd
from matplotlib.path import Path

ROOT      = '/Volumes/My Passport/NEWMOB'
GEOJSON   = os.path.join(ROOT, 'road_with_slope.geojson')
IMU_DIR   = os.path.join(ROOT, 'escooter')
CLEAN     = os.path.join(ROOT, 'clean_dataset.csv')
OUT       = os.path.join(ROOT, 'road_width_fixed.csv')

# ---------------------------------------------------------------- OBB width
def ll_to_m(ring, lat0):
    """Ring lon/lat -> mètres locaux (équirectangulaire autour de lat0)."""
    k = math.cos(math.radians(lat0))
    return np.array([[p[0] * 111320.0 * k, p[1] * 110540.0] for p in ring])

def obb_min_width(xy):
    """Petit côté du rectangle orienté minimal (rotating calipers, O(n²) — ok, n petit)."""
    pts = xy[:-1] if np.allclose(xy[0], xy[-1]) else xy
    n = len(pts)
    best = math.inf
    for i in range(n):
        e = pts[(i + 1) % n] - pts[i]
        L = math.hypot(*e)
        if L == 0:
            continue
        u = e / L
        v = np.array([-u[1], u[0]])
        proj = (pts - pts[i]) @ v
        best = min(best, proj.max() - proj.min())
    return best

# ---------------------------------------------------------------- load polygons
print('Chargement des polygones…')
gj = json.load(open(GEOJSON))
polys = []   # dict: type, path(lon/lat), width_m
for f in gj['features']:
    g = f['geometry']
    if g['type'] != 'Polygon':
        continue
    ring = g['coordinates'][0]
    lat0 = sum(p[1] for p in ring) / len(ring)
    w = obb_min_width(ll_to_m(ring, lat0))
    typ = f['properties'].get('type')
    polys.append({
        'type':  typ if typ is not None else 'unknown',
        'path':  Path(np.array([(p[0], p[1]) for p in ring])),
        'bbox':  (min(p[0] for p in ring), min(p[1] for p in ring),
                  max(p[0] for p in ring), max(p[1] for p in ring)),
        'width': w,
    })
streets = [p for p in polys if p['type'] == 'street']
parks   = [p for p in polys if p['type'] == 'park']
others  = [p for p in polys if p['type'] not in ('street', 'park')]  # place/unknown → non traités
print(f'  {len(polys)} polygones — {len(streets)} street, {len(parks)} park, {len(others)} autres')

# ---------------------------------------------------------------- IMU discovery
def find_imu(prefix):
    for pat in (f'{prefix}*corrected_with_offset_gpsfixed*.csv',
                f'{prefix}*corrected_with_offset*.csv',
                f'{prefix}*.csv'):
        hits = glob.glob(os.path.join(IMU_DIR, pat))
        if hits:
            return hits[0]
    return None

def assign(lons, lats, poly_list):
    """Pour chaque point (lon,lat) : indices du 1er polygone le contenant, sinon -1.
    En cas de chevauchement (rare), garde le plus étroit."""
    out_w   = np.full(len(lons), np.nan)
    out_typ = np.array([''] * len(lons), dtype=object)
    pts = np.column_stack([lons, lats])
    # tri des polygones par largeur croissante -> le plus étroit gagne
    for p in sorted(poly_list, key=lambda d: d['width']):
        mnx, mny, mxx, mxy = p['bbox']
        cand = (lons >= mnx) & (lons <= mxx) & (lats >= mny) & (lats <= mxy) & np.isnan(out_w)
        if not cand.any():
            continue
        inside = p['path'].contains_points(pts[cand])
        idx = np.where(cand)[0][inside]
        out_w[idx]   = p['width']
        out_typ[idx] = p['type']
    return out_w, out_typ

# ---------------------------------------------------------------- process sources
sources = pd.read_csv(CLEAN, usecols=['source'])['source'].unique()
records = []
n_no_file = 0
for src in sources:
    f = find_imu(src)
    if f is None:
        n_no_file += 1
        print(f'  ⚠ pas de fichier IMU : {src[-40:]}')
        continue
    imu = pd.read_csv(f, usecols=lambda c: c in ('Lat', 'Long', 'frame'))
    if not {'Lat', 'Long', 'frame'}.issubset(imu.columns):
        print(f'  ⚠ colonnes manquantes : {src[-40:]}')
        continue
    imu = imu.dropna(subset=['Lat', 'Long', 'frame'])
    imu = imu[(imu['Lat'] != 0) & (imu['Long'] != 0)]
    lons = imu['Long'].to_numpy(float)
    lats = imu['Lat'].to_numpy(float)

    w_street, _  = assign(lons, lats, streets)
    w_park,   _  = assign(lons, lats, parks)
    _, t_other   = assign(lons, lats, others)   # place/unknown : type seulement

    space_type = np.where(~np.isnan(w_street), 'street',
                  np.where(~np.isnan(w_park),  'park',
                   np.where(t_other != '', t_other, 'none')))
    # largeur retenue : rue si dispo, sinon parc (places/unknown = NaN, non traités)
    w_kept = np.where(~np.isnan(w_street), w_street, w_park)
    rec = pd.DataFrame({
        'source': src,
        'frame':  imu['frame'].to_numpy(int),   # GPS_OFFSET_FRAMES = 0
        'road_width_obb_m': w_street,            # NaN hors rue (voulu)
        'width_kept_obb_m': w_kept,              # rue OU parc (NaN si place/unknown/none)
        'space_type': space_type,
    })
    records.append(rec)

fixed = pd.concat(records, ignore_index=True)
fixed = fixed.drop_duplicates(subset=['source', 'frame'])
fixed.to_csv(OUT, index=False)
print(f'\n-> {OUT}  ({len(fixed)} lignes GPS, {n_no_file} sources sans fichier)')

# ---------------------------------------------------------------- diagnostics
clean = pd.read_csv(CLEAN, usecols=['source', 'frame', 'road_width_perp_m'])
m = clean.merge(fixed, on=['source', 'frame'], how='left')
N = len(m)
print(f'\n=== Couverture sur les {N} frames de clean_dataset ===')
print(m['space_type'].fillna('unmatched').value_counts()
      .apply(lambda c: f'{c:7d}  ({100*c/N:5.1f}%)').to_string())

print('\n=== road_width : ANCIEN (perp 200m) vs NOUVEAU (OBB street-only) ===')
old = m['road_width_perp_m']
new = m['road_width_obb_m']
for name, s in (('ANCIEN', old), ('NOUVEAU', new)):
    v = s.dropna()
    print(f'  {name:8}: n={len(v):7d}  min {v.min():6.2f}  méd {v.median():6.2f}  '
          f'p95 {v.quantile(.95):6.2f}  max {v.max():7.2f}')
