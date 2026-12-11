"""
enrich_road_slope.py
─────────────────────────────────────────────────────────────────────────────
Enrichit road.gpkg avec des informations de pente moyenne par polygone (rue,
place, parc), à exécuter UNE SEULE FOIS (les résultats sont sauvegardés dans
road_with_slope.gpkg + cache d'altitudes réutilisable).

Méthode
─────────
Source d'altitude (paramètre ELEVATION_SOURCE) :
  - 'lidarhd' (défaut) : MNT LiDAR HD de l'IGN, pas de 0,5 m, sol nu,
              lu en raster float32 (WMS-R Géoplateforme, gratuit, sans clé).
              Vérifié : MNS − MNT ≈ 0 m sur les polygones → la surface
              mesurée est bien la surface roulée (dalles comprises).
  - 'rgealti' : RGE ALTI® via la même voie (repli hors couverture LiDAR HD).
  - 'eudem'   : EU-DEM 25 m via OpenTopoData (ancienne source). Modèle de
              surface : en ville ~10 m trop haut et pentes gonflées par le
              bâti (pentes vs LiDAR HD : r = 0,19, 30 % de sens inversé).

1. Échantillonnage en EPSG:2154 :
   - raster IGN → tous les pixels du MNT à l'intérieur du polygone érodé
     de 1 m (bordures, murets, talus exclus), sous-échantillonnés à 20 000.
   - EU-DEM     → centroïde + 8 points en couronne à 30 m (il faut sortir du
     polygone pour traverser plusieurs pixels de 25 m).
2. Cache local : elevation_cache_raster/*.npy (IGN), elevation_cache.csv
   (EU-DEM).
3. On ajuste le plan  z = a·x + b·y + c  par moindres carrés dans EPSG:2154
   (x et y en mètres, donc a et b sont en m/m, sans dimension), avec rejet
   itératif des aberrants (|résidu| > max(0,5 m ; 3·MAD)) dès 20 points.
4. On dérive :
       slope_pct_max     = 100 · √(a² + b²)        % (pente maximale)
       slope_heading_deg = atan2(a, b)·180/π       ° depuis le Nord
                                                     (sens de la MONTÉE)
       slope_grad_x_pct  = 100 · a                  composante % le long de X
       slope_grad_y_pct  = 100 · b                  composante % le long de Y
       elev_mean_m       = altitude moyenne des échantillons
       slope_r2          = R² de l'ajustement du plan
       slope_n_samples   = nombre d'altitudes valides
       slope_n_inliers   = points retenus après rejet des aberrants
       elev_source       = source d'altitude utilisée

Signer la pente côté trajet
────────────────────────────
À tout point GPS, si (vx, vy) est le vecteur unitaire de déplacement dans
EPSG:2154 :
    slope_signed_pct = slope_grad_x_pct · vx + slope_grad_y_pct · vy
→ positif = montée dans le sens de circulation, négatif = descente.

Limites des services
─────────────────────
- Géoplateforme : pas de clé, ≤ 5 req/s par IP ; 1 GetMap par polygone
  (43 requêtes, puis cache). Côté max 2000 px (pas élargi au-delà).
- OpenTopoData : ~1 req/s, 1000 req/jour, 100 locations/requête.
- L'API ponctuelle /altimetrie/…/elevation.json (ign_rge_alti_wld) n'est pas
  utilisée : paliers effectifs de ~3 m.
─────────────────────────────────────────────────────────────────────────────
"""

import os
import math
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point

try:
    import requests
except ImportError:
    raise SystemExit("module `requests` requis : pip install requests")


# ── Paramètres ───────────────────────────────────────────────────────────────
ROAD_GPKG_IN             = '/Volumes/My Passport/NEWMOB/road_width_slope/road.geojson'
# Sortie en GeoJSON : SQLite (.gpkg) ne fonctionne pas correctement sur certains
# disques externes (verrous POSIX manquants → "readonly database"). GeoJSON est
# du texte plat, donc aucun problème de locking ; 42 polygones → ~100 Ko.
ROAD_GPKG_OUT            = '/Volumes/My Passport/NEWMOB/road_width_slope/road_with_slope.geojson'
# Source d'altitude :
#   'lidarhd' → MNT LiDAR HD de l'IGN, 0,5 m (sol nu : bâti et végétation
#               retirés), lu en raster float32 via le WMS-R de la Géoplateforme
#               (data.geopf.fr, gratuit, sans clé). Défaut.
#   'rgealti' → RGE ALTI® (couche ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES),
#               même mécanisme ; repli si une zone n'est pas encore en LiDAR HD.
#   'eudem'   → EU-DEM 25 m via OpenTopoData (ancienne source, gardée pour
#               comparaison). ⚠ modèle de surface (inclut le bâti) : altitudes
#               ~10 m trop hautes en ville et pentes gonflées.
# NB : l'API ponctuelle /altimetrie/…/elevation.json (ressource
# ign_rge_alti_wld) n'est PAS utilisée : elle renvoie des paliers de ~3 m.
ELEVATION_SOURCE         = 'lidarhd'

WMS_URL                  = 'https://data.geopf.fr/wms-r/wms'
RASTER_SOURCES = {
    'lidarhd': dict(label='IGN MNT LiDAR HD 0,5 m (WMS-R Géoplateforme)',
                    layer='IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93',
                    res_m=0.5),
    'rgealti': dict(label='IGN RGE ALTI (WMS-R Géoplateforme)',
                    layer='ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES',
                    res_m=1.0),
}
RASTER_CACHE_DIR         = '/Volumes/My Passport/NEWMOB/elevation_cache_raster'
RASTER_MAX_PX            = 2000     # côté max d'une requête WMS (pas dégradé au-delà)
RASTER_NODATA_BELOW      = -1000.0
RASTER_EROSION_M         = 1.0      # on ignore la bordure (trottoirs, murets, talus)
RASTER_MIN_PIXELS        = 30       # sinon : polygone non érodé
RASTER_FIT_MAX_PIXELS    = 20000    # sous-échantillonnage pour l'ajustement

# EU-DEM (API ponctuelle OpenTopoData)
ELEVATION_API_URL        = 'https://api.opentopodata.org/v1/eudem25m'
ELEVATION_CACHE_FILE     = '/Volumes/My Passport/NEWMOB/elevation_cache_raster/elevation_cache.csv'
ELEVATION_BATCH_SIZE     = 100
ELEVATION_RATE_SECONDS   = 1.1     # >= 1 s entre requêtes (free tier)
ELEVATION_CACHE_DECIMALS = 5       # ~1 m → bien plus fin que le DEM 25 m

# Échantillonnage 'ring' (EU-DEM) : un MNT 25 m impose de sortir du polygone
SAMPLE_RADIUS_M          = 30.0    # rayon de la couronne autour du centroïde
SAMPLE_N_RADIAL          = 8       # points sur la couronne (+ 1 centroïde)

# ── Cache d'altitudes ────────────────────────────────────────────────────────
def load_elevation_cache():
    if not os.path.exists(ELEVATION_CACHE_FILE):
        return {}
    try:
        df = pd.read_csv(ELEVATION_CACHE_FILE)
        return {(float(r.lat), float(r.lon)): float(r.elevation_m)
                for r in df.itertuples(index=False)
                if pd.notna(r.elevation_m)}
    except Exception as e:
        print(f"⚠  Cache illisible ({e}) — repart de zéro")
        return {}


def save_elevation_cache(cache):
    df = pd.DataFrame(
        [{'lat': k[0], 'lon': k[1], 'elevation_m': v} for k, v in cache.items()]
    )
    df.to_csv(ELEVATION_CACHE_FILE, index=False)


def round_key(lat, lon):
    return (round(float(lat), ELEVATION_CACHE_DECIMALS),
            round(float(lon), ELEVATION_CACHE_DECIMALS))


# ── Requêtes API batchées ────────────────────────────────────────────────────
def _query_batch(batch):
    """batch : liste de (lat, lon) → liste d'altitudes EU-DEM (nan si absente)."""
    d = ELEVATION_CACHE_DECIMALS
    locations = '|'.join(f"{lat:.{d}f},{lon:.{d}f}" for lat, lon in batch)
    r = requests.get(ELEVATION_API_URL, params={'locations': locations},
                     timeout=30)
    r.raise_for_status()
    return [float(res['elevation']) if res.get('elevation') is not None
            else np.nan for res in r.json().get('results', [])]


# ── MNT raster IGN (WMS-R, float32) ──────────────────────────────────────────
def get_with_retry(url, params, timeout=120, tries=6):
    """GET avec nouvelles tentatives (backoff 2, 4, 8… s) sur erreur serveur
    5xx / 429 / coupure réseau : la Géoplateforme renvoie parfois des 502."""
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
                return r
            err = requests.HTTPError(f"{r.status_code} {r.reason}", response=r)
        except (requests.ConnectionError, requests.Timeout) as e:
            err = e
        if k == tries - 1:
            raise err
        time.sleep(2 ** (k + 1))


def fetch_dem_raster(bbox, layer, res):
    """Récupère le MNT sur bbox (EPSG:2154) au pas `res` (m). Retourne
    (z [H×W] float avec nan, x_centres [W], y_centres [H]). Cache .npy."""
    minx, miny, maxx, maxy = bbox
    res = max(res, (maxx - minx) / RASTER_MAX_PX, (maxy - miny) / RASTER_MAX_PX)
    W = int(math.ceil((maxx - minx) / res))
    H = int(math.ceil((maxy - miny) / res))
    maxx, maxy = minx + W * res, miny + H * res
    os.makedirs(RASTER_CACHE_DIR, exist_ok=True)
    tag = f"{layer}_{minx:.1f}_{miny:.1f}_{res:.3f}_{W}x{H}".replace('/', '_')
    fpath = os.path.join(RASTER_CACHE_DIR, tag + '.npy')
    if os.path.exists(fpath):
        z = np.load(fpath)
    else:
        r = get_with_retry(WMS_URL, params=dict(
            SERVICE='WMS', VERSION='1.3.0', REQUEST='GetMap', LAYERS=layer,
            STYLES='', CRS='EPSG:2154',
            BBOX=f"{minx},{miny},{maxx},{maxy}",   # EPSG:2154 : ordre x,y
            WIDTH=W, HEIGHT=H, FORMAT='image/x-bil;bits=32'), timeout=120)
        if 'bil' not in r.headers.get('content-type', ''):
            raise RuntimeError(f"réponse WMS inattendue : {r.text[:200]}")
        z = np.frombuffer(r.content, dtype='<f4').reshape(H, W).astype(float)
        np.save(fpath, z)
        time.sleep(0.25)                            # ≤ 5 req/s Géoplateforme
    z = np.where(z < RASTER_NODATA_BELOW, np.nan, z)
    xc = minx + (np.arange(W) + 0.5) * res
    yc = maxy - (np.arange(H) + 0.5) * res          # ligne 0 = nord
    return z, xc, yc


def raster_samples(poly_2154, src):
    """Pixels du MNT à l'intérieur du polygone érodé → (xs, ys, zs)."""
    from shapely.vectorized import contains
    with np.errstate(invalid='ignore'):          # faux positif shapely 2.0.1
        inner = poly_2154.buffer(-RASTER_EROSION_M)
    b = poly_2154.bounds
    z, xc, yc = fetch_dem_raster((b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2),
                                 src['layer'], src['res_m'])
    X, Y = np.meshgrid(xc, yc)
    m = ~np.isnan(z)
    mi = m & contains(inner, X, Y) if not inner.is_empty else m & False
    if mi.sum() < RASTER_MIN_PIXELS:
        mi = m & contains(poly_2154, X, Y)
    xs, ys, zs = X[mi], Y[mi], z[mi]
    if len(xs) > RASTER_FIT_MAX_PIXELS:
        idx = np.random.default_rng(0).choice(len(xs), RASTER_FIT_MAX_PIXELS,
                                              replace=False)
        xs, ys, zs = xs[idx], ys[idx], zs[idx]
    return xs, ys, zs


def fetch_elevations(latlons, cache):
    """latlons : liste de (lat, lon) en WGS84.
    Retourne un np.array d'altitudes alignées, np.nan si introuvable."""
    n = len(latlons)
    out = np.full(n, np.nan, dtype=float)
    missing_idx, missing_keys = [], []

    for i, (lat, lon) in enumerate(latlons):
        if lat is None or lon is None or np.isnan(lat) or np.isnan(lon):
            continue
        key = round_key(lat, lon)
        if key in cache:
            out[i] = cache[key]
        else:
            missing_idx.append(i)
            missing_keys.append(key)

    if not missing_keys:
        return out

    unique_keys = list(dict.fromkeys(missing_keys))
    n_batches = (len(unique_keys) + ELEVATION_BATCH_SIZE - 1) // ELEVATION_BATCH_SIZE
    print(f"   {len(unique_keys)} altitudes à récupérer ({n_batches} batch(es))")

    for b, start in enumerate(range(0, len(unique_keys), ELEVATION_BATCH_SIZE)):
        batch = unique_keys[start:start + ELEVATION_BATCH_SIZE]
        try:
            elevs = _query_batch(batch)
            if len(elevs) != len(batch):
                raise ValueError(f"{len(elevs)} réponses pour {len(batch)} points")
            for key, elev in zip(batch, elevs):
                cache[key] = elev
            print(f"     batch {b+1}/{n_batches} ✔  ({len(batch)} points)")
        except Exception as e:
            print(f"     batch {b+1}/{n_batches} ❌  {e}")
            for key in batch:
                cache.setdefault(key, np.nan)
        time.sleep(ELEVATION_RATE_SECONDS)

    for i, key in zip(missing_idx, missing_keys):
        out[i] = cache.get(key, np.nan)

    save_elevation_cache(cache)
    return out


# ── Échantillonnage et ajustement de plan ────────────────────────────────────
def sample_points_around_centroid(poly_2154,
                                  radius=SAMPLE_RADIUS_M,
                                  n_radial=SAMPLE_N_RADIAL):
    """Centroïde + n_radial points à `radius` (en mètres, EPSG:2154)."""
    c = poly_2154.centroid
    pts = [(c.x, c.y)]
    for k in range(n_radial):
        theta = 2 * math.pi * k / n_radial
        pts.append((c.x + radius * math.cos(theta),
                    c.y + radius * math.sin(theta)))
    return pts


def fit_plane(xs, ys, zs):
    """Régression z = a·x + b·y + c. Retourne (a, b, c, r2)."""
    if len(xs) < 3:
        return np.nan, np.nan, np.nan, np.nan
    A = np.column_stack([xs, ys, np.ones(len(xs))])
    coef, *_ = np.linalg.lstsq(A, zs, rcond=None)
    a, b, c = coef
    pred = A @ coef
    ss_res = np.sum((zs - pred) ** 2)
    ss_tot = np.sum((zs - zs.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(a), float(b), float(c), float(r2)


ROBUST_MIN_N        = 20     # en dessous (anneau EU-DEM, 9 pts) → OLS simple
ROBUST_K_MAD        = 3.0
ROBUST_MIN_THRESH_M = 0.5
ROBUST_MAX_ITER     = 5


def fit_plane_robust(xs, ys, zs):
    """Plan ajusté avec rejet itératif des aberrants (|résidu| > max(0.5 m,
    3·MAD·1.4826)) : talus, trémies, murets en bord de polygone ne doivent
    pas dicter la pente de la surface roulée. Retourne
    (a, b, c, r2, inlier_mask)."""
    keep = np.ones(len(xs), dtype=bool)
    if len(xs) < ROBUST_MIN_N:
        return (*fit_plane(xs, ys, zs), keep)
    # centrage pour le conditionnement (coordonnées Lambert ~ 1e6 m)
    x0, y0 = xs.mean(), ys.mean()
    xc, yc = xs - x0, ys - y0
    for _ in range(ROBUST_MAX_ITER):
        a, b, c, _r2 = fit_plane(xc[keep], yc[keep], zs[keep])
        res = zs - (a * xc + b * yc + c)
        mad = np.median(np.abs(res[keep] - np.median(res[keep])))
        thr = max(ROBUST_MIN_THRESH_M, ROBUST_K_MAD * 1.4826 * mad)
        new_keep = np.abs(res) <= thr
        if new_keep.sum() < max(3, len(xs) // 2) or (new_keep == keep).all():
            break
        keep = new_keep
    a, b, c, r2 = fit_plane(xc[keep], yc[keep], zs[keep])
    return a, b, c - a * x0 - b * y0, r2, keep


# ── Pipeline ─────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("Enrichissement road.gpkg avec pente moyenne par polygone")
    print("=" * 65)

    road_wgs = gpd.read_file(ROAD_GPKG_IN)
    print(f"  Lecture : {len(road_wgs)} polygones (CRS source : {road_wgs.crs})")

    road_2154 = road_wgs.to_crs(epsg=2154).reset_index(drop=True)

    # 1–2) Altitudes par polygone : liste de (xs, ys, zs) en EPSG:2154
    samples = []
    if ELEVATION_SOURCE in RASTER_SOURCES:
        src = RASTER_SOURCES[ELEVATION_SOURCE]
        print(f"MNT raster : {src['label']} (cache {RASTER_CACHE_DIR})")
        for i, geom in enumerate(road_2154.geometry):
            samples.append(raster_samples(geom, src))
        print(f"  {sum(len(s[0]) for s in samples)} pixels au total")
    else:
        cache = load_elevation_cache()
        print(f"  Cache altitudes : {len(cache)} points déjà mémorisés\n")
        all_pts = [sample_points_around_centroid(g) for g in road_2154.geometry]
        flat_xy = [pt for pts in all_pts for pt in pts]
        flat_gs = gpd.GeoSeries([Point(x, y) for x, y in flat_xy],
                                crs="EPSG:2154").to_crs(epsg=4326)
        print("Requêtes altitude (cache + OpenTopoData EU-DEM 25 m)…")
        flat_elev = fetch_elevations([(p.y, p.x) for p in flat_gs], cache)
        cursor = 0
        for pts in all_pts:
            n = len(pts)
            samples.append((np.array([p[0] for p in pts]),
                            np.array([p[1] for p in pts]),
                            flat_elev[cursor:cursor + n]))
            cursor += n

    # 3) Ajuster un plan par polygone
    print("\nAjustement du plan de pente par polygone…")
    rows = []
    for xs, ys, zs in samples:
        mask = ~np.isnan(zs)
        if mask.sum() < 3:
            rows.append({
                'slope_pct_max':     np.nan,
                'slope_heading_deg': np.nan,
                'slope_grad_x_pct':  np.nan,
                'slope_grad_y_pct':  np.nan,
                'elev_mean_m':       np.nan,
                'slope_r2':          np.nan,
                'slope_n_samples':   int(mask.sum()),
            })
            continue

        a, b, c, r2, inl = fit_plane_robust(xs[mask], ys[mask], zs[mask])
        # gradient en % par mètre :
        grad_x_pct = 100.0 * a
        grad_y_pct = 100.0 * b
        slope_pct  = math.hypot(grad_x_pct, grad_y_pct)
        # azimut depuis le Nord (axe Y de EPSG:2154 ≈ Nord), positif vers l'Est
        heading    = math.degrees(math.atan2(a, b)) if not (np.isnan(a) or np.isnan(b)) else np.nan

        rows.append({
            'slope_pct_max':     slope_pct,
            'slope_heading_deg': heading,
            'slope_grad_x_pct':  grad_x_pct,
            'slope_grad_y_pct':  grad_y_pct,
            'elev_mean_m':       float(np.nanmean(zs)),
            'slope_r2':          r2,
            'slope_n_samples':   int(mask.sum()),
            'slope_n_inliers':   int(inl.sum()),
        })

    slope_df = pd.DataFrame(rows)
    enriched = pd.concat([road_wgs.reset_index(drop=True), slope_df], axis=1)
    enriched = gpd.GeoDataFrame(enriched, geometry='geometry', crs=road_wgs.crs)
    enriched['elev_source'] = ELEVATION_SOURCE

    # 4) Sauvegarde (GeoJSON pour éviter les verrous SQLite sur disque externe)
    if os.path.exists(ROAD_GPKG_OUT):
        os.remove(ROAD_GPKG_OUT)
    enriched.to_file(ROAD_GPKG_OUT, driver='GeoJSON')

    # Nettoyer aussi un éventuel .gpkg d'un run précédent (et ses journaux)
    leftover_gpkg = ROAD_GPKG_OUT.replace('.geojson', '.gpkg')
    for ext in ('', '-journal', '-wal', '-shm'):
        p = leftover_gpkg + ext
        if os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass
    print("\n" + "=" * 65)
    print(f"✔  Écrit : {ROAD_GPKG_OUT}")
    print("=" * 65)

    # Résumé
    print("\nRésumé des pentes (slope_pct_max, %) :")
    print(enriched['slope_pct_max'].describe().round(2).to_string())

    n_nan = enriched['slope_pct_max'].isna().sum()
    if n_nan:
        print(f"\n⚠  {n_nan} polygone(s) sans pente (altitudes manquantes).")

    print("\nQuelques exemples :")
    cols = ['type', 'elev_mean_m', 'slope_pct_max', 'slope_heading_deg', 'slope_r2']
    cols = [c for c in cols if c in enriched.columns]
    print(enriched[cols].head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--source', choices=[*RASTER_SOURCES, 'eudem'],
                    default=ELEVATION_SOURCE)
    ap.add_argument('--out', default=ROAD_GPKG_OUT,
                    help="GeoJSON de sortie (défaut : road_with_slope.geojson)")
    args = ap.parse_args()
    ELEVATION_SOURCE, ROAD_GPKG_OUT = args.source, args.out
    main()
