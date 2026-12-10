# -*- coding: utf-8 -*-
"""
AYC - cenario B (base da v4): fronteira sem os pixels altos em terreno
declivoso, RF com as mesmas 11 covariaveis da v3.

Alteracao em relacao a v3:
  - Fronteira: remove de resultados/final_df_pot.csv (2103 linhas) todas as
    linhas com SLP > 15 graus E GEDI RH98 > 55 m (SLP e GEDI estao x100):
    201 linhas / 127 pixels unicos, todos em MG -> 1902 linhas.
  - RF: identico a v3 (RandomForestRegressor, 200 arvores, max_depth=None,
    random_state=42; 10-fold CV com shuffle, random_state=42), com as 11
    covariaveis AP, PS, PW, PD, AT, TM, WC, CC, ELEV, SLP, CURV.
  - Mapas: AYC, incerteza RF (DP entre arvores), incerteza espacial (DP em
    janela 9x9 sobre o mosaico de AYC elegivel), incerteza total (soma em
    quadratura) e indicador de extrapolacao (% das 11 covariaveis fora da
    faixa de treino), como em incerteza_*.py.

As mascaras sao as da v3, lidas dos produtos ja existentes (nao dependem do
modelo):
  - elegivel  = pixels validos de predicted_pot_uncertainty_total
  - plantio   = pixels validos de predicted_pot_clip_masked_plantio

Nada da v3 e sobrescrito. Saidas em resultados/cenario_b/.

Requer: resultados/cubos-atual/cubo_<id>.tif (13 bandas: MASK, GEDI, AP, PS,
PW, PD, AT, TM, WC, CC, ELEV, SLP, CURV).

Uso (da raiz do projeto); cada etapa retoma de onde parou se interrompida:
  .venv/bin/python scripts/modelo_cenario_b.py fit
  .venv/bin/python scripts/modelo_cenario_b.py cv
  .venv/bin/python scripts/modelo_cenario_b.py predict   [limite]
  .venv/bin/python scripts/modelo_cenario_b.py spatial
  .venv/bin/python scripts/modelo_cenario_b.py summary
  .venv/bin/python scripts/modelo_cenario_b.py all
"""

import glob
import os
import re
import sys
import time

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestRegressor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
RES = os.path.join(ROOT, 'resultados')
OUT = os.path.join(RES, 'cenario_b')
CUBE_DIR = os.path.join(RES, 'cubos-atual')
V3_POT = os.path.join(RES, 'predicted_pot')
V3_PLANT = os.path.join(RES, 'predicted_pot_clip_masked_plantio')
V3_UNC = os.path.join(RES, 'predicted_pot_uncertainty_total')
V3_EXT = os.path.join(RES, 'predicted_pot_extrapolation')
STATES_SHP = os.path.join(RES, 'shape-estados', 'BR_UF_2022.shp')

DIRS = {k: os.path.join(OUT, k) for k in ('ayc', 'unc_rf', 'unc_spatial', 'unc_total', 'ext')}
MODEL_PATH = os.path.join(OUT, 'modelo_rf_cenario_b.pkl')
TRAIN_PATH = os.path.join(OUT, 'fronteira_filtrada.csv')

CUBE_BANDS = ['MASK', 'GEDI', 'AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']
FEATURES_V3 = ['AP', 'PS', 'PW', 'PD', 'AT', 'TM', 'WC', 'CC', 'ELEV', 'SLP', 'CURV']
FEATURES = FEATURES_V3
SLP_MAX = 15 * 100      # graus x100
GEDI_MAX = 55 * 100     # m x100
Y_SCALE = 100.0
NODATA = -9999
WINDOW = 9
RADIUS = WINDOW // 2
ROW_BLOCK = 600
STATES = ['MA', 'TO', 'PI', 'BA', 'MG', 'MS']
COARSE = 0.009
CUBE_RE = re.compile(r'^cubo_(\d+)\.tif$')


def rf():
    return RandomForestRegressor(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1)


def removal_mask(df):
    return (df['SLP'] > SLP_MAX) & (df['GEDI'] > GEDI_MAX)


# ----------------------------------------------------------------- fit
def fit():
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(os.path.join(RES, 'final_df_pot.csv'))
    rm = removal_mask(df)
    df[rm].to_csv(os.path.join(OUT, 'fronteira_linhas_removidas.csv'), index=False)
    df[~rm].to_csv(TRAIN_PATH, index=False)
    train = df[~rm]
    model = rf().fit(train[FEATURES], train['GEDI'])
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f'fronteira: {len(df)} -> {len(train)} linhas ({rm.sum()} removidas); modelo salvo em {MODEL_PATH}')


# ----------------------------------------------------------------- cv
def cv():
    """Validacao cruzada no mesmo formato das tabelas da v3
    (modelo_cv.py / modelo_relatorio.py)."""
    from sklearn.metrics import r2_score
    from sklearn.model_selection import KFold
    tab = os.path.join(OUT, 'tabelas')
    os.makedirs(tab, exist_ok=True)
    df = pd.read_csv(TRAIN_PATH)
    X, y = df[FEATURES], df['GEDI']
    model = rf()
    folds, imps = [], []
    oof = np.full(len(df), np.nan)
    fid = np.zeros(len(df), int)

    def met(a, b):
        return dict(RMSE=np.sqrt(np.mean((a - b) ** 2)), MAE=np.mean(np.abs(a - b)), BIAS=np.mean(b - a),
                    UNDER=np.mean(b < a), R2=r2_score(a, b))
    for k, (tr, va) in enumerate(KFold(10, shuffle=True, random_state=42).split(X), start=1):
        model.fit(X.iloc[tr], y.iloc[tr])
        p = model.predict(X.iloc[va])
        oof[va], fid[va] = p, k
        imps.append(model.feature_importances_)
        m = met(y.iloc[va].values / Y_SCALE, p / Y_SCALE)
        m.update(fold=k, n_val=len(va))
        folds.append(m)
    f = pd.DataFrame(folds)[['fold', 'n_val', 'RMSE', 'MAE', 'BIAS', 'UNDER', 'R2']]
    f.to_csv(os.path.join(tab, 'rf_cv_folds.csv'), index=False, float_format='%.4f')
    ym, om = y.values / Y_SCALE, oof / Y_SCALE
    pl = met(ym, om)
    mh = ym.mean()
    cvt = pd.DataFrame([
        dict(metric='RMSE', unit='m', mean=f.RMSE.mean(), sd=f.RMSE.std(), pooled=pl['RMSE']),
        dict(metric='MAE', unit='m', mean=f.MAE.mean(), sd=f.MAE.std(), pooled=pl['MAE']),
        dict(metric='Bias (pred - obs)', unit='m', mean=f.BIAS.mean(), sd=f.BIAS.std(), pooled=pl['BIAS']),
        dict(metric='R2', unit='-', mean=f.R2.mean(), sd=f.R2.std(), pooled=pl['R2']),
        dict(metric='Underestimation rate (pred < obs)', unit='%', mean=100 * f.UNDER.mean(),
             sd=100 * f.UNDER.std(), pooled=100 * pl['UNDER']),
        dict(metric='Relative RMSE (RMSE / mean training height)', unit='%',
             mean=100 * f.RMSE.mean() / mh, sd=100 * f.RMSE.std() / mh, pooled=100 * pl['RMSE'] / mh)])
    cvt.to_csv(os.path.join(tab, 'rf_cv_metricas.csv'), index=False, float_format='%.4f')
    pd.DataFrame({'fold': fid, 'observed_m': ym, 'predicted_oof_m': om}).to_csv(
        os.path.join(tab, 'rf_cv_predicoes_oof.csv'), index=False, float_format='%.3f')
    pd.DataFrame({'variable': FEATURES, 'importance_cv_mean': np.mean(imps, 0),
                  'importance_cv_sd': np.std(imps, 0, ddof=1)}).sort_values(
        'importance_cv_mean', ascending=False).to_csv(os.path.join(tab, 'rf_importancia_cv.csv'),
                                                      index=False, float_format='%.5f')
    final = joblib.load(MODEL_PATH)
    pd.DataFrame({'variable': FEATURES, 'importance': final.feature_importances_}).sort_values(
        'importance', ascending=False).to_csv(os.path.join(tab, 'rf_importancia.csv'), index=False, float_format='%.5f')
    print(cvt.round(3).to_string(index=False))


# ----------------------------------------------------------------- utils
def read_aligned(path, transform, shape):
    with rasterio.open(path) as src:
        col_off = round((transform.c - src.transform.c) / src.transform.a)
        row_off = round((transform.f - src.transform.f) / src.transform.e)
        win = Window(col_off, row_off, shape[1], shape[0])
        return src.read(1, window=win, boundless=True, fill_value=NODATA)


def write(path, arr, profile):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    p = {k: v for k, v in profile.items() if k not in ('blockxsize', 'blockysize', 'tiled', 'interleave')}
    p.update(blockxsize=256, blockysize=256, driver='GTiff', count=1, dtype='float32', nodata=NODATA, compress='deflate', predictor=3, tiled=True)
    with rasterio.open(path, 'w', **p) as dst:
        dst.write(arr.astype(np.float32), 1)


def cube_ids():
    ids = []
    for p in sorted(glob.glob(os.path.join(CUBE_DIR, 'cubo_*.tif'))):
        m = CUBE_RE.match(os.path.basename(p))
        if m:
            ids.append(int(m.group(1)))
    if not ids:
        raise FileNotFoundError(f'Nenhum cubo em {CUBE_DIR}')
    return ids


def _chunk(trees, X):
    s = np.zeros(X.shape[0])
    s2 = np.zeros(X.shape[0])
    for t in trees:
        p = t.predict(X, check_input=False)
        s += p
        s2 += p * p
    return s, s2


def tree_stats(model, X, n_jobs):
    chunks = [model.estimators_[i::n_jobs] for i in range(n_jobs)]
    res = joblib.Parallel(n_jobs=n_jobs, require='sharedmem')(joblib.delayed(_chunk)(c, X) for c in chunks)
    n = len(model.estimators_)
    mean = sum(r[0] for r in res) / n
    var = np.clip(sum(r[1] for r in res) / n - mean ** 2, 0, None)
    return mean, np.sqrt(var)


# ----------------------------------------------------------------- predict
def predict(limit=None):
    model = joblib.load(MODEL_PATH)
    train = pd.read_csv(TRAIN_PATH)
    mins = train[FEATURES].min().values.astype(np.float64)
    maxs = train[FEATURES].max().values.astype(np.float64)
    band_idx = [CUBE_BANDS.index(f) + 1 for f in FEATURES]
    n_jobs = joblib.effective_n_jobs(-1)
    ids = cube_ids()[:limit] if limit else cube_ids()
    t0 = time.time()
    with joblib.parallel_backend('threading', n_jobs=n_jobs):
        for i, cid in enumerate(ids):
            out_ayc = os.path.join(DIRS['ayc'], f'ayc_cubo{cid}.tif')
            if os.path.exists(out_ayc):
                continue
            with rasterio.open(os.path.join(CUBE_DIR, f'cubo_{cid}.tif')) as src:
                profile, shape, transform = src.profile, src.shape, src.transform
                elig = read_aligned(os.path.join(V3_UNC, f'incerteza_total_pot_cubo{cid}.tif'), transform, shape) != NODATA
                plant = read_aligned(os.path.join(V3_PLANT, f'potencial_cubo{cid}.tif'), transform, shape) != NODATA
                keep = elig | plant
                ayc = np.full(shape, NODATA, np.float32)
                urf = np.full(shape, NODATA, np.float32)
                ext = np.full(shape, NODATA, np.float32)
                for r0 in range(0, shape[0], ROW_BLOCK):
                    r1 = min(r0 + ROW_BLOCK, shape[0])
                    k = keep[r0:r1]
                    if not k.any():
                        continue
                    blk = src.read(band_idx, window=Window(0, r0, shape[1], r1 - r0))
                    X = blk.transpose(1, 2, 0)[k].astype(np.float32)
                    mean, sd = tree_stats(model, X, n_jobs)
                    Xd = X.astype(np.float64)
                    pct = ((Xd < mins) | (Xd > maxs)).mean(axis=1) * 100
                    for arr, v in ((ayc, mean / Y_SCALE), (urf, sd / Y_SCALE), (ext, pct)):
                        sub = arr[r0:r1]
                        sub[k] = v
            # AYC so no elegivel (base da incerteza espacial, como na v3) + plantio
            write(out_ayc.replace('.tif', '_tmp.tif'), ayc, profile)
            write(os.path.join(DIRS['unc_rf'], f'unc_rf_cubo{cid}.tif'), urf, profile)
            write(os.path.join(DIRS['ext'], f'ext_cubo{cid}.tif'), ext, profile)
            os.replace(out_ayc.replace('.tif', '_tmp.tif'), out_ayc)
            el = time.time() - t0
            print(f'{i + 1}/{len(ids)} cubo {cid}: {keep.sum():,} px ({el / 60:.1f} min)', flush=True)


# ----------------------------------------------------------------- spatial + total
def _bounds_index(ids):
    idx = {}
    for cid in ids:
        with rasterio.open(os.path.join(DIRS['ayc'], f'ayc_cubo{cid}.tif')) as s:
            idx[cid] = s.bounds
    return idx


def _elig_ayc(cid, transform, shape):
    """AYC do cubo restrita ao elegivel da v3, numa janela arbitraria."""
    a = read_aligned(os.path.join(DIRS['ayc'], f'ayc_cubo{cid}.tif'), transform, shape)
    e = read_aligned(os.path.join(V3_UNC, f'incerteza_total_pot_cubo{cid}.tif'), transform, shape)
    a[e == NODATA] = NODATA
    return a


def spatial():
    from rasterio.transform import Affine
    ids = cube_ids()
    bidx = _bounds_index(ids)
    t0 = time.time()
    for i, cid in enumerate(ids):
        out_tot = os.path.join(DIRS['unc_total'], f'unc_total_cubo{cid}.tif')
        if os.path.exists(out_tot):
            continue
        with rasterio.open(os.path.join(DIRS['ayc'], f'ayc_cubo{cid}.tif')) as s:
            profile, shape, tr = s.profile, s.shape, s.transform
        ptr = Affine(tr.a, tr.b, tr.c - RADIUS * tr.a, tr.d, tr.e, tr.f - RADIUS * tr.e)
        pshape = (shape[0] + 2 * RADIUS, shape[1] + 2 * RADIUS)
        L, T = ptr.c, ptr.f
        R, B = L + pshape[1] * tr.a, T + pshape[0] * tr.e
        padded = np.full(pshape, NODATA, np.float32)
        # mosaico: o proprio cubo e os vizinhos que tocam a janela com borda
        order = [cid] + [o for o in ids if o != cid]
        for o in order:
            b = bidx[o]
            if b.left >= R or b.right <= L or b.bottom >= T or b.top <= B:
                continue
            a = _elig_ayc(o, ptr, pshape)
            fill = (padded == NODATA) & (a != NODATA)
            padded[fill] = a[fill]
        valid = padded != NODATA
        data = np.where(valid, padded, 0).astype(np.float64)
        n = uniform_filter(valid.astype(np.float64), WINDOW, mode='constant') * WINDOW ** 2
        sx = uniform_filter(data, WINDOW, mode='constant') * WINDOW ** 2
        sx2 = uniform_filter(data ** 2, WINDOW, mode='constant') * WINDOW ** 2
        ns = np.where(n > 0, n, 1)
        sd = np.sqrt(np.clip(sx2 / ns - (sx / ns) ** 2, 0, None))
        sd = np.where(n >= WINDOW ** 2 * 0.5, sd, np.nan)[RADIUS:-RADIUS, RADIUS:-RADIUS]
        ayc_el = padded[RADIUS:-RADIUS, RADIUS:-RADIUS]
        ok = (ayc_el != NODATA) & ~np.isnan(sd)
        usp = np.full(shape, NODATA, np.float32)
        usp[ok] = sd[ok]
        with rasterio.open(os.path.join(DIRS['unc_rf'], f'unc_rf_cubo{cid}.tif')) as s:
            urf = s.read(1)
        ok &= (urf != NODATA) & (ayc_el != 0)
        tot = np.full(shape, NODATA, np.float32)
        tot[ok] = np.sqrt(urf[ok].astype(np.float64) ** 2 + usp[ok].astype(np.float64) ** 2)
        write(os.path.join(DIRS['unc_spatial'], f'unc_spatial_cubo{cid}.tif'), usp, profile)
        write(out_tot, tot, profile)
        print(f'{i + 1}/{len(ids)} cubo {cid} ({(time.time() - t0) / 60:.1f} min)', flush=True)


# ----------------------------------------------------------------- summary
def summary():
    import geopandas as gpd
    from rasterio.features import rasterize
    n_cov = len(FEATURES)
    states = gpd.read_file(STATES_SHP).to_crs('EPSG:4326')
    states['SIGLA_UF'] = states['SIGLA_UF'].str.strip()
    states = states[states['SIGLA_UF'].isin(STATES)].reset_index(drop=True)
    codes = {s: i + 1 for i, s in enumerate(STATES)}
    shapes = [(g, codes[s]) for g, s in zip(states.geometry, states['SIGLA_UF'])]
    minx, miny, maxx, maxy = states.total_bounds
    ncol, nrow = int(np.ceil((maxx - minx) / COARSE)), int(np.ceil((maxy - miny) / COARSE))
    keys = ('ayc_eligible', 'ayc_plantation', 'unc_eligible', 'ext_eligible',
            'v3_ayc_eligible', 'v3_unc_eligible', 'diff_eligible')
    grids = {k: (np.zeros(nrow * ncol), np.zeros(nrow * ncol)) for k in keys}

    def acc0():
        return dict(n=0, area=0.0, s=0.0, s2=0.0, nu=0, su=0.0, su2=0.0, ext=np.zeros(n_cov + 1, np.int64),
                    d=0.0, d2=0.0, ad=0.0, gt2=0, gt5=0, vs=0.0, vu=0.0, vext=0)
    acc = {(m, s): acc0() for m in ('eligible', 'plantation') for s in STATES + ['ALL']}

    ids = cube_ids()
    t0 = time.time()
    for i, cid in enumerate(ids):
        with rasterio.open(os.path.join(DIRS['ayc'], f'ayc_cubo{cid}.tif')) as s:
            ayc, tr, shape = s.read(1), s.transform, s.shape
        rd = lambda p: read_aligned(p, tr, shape)
        unc = rd(os.path.join(DIRS['unc_total'], f'unc_total_cubo{cid}.tif'))
        ext = rd(os.path.join(DIRS['ext'], f'ext_cubo{cid}.tif'))
        v3_ayc = rd(os.path.join(V3_POT, f'potencial_cubo{cid}.tif'))
        v3_unc = rd(os.path.join(V3_UNC, f'incerteza_total_pot_cubo{cid}.tif'))
        v3_plant = rd(os.path.join(V3_PLANT, f'potencial_cubo{cid}.tif'))
        v3_ext = rd(os.path.join(V3_EXT, f'extrapolacao_pot_cubo{cid}.tif'))
        n_out = np.rint(np.where(ext == NODATA, 0, ext) / 100 * n_cov).astype(np.int64)
        st = rasterize(shapes, out_shape=shape, transform=tr, fill=0, dtype='uint8')
        masks = {'eligible': unc != NODATA, 'plantation': (v3_plant != NODATA) & (ayc != NODATA)}
        rows, cols = np.indices(shape)
        x = tr.c + (cols + 0.5) * tr.a
        y = tr.f + (rows + 0.5) * tr.e
        gi = ((maxy - y) // COARSE).astype(np.int64) * ncol + ((x - minx) // COARSE).astype(np.int64)
        area = (abs(tr.a) * 111319.49) * (abs(tr.e) * 111319.49) * np.cos(np.radians(y)) / 1e4
        inside = (x >= minx) & (x < minx + ncol * COARSE) & (y <= maxy) & (y > maxy - nrow * COARSE)
        diff = ayc.astype(np.float64) - v3_ayc
        for mname, m in masks.items():
            m = m & (st > 0)
            for s in STATES:
                ms = m & (st == codes[s])
                if not ms.any():
                    continue
                for key in (s, 'ALL'):
                    a = acc[(mname, key)]
                    v = ayc[ms].astype(np.float64)
                    a['n'] += v.size
                    a['area'] += float(area[ms].sum())
                    a['s'] += v.sum(); a['s2'] += (v ** 2).sum()
                    u = unc[ms]; u = u[u != NODATA].astype(np.float64)
                    a['nu'] += u.size; a['su'] += u.sum(); a['su2'] += (u ** 2).sum()
                    a['ext'] += np.bincount(n_out[ms], minlength=n_cov + 1)[:n_cov + 1]
                    dd = diff[ms]
                    a['d'] += dd.sum(); a['d2'] += (dd ** 2).sum(); a['ad'] += np.abs(dd).sum()
                    a['gt2'] += int((np.abs(dd) > 2).sum()); a['gt5'] += int((np.abs(dd) > 5).sum())
                    a['vs'] += float(v3_ayc[ms].astype(np.float64).sum())
                    vu = v3_unc[ms]; a['vu'] += float(vu[vu != NODATA].astype(np.float64).sum())
                    a['vext'] += int((v3_ext[ms] > 0).sum())

        def add(key, m, vals):
            mk = m & inside
            idx = gi[mk]
            grids[key][0][:] += np.bincount(idx, weights=vals[mk], minlength=nrow * ncol)
            grids[key][1][:] += np.bincount(idx, minlength=nrow * ncol)
        e = masks['eligible']
        add('ayc_eligible', e, ayc)
        add('ayc_plantation', masks['plantation'], ayc)
        add('unc_eligible', e, unc)
        add('ext_eligible', e, ext)
        add('v3_ayc_eligible', e, v3_ayc)
        add('v3_unc_eligible', e & (v3_unc != NODATA), v3_unc)
        add('diff_eligible', e, diff)
        if (i + 1) % 25 == 0:
            print(f'{i + 1}/{len(ids)} ({(time.time() - t0) / 60:.1f} min)', flush=True)

    rows = []
    for (mname, s), a in acc.items():
        if not a['n']:
            continue
        mean = a['s'] / a['n']; mu = a['su'] / a['nu']
        dm = a['d'] / a['n']
        rows.append(dict(
            mask=mname, state=s, n_pixels=a['n'], area_Mha=a['area'] / 1e6,
            ayc_mean_m=mean, ayc_sd_m=np.sqrt(max(a['s2'] / a['n'] - mean ** 2, 0)),
            unc_mean_m=mu, unc_sd_m=np.sqrt(max(a['su2'] / a['nu'] - mu ** 2, 0)), unc_rel_pct=100 * mu / mean,
            pct_pixels_extrapolating=100 * a['ext'][1:].sum() / a['ext'].sum(),
            pct_pixels_ge2_cov=100 * a['ext'][2:].sum() / a['ext'].sum(),
            v3_ayc_mean_m=a['vs'] / a['n'], v3_unc_mean_m=a['vu'] / a['n'],
            v3_pct_pixels_extrapolating=100 * a['vext'] / a['n'],
            diff_mean_m=dm, diff_sd_m=np.sqrt(max(a['d2'] / a['n'] - dm ** 2, 0)), diff_mae_m=a['ad'] / a['n'],
            pct_absdiff_gt2m=100 * a['gt2'] / a['n'], pct_absdiff_gt5m=100 * a['gt5'] / a['n']))
    os.makedirs(os.path.join(OUT, 'tabelas'), exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'tabelas', 'ayc_estados_cenario_b.csv'), index=False, float_format='%.4f')
    print(df.round(2).to_string())
    out = {}
    for k, (s, n) in grids.items():
        with np.errstate(invalid='ignore', divide='ignore'):
            out[k] = np.where(n > 0, s / n, np.nan).reshape(nrow, ncol).astype(np.float32)
    out['bounds'] = np.array([minx, maxy - nrow * COARSE, minx + ncol * COARSE, maxy])
    np.savez_compressed(os.path.join(OUT, 'mosaicos_reduzidos_cenario_b.npz'), **out)
    print(f'concluido em {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else 'all'
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    if step in ('fit', 'all'):
        fit()
    if step in ('cv', 'all'):
        cv()
    if step in ('predict', 'all'):
        predict(lim)
    if step in ('spatial', 'all'):
        spatial()
    if step in ('summary', 'all'):
        summary()
