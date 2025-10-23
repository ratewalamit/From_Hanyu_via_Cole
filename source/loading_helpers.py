import numpy as np
import glob, re
import warnings
from pycorr import TwoPointEstimator

def readwp(path):
    allcounts=TwoPointEstimator.load(path)
    sep, wp, cov = allcounts[::2].get_corr(mode='wp',return_sep=True)
    err=np.sqrt(np.diag(cov))
    return wp, cov, err, allcounts

def readwp_flatten(path):
    allcounts=TwoPointEstimator.load(path)
    wp = allcounts[::2].get_corr(mode='wp',return_sep=False).flatten()
    return wp

def readxi02(path):
    allcounts=TwoPointEstimator.load(path)
#    print(allcounts[::2].get_corr(mode='ells',return_sep=True))
    sep, xi, cov = allcounts[::2].get_corr(mode='poles',return_sep=True)
    err=np.sqrt(np.diag(cov))
    return xi, cov, err, allcounts

def readxi02_flatten(path):
    allcounts=TwoPointEstimator.load(path)
#    print(allcounts[::2].get_corr(mode='ells',return_sep=True))
    xi= allcounts[::2].get_corr(mode='poles',return_sep=False).flatten()
    return xi

def get_realizations(allcounts,idx,mode):
    jk=np.empty((len(idx),len(allcounts.realizations)))
    for i in allcounts.realizations:
        jk[:,i]=allcounts.realization(i)[::2].get_corr(mode=mode,return_sep=True)[1].flatten()[idx]
    return jk

def get_combined_jkcov(allcountswp,allcountsxi,idxwp,idxxi02):
    jkwp=get_realizations(allcountswp,idxwp,'wp')
    jkxi02=get_realizations(allcountsxi,idxxi02,'poles')
    jkall=np.concatenate((jkwp,jkxi02))
    return (127 * np.cov(jkall,ddof=0))

def get_combined_mockcov(allcountswp,allcountsxi,idxwp,idxxi02):
    jkwp=get_realizations(allcountswp,idxwp,'wp')
    jkxi02=get_realizations(allcountsxi,idxxi02,'poles')
    jkall=np.concatenate((jkwp,jkxi02))
    return (127 * np.cov(jkall,ddof=0))

def combined_cov_corr_from_mocks(
    tracer: str,
    redshift: float,
    idxwp,
    idxxi02,
    covdir: str = "/global/cfs/cdirs/desi/users/arocher/Y1/2PCF_for_corr/Abcaus_small_boxes/",
    ddof: int = 1,
):

    ztag = f"z{redshift:0.3f}"  # e.g. 0.500 -> 'z0.500'

    patt_common = f"allcounts_{tracer}_AbacusSummit_small_c000*.npy"
    flistwp = np.sort(glob.glob(f"{covdir}{ztag}/rppi/{patt_common}"))
    flistxi = np.sort(glob.glob(f"{covdir}{ztag}/smu/{patt_common}"))

    print('reading from '+covdir+ztag)

    if len(flistwp) == 0 or len(flistxi) == 0:
        raise FileNotFoundError(
            f"No files found for tracer={tracer}, z={ztag}. "
            f"Checked:\n  {covdir}{ztag}/rppi/{patt_common}\n  {covdir}{ztag}/smu/{patt_common}"
        )

    rx = re.compile(r"_ph(\d+)\.npy$")
    
    map_wp = {}
    for p in flistwp:
        m = rx.search(p)
        if m:
            map_wp[m.group(1)] = p
    
    map_xi = {}
    for p in flistxi:
        m = rx.search(p)
        if m:
            map_xi[m.group(1)] = p
    
    ids_wp_set = set(map_wp.keys())
    ids_xi_set = set(map_xi.keys())
    common_ids = ids_wp_set & ids_xi_set
    
    if not common_ids:
        raise ValueError("No common mock phase IDs between rppi (wp) and smu (xi).")
    
    common_ids_sorted = sorted(common_ids, key=lambda s: int(s))
    
    flistwp = [map_wp[_id] for _id in common_ids_sorted]
    flistxi = [map_xi[_id] for _id in common_ids_sorted]
    
    dropped_wp = sorted(ids_wp_set - common_ids, key=lambda s: int(s))
    dropped_xi = sorted(ids_xi_set - common_ids, key=lambda s: int(s))
    if dropped_wp or dropped_xi:
        warnings.warn(
            "Dropped non-common mocks:\n"
            f"  wp-only: {dropped_wp}\n"
            f"  xi-only: {dropped_xi}\n"
            f"Using {len(common_ids_sorted)} common mocks."
        )

    nmocks = len(flistwp)
    idxwp = np.asarray(idxwp)
    idxxi02 = np.asarray(idxxi02)

    n_wp = int(idxwp.sum()) if idxwp.dtype == bool else len(idxwp)
    n_xi = int(idxxi02.sum()) if idxxi02.dtype == bool else len(idxxi02)

    wp_stack   = np.empty((n_wp, nmocks), dtype=np.float64)
    xi02_stack = np.empty((n_xi, nmocks), dtype=np.float64)

    for j, (fn_wp, fn_xi) in enumerate(zip(flistwp, flistxi)):
        wp_full = readwp_flatten(fn_wp)
        xi_full = readxi02_flatten(fn_xi)  
        wp_stack[:, j]   = wp_full[idxwp]
        xi02_stack[:, j] = xi_full[idxxi02]

    data = np.concatenate([wp_stack, xi02_stack], axis=0)  
    cov = np.cov(data, ddof=ddof, rowvar=True)

    d = np.sqrt(np.clip(np.diag(cov), 0.0, np.inf))
    denom = np.outer(d, d)
    corr = np.divide(cov, denom, out=np.zeros_like(cov), where=denom > 0)

    return cov, corr, wp_stack, xi02_stack

def cov2corr(cov, return_std=False):
    cov = np.asanyarray(cov)
    std_ = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std_, std_)
    if return_std:
        return corr, std_
    else:
        return corr
    
def nz_comb(N,S,idx):
    return (np.sum(N[idx,-2])+np.sum(S[idx,-2]))/(np.sum(N[idx,-1])+np.sum(S[idx,-1]))


def compute_zeff(*catalog_fns, cosmo=None, zrange=None):
    import fitsio
    import numpy as np
    if cosmo is None:
        from cosmoprimo.fiducial import DESI
        cosmo = DESI()

    def read(fn):
        catalog = fitsio.read(fn)
        z = catalog['Z']
        weights = catalog['WEIGHT'] * catalog['WEIGHT_FKP']
        mask = (z >= zrange[0]) & (z < zrange[1])
        return z[mask], weights[mask]

    z1, weights1 = [np.concatenate(tmp) for tmp in zip(*[read(fn) for fn in catalog_fns])]
    zstep = 0.01
    zbins = np.arange(zrange[0], zrange[1] + zstep / 2., zstep)
    dbins = cosmo.comoving_radial_distance(zbins)
    hist1 = np.histogram(z1, weights=weights1, density=False, bins=zbins)[0]
    zhist1 = np.histogram(z1, weights=z1 * weights1, density=False, bins=zbins)[0]
    z = zhist1 / hist1
    z[np.isnan(z)] = 0.
    dv = dbins[1:]**3 - dbins[:-1]**3
    # sum(dv * density^2 * z) / sum(dv * density^2), where density = hist1 / dv
    return np.sum(hist1**2 / dv * z) / np.sum(hist1**2 / dv)