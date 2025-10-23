import argparse
import yaml
import matplotlib.pyplot as plt
import numpy as np
from abacusnbody.hod.abacus_hod import AbacusHOD
from cosmoprimo.fiducial import DESI
from cosmoprimo import Fourier
from scipy.optimize import leastsq
from pathlib import Path
from typing import Mapping, Sequence, Optional, Dict, Tuple, List
from getdist import MCSamples
from data_object import data_object

_DEEP_HEX = [
    "#3D5A80", "#C44536","#E0A458","#2A9D8F","#B56576","#81B29A"]

def load_config(config_path):
    """
    Load and parse the YAML configuration file.

    Parameters:
        config_path (str): Path to the YAML configuration file.
    
    Returns:
        dict: Configuration data parsed from YAML.
    """
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        raise RuntimeError(f"Error loading configuration file '{config_path}': {e}")

def assign_hod(Ball,param_mapping,params):
    for tracer in param_mapping.keys():
        for param_name in param_mapping[tracer]:
            mapping_idx = param_mapping[tracer][param_name]
            Ball.tracers[tracer][param_name] = params[mapping_idx]
    
def compute_wp(Ball,nthread,out=False):
    mock_dict = Ball.run_hod(tracers=Ball.tracers, want_rsd=Ball.want_rsd, Nthread = nthread, verbose = False, write_to_disk=out)
    clustering = Ball.compute_wp(mock_dict, Ball.rpbins, Ball.pimax, Ball.pi_bin_size, Nthread = nthread)
    
    return mock_dict,clustering

def compute_all(Ball, nthread, out=False, verbose = False):
    mock_dict = Ball.run_hod(tracers=Ball.tracers, want_rsd=Ball.want_rsd, Nthread = nthread, verbose = verbose, write_to_disk=out)
    clustering = Ball.compute_multipole(mock_dict, rpbins=Ball.rpbins, pimax=Ball.pimax, sbins=Ball.rpbins[5:], nbins_mu=40, Nthread = nthread)
    
    return mock_dict,clustering

def plot_all(data_obj,tracer,clustering,idxwp=np.arange(3,21), idxxi=np.arange(8,21),text=None,out=None):

    fig, axs = plt.subplots(2,3,constrained_layout=True,sharex='col',figsize=(24,8),gridspec_kw={'height_ratios': [3, 1]})
    
    composite_key = f"{tracer}_{tracer}"
    
    rpbins=np.geomspace(0.01,100,25)
    rpbinsmid=(rpbins[1:]+rpbins[:-1])/2

    rp_wp=rpbinsmid[idxwp]
    s_xi=rpbinsmid[idxxi]
    
    ctypes=['wp','xi0','xi2']
    y0labels=[r'$r_{\rm p} w_{\rm p}$',r'$s \xi_{0}$',r'$s \xi_{2}$']
    #y1labels=[r'$\Delta w_{\rm p}/w_{\rm p}^{\rm obs}$',r'$\Delta \xi_{0}/\xi_{0}^{\rm obs}$',r'$\Delta \xi_{2}/\xi_{2}^{\rm obs}$']
    y1labels=[r'$\Delta w_{\rm p}/\sigma_{w_{\rm p}}^{\rm obs}$',r'$\Delta \xi_{0}/\sigma_{\xi_{0}}^{\rm obs}$',r'$\Delta \xi_{2}/\sigma_{\xi_{2}}^{\rm obs}$']
    xlabels=[r'$r_{\rm p}$',r'$s$',r'$s$']
    
    obs={}
    obs['wp']=data_obj.wp[composite_key]
    obs['xi0']=data_obj.xi02[composite_key][:,0]
    obs['xi2']=data_obj.xi02[composite_key][:,1]
    err_obs={}
    the={}
    errall_d=np.sqrt(np.diag(data_obj.cov[composite_key]))
    
    istart=0
    err_obs['wp']=errall_d[istart:istart+len(obs['wp'])]
    the['wp']=clustering[composite_key][istart:istart+len(obs['wp'])]
    
    istart+=len(obs['wp'])
    err_obs['xi0']=errall_d[istart:istart+len(obs['xi0'])]
    the['xi0']=clustering[composite_key][istart:istart+len(obs['xi0'])]
    
    istart+=len(obs['xi0'])
    err_obs['xi2']=errall_d[istart:istart+len(obs['xi2'])]        
    the['xi2']=clustering[composite_key][istart:istart+len(obs['xi2'])]
        
    for i,ctype in enumerate(ctypes):
        if ctype=='wp':
            x=rp_wp
        else:
            x=s_xi
        axs[0,i].errorbar(x,x*obs[ctype],yerr=x*err_obs[ctype],marker='o',ls='',color='black',label='loa-v2')
        axs[0,i].plot(x,x*the[ctype],color='black',label='Best fit')
#        axs[1,i].plot(x,(the[ctype]-obs[ctype])/obs[ctype],color='black')
#        axs[1,i].fill_between(x,(-err_obs[ctype])/obs[ctype],(err_obs[ctype])/obs[ctype],color='lightgray')
        axs[1,i].plot(x,(the[ctype]-obs[ctype])/err_obs[ctype],color='black')
        axs[1,i].fill_between(x,np.full(len(x),-1),np.full(len(x),1),color='lightgray')              
        axs[0,i].set_xscale('log')
        axs[1,i].set_xscale('log')
        axs[0,i].set_ylabel(y0labels[i],fontsize=20)
        axs[1,i].set_ylabel(y1labels[i],fontsize=20)
        axs[0,i].grid(linestyle='--')
        axs[1,i].grid(linestyle='--')        
        axs[0,i].tick_params(labelsize=20)
        axs[1,i].tick_params(labelsize=20)        
        axs[1,i].set_xlabel(xlabels[i],fontsize=20)
        axs[1,i].plot(x,np.zeros_like(x),ls='-.',color='black')    
        axs[1,i].set_ylim(-3,3)
    axs[0,0].legend(frameon=False,fontsize=20,loc=4)
    if text is not None:
        axs[0,0].annotate(text,xy=(0.05,0.85),xycoords='axes fraction',fontsize=20)
    if out is not None:
        fig.savefig(out,dpi=360,bbox_inches='tight',facecolor='white', transparent=False)
    plt.show()

def plot_hod(hodlist, logMhs=None, label=None, out=None, text=None):

    if logMhs is None:
        logMhs = np.linspace(12, 15, 201)

    try:
        colors = list(_DEEP_HEX)
    except Exception:
        prop = plt.rcParams.get("axes.prop_cycle", None)
        colors = prop.by_key()["color"] if prop and "color" in prop.by_key() else [f"C{i}" for i in range(len(hodlist))]
    if len(colors) < len(hodlist):
        k = int(np.ceil(len(hodlist) / len(colors)))
        colors = (colors * k)[:len(hodlist)]

    if label is None:
        label = [f"set {i+1}" for i in range(len(hodlist))]

    def _eval(comp):
        if callable(comp):
            y = np.asarray(comp(logMhs), float)
        else:
            y = np.asarray(comp, float)
            if y.ndim == 0:
                y = np.full_like(logMhs, float(y))
        if y.shape != logMhs.shape:
            raise ValueError(f"Component has shape {y.shape}, expected {logMhs.shape}.")
        return y

    fig, ax = plt.subplots(1,1,figsize=(8,6))

    for i, (Ncen_c, Nsat_c) in enumerate(hodlist):
        c = colors[i]
        Ncen = _eval(Ncen_c)
        Nsat = _eval(Nsat_c)
        Ntot = Ncen + Nsat

        ax.plot(logMhs, Ncen, ls="--", lw=2, color=c)
        ax.plot(logMhs, Nsat, ls="-.", lw=2, color=c)
        ax.plot(logMhs, Ntot, ls="-",  lw=2.2, color=c, label=label[i])

    ax.set_xlabel(r"$\log_{10}(M_h/M_\odot)$", fontsize=15)
    ax.set_ylabel(r"$\langle N \rangle$", fontsize=15)
    ax.grid(True, ls=":", alpha=0.35)
    ax.set_xlim(float(logMhs.min()), float(logMhs.max()))
    ax.legend(frameon=False, fontsize=15)
    ax.set_yscale("log")
    ax.set_ylim(10**-2, 10**1)
    ax.tick_params(labelsize=15)
    if text is not None:
        ax.annotate(text, xy=(0.05, 0.85), xycoords='axes fraction', fontsize=15)

    fig.tight_layout()

    if out is not None:
        fig.savefig(out, dpi=360, bbox_inches='tight', facecolor='white', transparent=False)

    return fig, ax

def plot_covmat_realizations(
    config_path: str,
    tracer: str,
    testwp: np.ndarray,
    testxi02: np.ndarray,  
    idxwp=None,
    idxxi=None,
    rpbins=None,
    label: str = "loa-v1.1-pip",
    figsize=(24, 8),
):
    if idxwp is None:
        idxwp = np.arange(3, 21)
    else:
        idxwp = np.asarray(idxwp)
    if idxxi is None:
        idxxi = np.arange(8, 21)
    else:
        idxxi = np.asarray(idxxi)

    if rpbins is None:
        rpbins = np.geomspace(0.01, 100.0, 25)
    rpbinsmid = 0.5 * (rpbins[1:] + rpbins[:-1])

    rp_wp = rpbinsmid[idxwp]
    s_xi  = rpbinsmid[idxxi]

    config_full = load_config(config_path)
    sim_params       = config_full.get("sim_params", {})
    HOD_params       = config_full.get("HOD_params", {})
    clustering_params= config_full.get("clustering_params", {})
    data_params      = config_full.get("data_params", {})
    fit_params       = config_full.get("fit_params", {})
    chain_params     = config_full.get("chain_params", {})
    nthread          = config_full.get("nthread", 32)

    data_obj = data_object(data_params, HOD_params, clustering_params)

    composite_key = f"{tracer}_{tracer}"

    obs_wp  = np.asarray(data_obj.wp[composite_key])
    obs_xi0 = np.asarray(data_obj.xi02[composite_key][:, 0])
    obs_xi2 = np.asarray(data_obj.xi02[composite_key][:, 1])

    errall_d = np.sqrt(np.diag(data_obj.cov[composite_key])).astype(float)

    n_wp_full  = len(obs_wp)
    n_xi0_full = len(obs_xi0)
    n_xi2_full = len(obs_xi2)

    err_wp_full  = errall_d[:n_wp_full]
    err_xi0_full = errall_d[n_wp_full:n_wp_full + n_xi0_full]
    err_xi2_full = errall_d[n_wp_full + n_xi0_full:]

    obs = {
        "wp":  obs_wp,
        "xi0": obs_xi0,
        "xi2": obs_xi2,
    }
    err_obs = {
        "wp":  err_wp_full,
        "xi0": err_xi0_full,
        "xi2": err_xi2_full,
    }

    Nmocks = testwp.shape[1]
    if testxi02.shape[0] % 2 != 0:
        raise ValueError("testxi02 first dimension must be 2 * N_xi_selected (stacked [xi0; xi2]).")
    Nxi_sel = testxi02.shape[0] // 2
    if Nxi_sel != len(idxxi):
        raise ValueError(
            f"Mismatch: len(idxxi)={len(idxxi)} but testxi02.shape[0]=2*{Nxi_sel}."
        )
    if testwp.shape[0] != len(idxwp):
        raise ValueError(
            f"Mismatch: len(idxwp)={len(idxwp)} but testwp.shape[0]={testwp.shape[0]}."
        )

    fig, axs = plt.subplots(1, 3, constrained_layout=True, sharex='col', figsize=figsize)

    for j in range(Nmocks):
        axs[0].plot(rp_wp, rp_wp * testwp[:, j], lw=0.8, alpha=0.8, color='lightgray')
        axs[1].plot(s_xi,  s_xi  * testxi02[:Nxi_sel, j], lw=0.8, alpha=0.8, color='lightgray')
        axs[2].plot(s_xi,  s_xi  * testxi02[Nxi_sel:, j], lw=0.8, alpha=0.8, color='lightgray')

    axs[0].errorbar(rp_wp, rp_wp * obs["wp"],  yerr=rp_wp * err_obs["wp"],
                    marker='o', ls='', color='black', label=label)
    axs[1].errorbar(s_xi,  s_xi  * obs["xi0"], yerr=s_xi  * err_obs["xi0"],
                    marker='o', ls='', color='black', label=label)
    axs[2].errorbar(s_xi,  s_xi  * obs["xi2"], yerr=s_xi  * err_obs["xi2"],
                    marker='o', ls='', color='black', label=label)

    for ax in axs:
        ax.set_xscale('log')
        ax.grid(True, which='both', alpha=0.2)

    y0labels = [r'$r_{\rm p}\, w_{\rm p}$', r'$s\,\xi_{0}$', r'$s\,\xi_{2}$']
    xlabels  = [r'$r_{\rm p}\;[h^{-1}{\rm Mpc}]$', r'$s\;[h^{-1}{\rm Mpc}]$', r'$s\;[h^{-1}{\rm Mpc}]$']
    for i in range(3):
        axs[i].set_ylabel(y0labels[i], fontsize=20)
        axs[i].set_xlabel(xlabels[i], fontsize=20)
        axs[i].tick_params(labelsize=20)
    axs[0].legend(frameon=False, loc='best', fontsize=20)

    return fig, axs

def plot_all_compare_baseline(
    data_obj,
    tracer,
    clustering_baseline,
    clustering_others,
    labels=None,
    idxwp=np.arange(3,21),
    idxxi=np.arange(8,21),
    text=None,
    out=None
):
    fig, axs = plt.subplots(
        2, 3, constrained_layout=True, sharex='col',
        figsize=(24, 8), gridspec_kw={'height_ratios': [3, 1]}
    )

    composite_key = f"{tracer}_{tracer}"

    # x-bins and midpoints
    rpbins = np.geomspace(0.01, 100, 25)
    rpbinsmid = (rpbins[1:] + rpbins[:-1]) / 2.0
    rp_wp = rpbinsmid[idxwp]
    s_xi  = rpbinsmid[idxxi]

    ctypes   = ['wp','xi0','xi2']
    y0labels = [r'$r_{\rm p} w_{\rm p}$', r'$s \,\xi_{0}$', r'$s \,\xi_{2}$']
    y1labels = [r'$w_{\rm p}/w_{\rm p}^{\rm base}$',
                r'$\xi_{0}/\xi_{0}^{\rm base}$',
                r'$\xi_{2}/\xi_{2}^{\rm base}$']
    xlabels  = [r'$r_{\rm p}$', r'$s$', r'$s$']

    # Observations (background only)
    obs_wp  = np.asarray(data_obj.wp[composite_key])
    obs_xi  = np.asarray(data_obj.xi02[composite_key])
    obs = {'wp': obs_wp, 'xi0': obs_xi[:,0], 'xi2': obs_xi[:,1]}

    # Flatten baseline/others no matter how they are passed in
    base_vec = clustering_baseline[composite_key]
    other_vecs = [m[composite_key] for m in clustering_others]

    # Slice baseline into components
    the_base, istart = {}, 0
    the_base['wp']  = base_vec[istart:istart+len(obs['wp'])];  istart += len(obs['wp'])
    the_base['xi0'] = base_vec[istart:istart+len(obs['xi0'])]; istart += len(obs['xi0'])
    the_base['xi2'] = base_vec[istart:istart+len(obs['xi2'])]

    # Slice others
    the_others = []
    for vec in other_vecs:
        d, istart = {}, 0
        d['wp']  = vec[istart:istart+len(obs['wp'])];  istart += len(obs['wp'])
        d['xi0'] = vec[istart:istart+len(obs['xi0'])]; istart += len(obs['xi0'])
        d['xi2'] = vec[istart:istart+len(obs['xi2'])]
        the_others.append(d)

    # Labels
    if labels is None:
        labels = [f"Model {i+1}" for i in range(len(the_others))]

    for i, ctype in enumerate(ctypes):
        x = rp_wp if ctype == 'wp' else s_xi

        # --- Top: absolute x*stat ---
        # Obs background as faint points
        axs[0, i].plot(x, x*obs[ctype], marker='o', ls='', ms=4, color='black', alpha=0.8)

        # Baseline in gray
        axs[0, i].plot(x, x*the_base[ctype], color='0.5', lw=2.5, label='Baseline' if i==0 else None)

        # Others in color
        for j, d in enumerate(the_others):
            axs[0, i].plot(x, x*d[ctype], lw=2.2, color=_DEEP_HEX[j % len(_DEEP_HEX)],
                           label=labels[j] if i==0 else None)

        # --- Bottom: ratio to baseline ---
        axs[1, i].axhline(1.0, ls='-.', color='0.5', lw=1.5)
        base = the_base[ctype]
        denom = np.where(base != 0.0, base, np.nan)
        for j, d in enumerate(the_others):
            axs[1, i].plot(x, d[ctype]/denom, lw=2.0, color=_DEEP_HEX[j % len(_DEEP_HEX)])

        # Cosmetics
        axs[0, i].set_xscale('log'); axs[1, i].set_xscale('log')
        axs[0, i].set_ylabel(y0labels[i], fontsize=20)
        axs[1, i].set_ylabel(y1labels[i], fontsize=20)
        axs[1, i].set_xlabel(xlabels[i], fontsize=20)
        axs[0, i].grid(ls='--', alpha=0.4); axs[1, i].grid(ls='--', alpha=0.4)
        axs[0, i].tick_params(labelsize=20); axs[1, i].tick_params(labelsize=20)

    # Ratio limits
    for i in range(3):
        axs[1, i].set_ylim(0.5, 1.5)

    if len(the_others):
        axs[0, 0].legend(frameon=False, fontsize=18, loc=0)

    if text is not None:
        axs[0, 0].annotate(text, xy=(0.05, 0.85), xycoords='axes fraction', fontsize=20)

    if out is not None:
        fig.savefig(out, dpi=360, bbox_inches='tight', facecolor='white', transparent=False)
    plt.show()

def plot_all_compare(
    data_obj,
    data_obj_v1,
    tracer,
    clustering_others,
    labels=None,
    idxwp=np.arange(3,21),
    idxxi=np.arange(8,21),
    text=None,
    out=None
):
    fig, axs = plt.subplots(
        2, 3, constrained_layout=True, sharex='col',
        figsize=(24, 8), gridspec_kw={'height_ratios': [3, 1]}
    )

    composite_key = f"{tracer}_{tracer}"

    # x-bins and midpoints
    rpbins = np.geomspace(0.01, 100, 25)
    rpbinsmid = (rpbins[1:] + rpbins[:-1]) / 2.0
    rp_wp = rpbinsmid[idxwp]
    s_xi  = rpbinsmid[idxxi]

    ctypes   = ['wp','xi0','xi2']
    y0labels = [r'$r_{\rm p} w_{\rm p}$', r'$s \,\xi_{0}$', r'$s \,\xi_{2}$']
    y1labels=[r'$\Delta w_{\rm p}/\sigma_{w_{\rm p}}^{\rm obs}$',
              r'$\Delta \xi_{0}/\sigma_{\xi_{0}}^{\rm obs}$',
              r'$\Delta \xi_{2}/\sigma_{\xi_{2}}^{\rm obs}$']
    xlabels  = [r'$r_{\rm p}$', r'$s$', r'$s$']

    # Observations (background only)
    obs_wp  = np.asarray(data_obj.wp[composite_key])
    obs_xi  = np.asarray(data_obj.xi02[composite_key])
    obs = {'wp': obs_wp, 'xi0': obs_xi[:,0], 'xi2': obs_xi[:,1]}
    
    err_obs={}
    errall_d=np.sqrt(np.diag(data_obj.cov[composite_key]))    
    istart=0
    err_obs['wp']=errall_d[istart:istart+len(obs['wp'])]    
    istart+=len(obs['wp'])
    err_obs['xi0']=errall_d[istart:istart+len(obs['xi0'])]    
    istart+=len(obs['xi0'])
    err_obs['xi2']=errall_d[istart:istart+len(obs['xi2'])] 

    obs_wp_v1  = np.asarray(data_obj_v1.wp[composite_key])
    obs_xi_v1  = np.asarray(data_obj_v1.xi02[composite_key])
    obs_v1 = {'wp': obs_wp_v1, 'xi0': obs_xi_v1[:,0], 'xi2': obs_xi_v1[:,1]}
    
    err_obs_v1={}
    errall_d_v1=np.sqrt(np.diag(data_obj_v1.cov[composite_key]))    
    istart=0
    err_obs_v1['wp']=errall_d_v1[istart:istart+len(obs['wp'])]    
    istart+=len(obs_v1['wp'])
    err_obs_v1['xi0']=errall_d_v1[istart:istart+len(obs['xi0'])]    
    istart+=len(obs_v1['xi0'])
    err_obs_v1['xi2']=errall_d_v1[istart:istart+len(obs['xi2'])] 
    
    # Flatten baseline/others no matter how they are passed in
    other_vecs = [m[composite_key] for m in clustering_others]

    # Slice others
    the_others = []
    for vec in other_vecs:
        d, istart = {}, 0
        d['wp']  = vec[istart:istart+len(obs['wp'])];  istart += len(obs['wp'])
        d['xi0'] = vec[istart:istart+len(obs['xi0'])]; istart += len(obs['xi0'])
        d['xi2'] = vec[istart:istart+len(obs['xi2'])]
        the_others.append(d)

    # Labels
    if labels is None:
        labels = [f"Model {i+1}" for i in range(len(the_others))]

    for i, ctype in enumerate(ctypes):
        x = rp_wp if ctype == 'wp' else s_xi

        # --- Top: absolute x*stat ---
        # Obs background as faint points
        axs[0, i].errorbar(x, x*obs[ctype],yerr=x*err_obs[ctype], marker='o', ls='', color='black', label='loa-v2')
        axs[0, i].errorbar(
            x, x*obs_v1[ctype],
            yerr=x*err_obs_v1[ctype],
            fmt='o',               # marker only
            ls='none',             # no connecting line
            mfc='none',            # unfilled marker
            mec='darkgray', mew=1.2,  # marker edge
            ecolor='darkgray', elinewidth=1.0,
            capsize=0,
            label='loa-v1.1'
        )
        # Others in color
        for j, d in enumerate(the_others):
            axs[0, i].plot(x, x*d[ctype], lw=2.2, color=_DEEP_HEX[j % len(_DEEP_HEX)],
                           label=labels[j] if i==0 else None)

        # --- Bottom: ratio to baseline ---
#        axs[1, i].axhline(0.0, ls='-.', color='0.5', lw=1.5)
        axs[1, i].fill_between(x,np.full(len(x),-1),np.full(len(x),1),color='lightgray')  
        for j, d in enumerate(the_others):
            axs[1, i].plot(x, (d[ctype]-obs[ctype])/err_obs[ctype], lw=2.0, color=_DEEP_HEX[j % len(_DEEP_HEX)])
#        axs[1, i].fill_between(x,-err_obs[ctype]/obs[ctype],err_obs[ctype]/obs[ctype],color='lightgray')  
#        for j, d in enumerate(the_others):
#            axs[1, i].plot(x, (d[ctype]-obs[ctype])/obs[ctype], lw=2.0, color=_DEEP_HEX[j % len(_DEEP_HEX)])
        # Cosmetics
        axs[0, i].set_xscale('log'); axs[1, i].set_xscale('log')
        axs[0, i].set_ylabel(y0labels[i], fontsize=20)
        axs[1, i].set_ylabel(y1labels[i], fontsize=20)
        axs[1, i].set_xlabel(xlabels[i], fontsize=20)
        axs[0, i].grid(ls='--', alpha=0.4); axs[1, i].grid(ls='--', alpha=0.4)
        axs[0, i].tick_params(labelsize=20); axs[1, i].tick_params(labelsize=20)

    # Ratio limits
    for i in range(3):
        axs[1, i].set_ylim(-4.5, 4.5)

    if len(the_others):
        axs[0, 0].legend(frameon=False, fontsize=18, loc=0)

    if text is not None:
        axs[0, 2].annotate(text, xy=(0.6, 0.85), xycoords='axes fraction', fontsize=20)

    if out is not None:
        fig.savefig(out, dpi=360, bbox_inches='tight', facecolor='white', transparent=False)
    plt.show()
    
def plot_all_realizations(data_obj,tracer,wpall,xi0all,xi2all,text=None,out=None):

    fig, axs = plt.subplots(2,3,constrained_layout=True,sharex='col',figsize=(24,8),gridspec_kw={'height_ratios': [3, 1]})
    
    composite_key = f"{tracer}_{tracer}"
    
    rpbins=np.geomspace(0.01,100,25)
    rpbinsmid=(rpbins[1:]+rpbins[:-1])/2
    idxwp=np.arange(3,21)
    idxxi=np.arange(8,21)
    rp_wp=rpbinsmid[idxwp]
    s_xi=rpbinsmid[idxxi]
    
    ctypes=['wp','xi0','xi2']
    y0labels=[r'$r_{\rm p} w_{\rm p}$',r'$s \xi_{0}$',r'$s \xi_{2}$']
    y1labels=[r'$\Delta w_{\rm p}/w_{\rm p}^{\rm obs}$',r'$\Delta \xi_{0}/\xi_{0}^{\rm obs}$',r'$\Delta \xi_{2}/\xi_{2}^{\rm obs}$']
    xlabels=[r'$r_{\rm p}$',r'$s$',r'$s$']
    
    obs={}
    obs['wp']=data_obj.wp[composite_key]
    obs['xi0']=data_obj.xi02[composite_key][:,0]
    obs['xi2']=data_obj.xi02[composite_key][:,1]
    err_obs={}
    the={}
    errall_d=np.sqrt(np.diag(data_obj.cov[composite_key]))
    
    istart=0
    err_obs['wp']=errall_d[istart:istart+len(obs['wp'])]
    the['wp']=wpall[:,0]
    
    istart+=len(obs['wp'])
    err_obs['xi0']=errall_d[istart:istart+len(obs['xi0'])]
    the['xi0']=xi0all[:,0]
    
    istart+=len(obs['xi0'])
    err_obs['xi2']=errall_d[istart:istart+len(obs['xi2'])]        
    the['xi2']=xi2all[:,0]
        
    for i,ctype in enumerate(ctypes):
        if ctype=='wp':
            x=rp_wp
        else:
            x=s_xi
        axs[0,i].errorbar(x,x*obs[ctype],yerr=x*err_obs[ctype],marker='o',ls='',color='black',label='loa-v1.1-pip')
        axs[0,i].plot(x,x*the[ctype],zorder=5,color='black',label='ph000 best fit')
        for j in range(24):            
            if ctype=='wp': 
                axs[0,i].plot(x,x*wpall[:,j+1],color='lightgray')
            elif ctype=='xi0':
                axs[0,i].plot(x,x*xi0all[:,j+1],color='lightgray')
            elif ctype=='xi2':
                axs[0,i].plot(x,x*xi2all[:,j+1],color='lightgray')        
        #axs[1,i].plot(x,(the[ctype]-obs[ctype])/obs[ctype],color='black')
        #axs[1,i].fill_between(x,(-err_obs[ctype])/obs[ctype],(err_obs[ctype])/obs[ctype],color='lightgray')
        axs[1,i].plot(x,(the[ctype]-obs[ctype])/err_obs[ctype],color='black')
        axs[1,i].fill_between(x,numpy.full(len(x),-1),numpy.full(len(x),1),color='lightgray')        
        
        axs[0,i].set_xscale('log')
        axs[1,i].set_xscale('log')
        axs[0,i].set_ylabel(y0labels[i],fontsize=20)
        axs[1,i].set_ylabel(y1labels[i],fontsize=20)
        axs[0,i].grid(linestyle='--')
        axs[1,i].grid(linestyle='--')        
        axs[0,i].tick_params(labelsize=20)
        axs[1,i].tick_params(labelsize=20)        
        axs[1,i].set_xlabel(xlabels[i],fontsize=20)
        axs[1,i].plot(x,np.zeros_like(x),ls='-.',color='black')    
    
    axs[0,0].legend(frameon=False,fontsize=20,loc=4)
    if text is not None:
        axs[0,0].annotate(text,xy=(0.05,0.85),xycoords='axes fraction',fontsize=20)
    if out is not None:
        fig.savefig(out,dpi=360,bbox_inches='tight',facecolor='white', transparent=False)
    plt.show()
    
def get_bias(Ball,tracer,z,nthread=64):
    composite_key = f"{tracer}_{tracer}"
    nsbins=40
    sbins=np.linspace(40.,80.,nsbins+1)
    sbinsmid=(sbins[1:]+sbins[:-1])/2
    
    mock_dict = Ball.run_hod(tracers=Ball.tracers, want_rsd=False, Nthread = nthread, verbose = False, write_to_disk=False)
    xi0_real = Ball.compute_multipole(mock_dict, rpbins=Ball.rpbins, pimax=Ball.pimax, sbins=sbins, nbins_mu=40,orders=[0], Nthread = nthread)[composite_key][len(Ball.rpbins)-1:]

    cosmo=DESI(engine='camb')
    fo = Fourier(cosmo, engine='camb')
    pk = fo.pk_interpolator()
    xi_lin = pk.to_xi()
    
    xilin=xi_lin(sbinsmid,z=z)
    biasofs=np.sqrt(xi0_real/xilin)
    def residuals(c,x):
        return x-c
    bias,flag=leastsq(residuals,2,args=(biasofs))
    return bias[0]   


def sweep_param_plot(
    ball,
    data_obj,
    tracer,
    pname,
    prange,                       # (lo, hi)
    clustering_baseline,          # dict keyed by f"{tracer}_{tracer}"
    nsteps=10,
    idxwp=np.arange(3,21),
    idxxi=np.arange(8,21),
    text=None,
    out=None,
    cmap_name="viridis"
):
    """
    Sweep ball.tracers[tracer][pname] across `prange` (nsteps values),
    compute clustering each time, and compare to a provided baseline
    clustering (dict keyed by composite_key=f"{tracer}_{tracer}").

    Expects: compute_all(ball, nthread=64, out=False) -> (_, clustering_dict)
    """
    composite_key = f"{tracer}_{tracer}"

    # x-bins and midpoints (match your plotting)
    rpbins = np.geomspace(0.01, 100, 25)
    rpbinsmid = (rpbins[1:] + rpbins[:-1]) / 2.0
    rp_wp = rpbinsmid[idxwp]
    s_xi  = rpbinsmid[idxxi]

    ctypes   = ['wp','xi0','xi2']
    y0labels = [r'$r_{\rm p} w_{\rm p}$', r'$s \,\xi_{0}$', r'$s \,\xi_{2}$']
    y1labels = [r'$w_{\rm p}/w_{\rm p}^{\rm base}$',
                r'$\xi_{0}/\xi_{0}^{\rm base}$',
                r'$\xi_{2}/\xi_{2}^{\rm base}$']
    xlabels  = [r'$r_{\rm p}$', r'$s$', r'$s$']

    # Observations (background only)
    obs_wp  = np.asarray(data_obj.wp[composite_key])
    obs_xi  = np.asarray(data_obj.xi02[composite_key])
    obs = {'wp': obs_wp, 'xi0': obs_xi[:,0], 'xi2': obs_xi[:,1]}

    # Helper: slice concatenated model vector into components matching obs lengths
    def slice_model(vec):
        d, istart = {}, 0
        d['wp']  = vec[istart:istart+len(obs['wp'])];  istart += len(obs['wp'])
        d['xi0'] = vec[istart:istart+len(obs['xi0'])]; istart += len(obs['xi0'])
        d['xi2'] = vec[istart:istart+len(obs['xi2'])]
        return d

    # Baseline from the provided dict
    base_vec = np.asarray(clustering_baseline[composite_key])
    the_base = slice_model(base_vec)

    fig, axs = plt.subplots(
        2, 3, constrained_layout=True, sharex='col',
        figsize=(24, 8), gridspec_kw={'height_ratios': [3, 1]}
    )

    # Plot obs background and baseline once
    for i, ctype in enumerate(ctypes):
        x = rp_wp if ctype == 'wp' else s_xi

        # Observations (faint background points)
        axs[0, i].plot(x, x*obs[ctype], marker='o', ls='', ms=4,
                       color='gray', alpha=0.9, zorder=1)

        # Baseline (gray)
        axs[0, i].plot(x, x*the_base[ctype],
                       color='black', lw=4, ls='--', label='Baseline', zorder=10)

        # Ratio baseline line
        axs[1, i].axhline(1.0, ls='-.', color='0.5', lw=1.5, zorder=1)

    # Prepare sweep values and color mapping
    lo, hi = prange
    vals = np.linspace(lo, hi, nsteps)
    cmap = plt.get_cmap(cmap_name)
    norm = plt.Normalize(vmin=min(lo, hi), vmax=max(lo, hi))

    # Sweep parameter and plot
    orig_val = ball.tracers[tracer][pname]
    try:
        for v in vals:
            ball.tracers[tracer][pname] = float(v)
            _, clustering = compute_all(ball, nthread=64, out=False)
            vec = np.asarray(clustering[composite_key])
            the = slice_model(vec)

            color = cmap(norm(v))
            for i, ctype in enumerate(ctypes):
                x = rp_wp if ctype == 'wp' else s_xi
                # Top row: absolute x*stat
                axs[0, i].plot(x, x*the[ctype], lw=2.0, color=color, zorder=3)
                # Bottom row: ratio to baseline
                base = the_base[ctype]
                denom = np.where(base != 0.0, base, np.nan)
                ratio = the[ctype] / denom
                axs[1, i].plot(x, ratio, lw=1.8, color=color, zorder=3)
    finally:
        # Restore original parameter value
        ball.tracers[tracer][pname] = orig_val

    # Axes cosmetics
    for i, ctype in enumerate(ctypes):
        axs[0, i].set_xscale('log'); axs[1, i].set_xscale('log')
        axs[0, i].set_ylabel(y0labels[i], fontsize=20)
        axs[1, i].set_ylabel(y1labels[i], fontsize=20)
        axs[1, i].set_xlabel(xlabels[i], fontsize=20)
        axs[0, i].grid(ls='--', alpha=0.4); axs[1, i].grid(ls='--', alpha=0.4)
        axs[0, i].tick_params(labelsize=20); axs[1, i].tick_params(labelsize=20)
        axs[1, i].set_ylim(0.5, 1.5)  # adjust as needed

    axs[0, 0].legend(frameon=False, fontsize=18, loc=4)
    if text is not None:
        axs[0, 0].annotate(text, xy=(0.05, 0.85), xycoords='axes fraction', fontsize=20)

    # Colorbar for parameter values
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs.ravel().tolist(), orientation='vertical',
                        fraction=0.03, pad=0.02)
    cbar.set_label(f"{pname}", fontsize=18)

    if out is not None:
        fig.savefig(out, dpi=360, bbox_inches='tight', facecolor='white', transparent=False)
    plt.show()


def samples_to_getdist(
    path: str,
    param_spec: Mapping[str, Sequence[float]],
    labels: Optional[Mapping[str, str]] = None,
    *,
    include_logprior: bool = False,
    ignore_rows: float = 0.0,
    drop_nonfinite: bool = True,
    name_tag: Optional[str] = None,
) -> MCSamples:

    # --- organize spec: sort params by their declared index ---
    entries: List[Tuple[str, int, float, float]] = []
    for name, triplet in param_spec.items():
        if len(triplet) != 3:
            raise ValueError(f"{name}: expected [index, lo, hi], got {triplet}")
        idx, lo, hi = int(triplet[0]), float(triplet[1]), float(triplet[2])
        entries.append((name, idx, lo, hi))

    # sanity checks on indices
    entries.sort(key=lambda x: x[1])  # by index
    indices = [idx for _, idx, _, _ in entries]
    if len(set(indices)) != len(indices):
        raise ValueError("Duplicate parameter indices in param_spec.")
    if indices and (min(indices) != 0 or max(indices) != len(indices) - 1):
        raise ValueError(f"indices must be contiguous 0..N-1, got {indices}")

    names = [name for name, _, _, _ in entries]
    ranges: Dict[str, Tuple[float, float]] = {name: (lo, hi) for name, _, lo, hi in entries}
    tex_labels = [ (labels.get(n, n) if labels else n) for n in names ]

    # --- load data ---
    arr = np.loadtxt(path, dtype=float, ndmin=2)
    n_params = len(entries)
    if arr.shape[1] != n_params + 3:
        raise ValueError(
            f"File has {arr.shape[1]} columns, expected {n_params+3} "
            f"(= {n_params} params + weight + logl + logprior)."
        )
    if drop_nonfinite:
        mask = np.isfinite(arr).all(axis=1)
        arr = arr[mask]
        if arr.size == 0:
            raise ValueError("All rows were non-finite after filtering.")

    # param columns are 0..n_params-1; explicit reorder by declared indices
    col_order = indices  # because indices are 0..N-1
    sample_params = arr[:, col_order]
    weights = arr[:, -3]
    loglikes = arr[:, -2]
    logprior = arr[:, -1]

    # optionally add logprior as a derived parameter
    if include_logprior:
        sample_params = np.column_stack([sample_params, logprior])
        names_plus = names + ["logprior"]
        labels_plus = tex_labels + [r"\ln \pi"]
    else:
        names_plus = names
        labels_plus = tex_labels

    # --- build MCSamples ---
    mcs = MCSamples(
        samples=sample_params,
        names=names_plus,
        labels=labels_plus,
        weights=weights,
        loglikes=loglikes,
        ranges=ranges,
        name_tag=(name_tag or Path(path).stem),
        settings={'smooth_scale_2D':0.3, 'smooth_scale_1D':0.3,'fine_bins_2D':1024},
    )
    mcs.updateSettings({"ignore_rows": ignore_rows})
    return mcs