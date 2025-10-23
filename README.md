# hod-variation
HOD variation for mock challenge

## TL;DR Workflow

- **Create conda environment** → `hod_variation` (activate), enter working dir
- **Generate config file** → e.g., `configs/LRG/z0_base.yaml`
- **Prepare subsample** → subsample(s) for your sim/redshift (specified in your config file `sim_params`),

   `python -m abacusnbody.hod.prepare_sim_profiles --path2config configs/LRG/base_z0_all.yaml`

  I have subsample files ready for `z=[0.5, 0.725, 0.950, 1.175, 1.4, 1.475]` for `AbacusSummit_base_c000_ph000` at `/pscratch/sd/h/hanyuz/AbacusSummit/subsample_desidr2_profile_withAB/`
- **Generate launcher file** → e.g., `launchers/LRG_base_z0.sh
- **Submit job** → `sbatch` a Slurm launcher file e.g., `sbatch launchers/LRG_base_z0.sh`


## Build a conda environment (assuming work on nersc)
We need a [mpi4py enabled custom enviorment](https://docs.nersc.gov/development/languages/python/parallel-python/#mpi4py-in-your-custom-conda-environment)
```
module load python
conda deactivate # in case you are at (nersc-python)
conda create --prefix /path/to/your/custom/env_name  # for example /global/common/software/desi/users/username/conda_env/env_name
conda activate /path/to/your/custom/env_name
conda install pip # if pip: command not found
MPICC="cc -shared" pip install --force-reinstall --no-cache-dir --no-binary=mpi4py mpi4py
```
Then install essentials
```
conda install numpy scipy astropy numba matplotlib seaborn ipykernel
pip install camb
pip install getdist
python -m pip install git+https://github.com/cosmodesi/cosmoprimo
```
at where ever you want to put your abacusutils code (for example `/global/common/software/desi/users/username/conda_lib/env_name`), install the package in editable mode
```
git clone https://github.com/abacusorg/abacusutils.git
cd abacusutils
pip install -e .[all]
```
Pocomc sampler and CMA optimization (scripts are based on pocomc, but should be easy to modify to support other samplers)
```
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pocomc
python -m pip install cma
```
at your working dir (for example `/global/cfs/cdirs/desi/users/username/` or `~/`)
```
git clone this repo
cd hod-variation/move2abacushod/
cp -r * /path/to/your/abacusutils/abacusnbody/hod/
```
Finally, make valid for JupyterHub
```
python -m ipykernel install --user --name env_name --display-name env_name
```

## examples_main
Basic usage and extensions avaliable to baseline. 

By default, we have redshift error off (want_dv = False), but we recommand to turn it on.
### LRG
- baseline(NFW+velocity bias): `profile_code=1`, free `[logM_cut,logM1, sigma, alpha, kappa, alpha_c, alpha_s]`
- baseline+A(concentration): `profile_code=1`, free `[logM_cut,logM1, sigma, alpha, kappa, alpha_c, alpha_s, Acent, Asat]`
- baseline+B(enviorment): `profile_code=1`, free `[logM_cut,logM1, sigma, alpha, kappa, alpha_c, alpha_s, Bcent, Bsat]`
- (optional) Baryonic Corrected Model+velocity bias: `profile_code=2`, free `[logM_cut,logM1, sigma, alpha, kappa, alpha_c, alpha_s, theta_ej, logM_gas, eta_star, eta_cga]`

### ELG
- baseline: `profile_code=1`, free `["logM_cut","sigma","alpha","kappa","A_s","alpha_c","alpha_s"]`, fix `pmax=0.1, logM1=13` 
- baseline+conformity: `profile_code=1`, free `["logM_cut","logM11","sigma","alpha","kappa","A_s","alpha_c","alpha_s"]`, fix `pmax=0.1, logM1_EE=13`
- baseline+conformity+NFWEXP: `profile_code=3`, free `["logM_cut","logM1","sigma","alpha","kappa","A_s","alpha_c","alpha_s","exp_frac","exp_scale","nfw_rescale"]`, fix `pmax=0.1, logM1_EE=13`
to match Antoine's pipeline, fix alpha_c to 0

### QSO
- baseline(NFW+velocity bias): `profile_code=1`, free `[logM_cut,logM1, sigma, alpha, kappa, alpha_c, alpha_s]`
- (optional) baseline+A(concentration): `profile_code=1`, free `[logM_cut,logM1, sigma, alpha, kappa, alpha_c, alpha_s, Acent, Asat]`
- (optional) baseline+B(enviorment): `profile_code=1`, free `[logM_cut,logM1, sigma, alpha, kappa, alpha_c, alpha_s, Bcent, Bsat]`

## prep_data_v*
at `hod-variation/`, `mkdir data` then run notebook to prepare small scale clustering and jackknife covariance (v1.1: loa-v1.1-pip, v2: loa-v2-pip), measurements from Antoine.

By default, we omit first and last 3 bins for wp, first 8 and last 3 bins for xi02.

## Check prep_configs for configuration files and launchers.
submit corresponding launcher file for posterior or minimizations.

`sbatch launchers/LRG_z0_bash.sh`
