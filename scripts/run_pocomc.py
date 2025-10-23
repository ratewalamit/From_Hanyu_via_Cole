# scripts/run_pocomc.py
import os
import sys

# Add the source directory to the PYTHONPATH.
current_dir = os.path.dirname(os.path.abspath(__file__))
source_dir = os.path.join(current_dir, "..", "source")
if source_dir not in sys.path:
    sys.path.insert(0, source_dir)

import numpy as np
import argparse
import yaml
import pocomc as pc  
from data_object import data_object
from pocomc_helpers import generate_pocomc_prior, set_global_objects, pocomc_loglike
from abacusnbody.hod.abacus_hod import AbacusHOD
#from abacusnbody.hod.utils import setup_logging
#`setup_logging()

def main():
    # Parse command-line arguments.
    parser = argparse.ArgumentParser(description="HOD fitting using AbacusHOD and pocoMC.")
    parser.add_argument('--config', type=str, required=True, help="Path to YAML configuration file")
    args = parser.parse_args()

    # Load YAML configuration.
    with open(args.config, 'r') as f:
        config_full = yaml.safe_load(f)

    # Extract configuration sub-dictionaries.
    sim_params = config_full.get("sim_params", {})
    HOD_params = config_full.get("HOD_params", {})
    clustering_params = config_full.get("clustering_params", {})
    data_params = config_full.get("data_params", {})
    fit_params = config_full.get("fit_params", {})
    chain_params = config_full.get("chain_params",{})
    nthread = config_full.get("nthread", 64)
    resume = config_full.get("resume", None)

    # Initialize the observed data object.
    data_obj = data_object(data_params, HOD_params, clustering_params)

    # Generate the combined pocoMC prior and parameter mapping.
    prior, param_mapping = generate_pocomc_prior(fit_params)
    
    # Define active tracers as the keys in fit_params.
    active_tracers = list(fit_params.keys())

    # Build a configuration dictionary for the log-likelihood function.
    global_config = {
        "sim_params": sim_params,
        "HOD_params": HOD_params,
        "clustering_params": clustering_params,
        "param_mapping": param_mapping,
        "fit_params": fit_params,
        "tracers": active_tracers
    }
    print(global_config)
    
    # Note: We do NOT set the heavy AbacusHOD object here.
    set_global_objects(data_obj, global_config, nthread)
    if resume is None:
        resume_state_path = None
    else:
        resume_state_path = chain_params['output_dir']+resume
    # Enter MPI mode and run the pocoMC sampler.
    with pc.parallel.MPIPool() as pool:
#        print(pocomc_loglike([12.71,13.845,0.044,0.937,1.395,0.3,0.9]))
        sampler = pc.Sampler(prior, pocomc_loglike, pool=pool, 
                             output_dir=chain_params['output_dir'],
                             output_label=chain_params['chain_prefix'])
        sampler.run(save_every=5,resume_state_path=resume_state_path,n_total=4096)
    samples, weights, logl, logp = sampler.posterior()
    np.savetxt(chain_params['output_dir']+chain_params['chain_prefix']+'_chains.txt',
               np.column_stack((samples,weights,logl,logp)),header='samples weight logl logp')
    np.savetxt(chain_params['output_dir']+chain_params['chain_prefix']+'_evidence.txt',
               sampler.evidence())
    

if __name__ == '__main__':
    main()