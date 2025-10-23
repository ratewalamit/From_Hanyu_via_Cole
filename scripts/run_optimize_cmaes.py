import os
import sys

# Add the source directory to PYTHONPATH.
current_dir = os.path.dirname(os.path.abspath(__file__))
source_dir = os.path.join(current_dir, "..", "source")
if source_dir not in sys.path:
    sys.path.insert(0, source_dir)

import argparse
import yaml
import numpy as np
import cma
from mpi4py import MPI

from data_object import data_object
from pocomc_helpers import generate_pocomc_prior, set_global_objects, pocomc_loglike
from abacusnbody.hod.abacus_hod import AbacusHOD
#from abacusnbody.hod.utils import setup_logging
#setup_logging()

def main():
    parser = argparse.ArgumentParser(
        description="CMA-ES optimization (best-fit) using AbacusHOD + pocoMC log-likelihood."
    )
    parser.add_argument('--config', type=str, required=True,
                        help="Path to YAML configuration file")
    parser.add_argument('--chain',  type=str, required=False,
                        help="Path to best MCMC chains .txt file")
    parser.add_argument('--covmat', type=str, required=False,
                        help="Path to covariance matrix (.npy or .txt)")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    sim_params        = cfg["sim_params"]
    HOD_params        = cfg["HOD_params"]
    clustering_params = cfg["clustering_params"]
    data_params       = cfg["data_params"]
    fit_params        = cfg["fit_params"]
    chain_params      = cfg.get("chain_params", {})
    nthread           = cfg.get("nthread", 4)
    cma_opts          = cfg.get("cma_options", {"maxiter":120, "popsize":500})

    # Init data object & prior/param mapping
    data_obj, prior = None, None
    data_obj = data_object(data_params, HOD_params, clustering_params)
    prior, param_mapping = generate_pocomc_prior(fit_params)
    tracers = list(fit_params.keys())
    global_config = {
        "sim_params": sim_params,
        "HOD_params": HOD_params,
        "clustering_params": clustering_params,
        "param_mapping": param_mapping,
        "fit_params": fit_params,
        "tracers": tracers
    }
    set_global_objects(data_obj, global_config, nthread)

    # ——— Determine best_point ———
    if args.chain and os.path.isfile(args.chain):
        # load chain and pick the highest‐logL sample
        chains = np.loadtxt(args.chain)
        D = max(idx for m in param_mapping.values() for idx in m.values()) + 1
        best_point = chains[np.argmax(chains[:, D+1]), :D]
    else:
        # fall back to HOD_params in the config
        nfree = max(idx for m in param_mapping.values() for idx in m.values()) + 1
        best_point = np.zeros(nfree)
        for tracer, mapping in param_mapping.items():
            for pname, idx in mapping.items():
                best_point[idx] = HOD_params.get(f"{tracer}_params", {}).get(pname, 0)
        print("→ No valid --chain file; using HOD_params as initial guess")
    print("→ Initial points: ",best_point)

    # ——— Determine sigma0 ———
    if args.covmat and os.path.isfile(args.covmat):
        try:
            covmat = np.loadtxt(args.covmat)
        except:
            covmat = np.load(args.covmat)
        sigma0 = np.sqrt(np.mean(np.diag(covmat))) * 10
    else:
        sigma0 = 0.05
        print("→ No valid --covmat file; setting sigma0 = 0.1")

    print("Initial loglike:", pocomc_loglike(best_point))

    # Set up MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    # Seed CMA per rank
    np.random.seed(rank + 12345)

    # Define objective: negative log-likelihood
    def objective(x):
        return -pocomc_loglike(x)

    # Run CMA-ES
    es = cma.CMAEvolutionStrategy(best_point.tolist(), sigma0,
                                  {**cma_opts, "seed": rank + 12345})
    es.optimize(objective)
    res = es.result

    # Save & report
    best_x = np.array(res.xbest)
    best_loglike = -res.fbest
    output_dir = chain_params.get("output_dir", ".")
    prefix     = chain_params.get("chain_prefix", "bestfit")
    out_file   = os.path.join(output_dir,
                              f"{prefix}_cmaes_opt_{rank}.txt")
    combined   = np.append(best_x, best_loglike)
    header     = "Best-fit free parameters (last column: best-fit log-like)"
    np.savetxt(out_file, combined.reshape(1, -1), header=header)

    if rank == 0:
        print("CMA-ES optimization complete. Results saved:")
    print(f"  Rank {rank}: {out_file}")
    
if __name__ == "__main__":
    main()