import os
import sys
import argparse
import yaml
import numpy as np

# Add the source directory to the PYTHONPATH.
current_dir = os.path.dirname(os.path.abspath(__file__))
source_dir = os.path.join(current_dir, "..", "source")
if source_dir not in sys.path:
    sys.path.insert(0, source_dir)

from abacusnbody.hod.abacus_hod import AbacusHOD
from abacusnbody.hod.utils import setup_logging
from post_helpers import *  # assumes compute_all, etc.

# Import helpers from separate module in the same directory
sys.path.insert(0, current_dir)
from io_helpers import (
    ensure_dir,
    build_param_mapping,
    assign_hod,
    get_enabled_tracers,
    find_best_opt_sample,
    save_clustering_ascii,
    write_catalogs,
)

setup_logging()

# -------------------------------
# Main
# -------------------------------

def main():
    parser = argparse.ArgumentParser(description="Populate mocks using AbacusHOD.")
    parser.add_argument('--config', type=str, required=True, help="Path to YAML configuration file")
    args = parser.parse_args()

    # Load YAML configuration
    with open(args.config, 'r') as f:
        config_full = yaml.safe_load(f)

    # Extract configuration sub-dictionaries.
    sim_params = config_full.get("sim_params", {})
    HOD_params = config_full.get("HOD_params", {})
    clustering_params = config_full.get("clustering_params", {})
    fit_params = config_full.get("fit_params", {})
    chain_params = config_full.get("chain_params", {})

    nthread = int(config_full.get("nthread", 64))

    # Optional: where to dump clustering ASCII
    out_root = sim_params.get('output_dir')
    if not out_root:
        print("[warn] sim_params.output_dir not set; clustering ASCII will not be written.")

    # Build param mapping and pick the best opt sample
    param_mapping = build_param_mapping(fit_params)

    chain_prefix = chain_params.get('chain_prefix', None)
    if not chain_prefix:
        raise KeyError("chain_params.chain_prefix must be provided in the config.")
    chain_dir = chain_params.get('output_dir', None)
    if chain_dir:
        chain_prefix = os.path.join(chain_dir, os.path.basename(chain_prefix))

    best_params, best_file, best_nll = find_best_opt_sample(chain_prefix)
    print(f"Selected best params from: {best_file} (min -loglike = {best_nll:.6f})")

    # Initialize HOD and assign best fit
    Ball = AbacusHOD(sim_params, HOD_params, clustering_params)
    assign_hod(Ball, param_mapping, best_params)

    # Compute mocks & clustering
    Ball.want_rsd=True
    _,  clustering_rsd  = compute_all(Ball, nthread)
    Ball.want_rsd=False
    mock_real, clustering_real = compute_all(Ball, nthread)

    # Write real-space catalogs to DESI path (mpytools FITS)
    write_catalogs(Ball, mock_real, fit_params)

    # Save clustering ASCII (if output_dir provided)
    tracers = get_enabled_tracers(HOD_params) or list(getattr(Ball, 'tracers', {}).keys())
    if out_root:
        for tracer in tracers:
            save_clustering_ascii(out_root, tracer, chain_params, sim_params, clustering_real, clustering_rsd)
            print(f"Saved clustering for tracer {tracer} under {os.path.join(out_root, 'clustering')}")


if __name__ == '__main__':
    main()
