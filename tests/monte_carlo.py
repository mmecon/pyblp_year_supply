"""Monte Carlo: national pricing DGP estimated with (i) pricing groups = years (correct) and (ii) the standard
market-level supply side (misspecified). Reports bias, RMSE, and coverage of 95% confidence intervals.

Usage: python monte_carlo.py [replications] [processes]
"""

import multiprocessing
import sys
import time

import numpy as np

from national_pricing_dgp import TRUE, PRODUCT_FORMULATIONS, AGENT_FORMULATION, simulate, add_instruments
import pyblp
pyblp.options.digits = 3

LABELS = ['sigma_x', 'pi_price_inv_income', 'beta_1', 'beta_x', 'beta_prices', 'gamma_1', 'gamma_x', 'gamma_w']
TRUTH = np.array([
    TRUE['sigma'][0][0], TRUE['pi'][1][0], *TRUE['beta'], *TRUE['gamma']
])
MODELS = ['pricing groups', 'standard']


def replicate(seed):
    """Simulate one dataset and estimate both models."""
    pyblp.options.verbose = False
    pyblp.options.collinear_atol = pyblp.options.collinear_rtol = 0
    _, sim_results, product_data, agent_data = simulate(seed=seed)
    data = add_instruments({k: sim_results.product_data[k] for k in sim_results.product_data.dtype.names}, agent_data)
    data['clustering_ids'] = product_data['clustering_ids']
    true_costs = sim_results.costs
    prices = np.c_[data['prices']]
    true_markups = ((prices - true_costs) / prices).mean()

    output = {}
    for model in MODELS:
        model_data = data if model == 'pricing groups' else {
            k: v for k, v in data.items() if k not in {'pricing_ids', 'market_sizes'}
        }
        problem = pyblp.Problem(PRODUCT_FORMULATIONS, model_data, AGENT_FORMULATION, agent_data)
        try:
            results = problem.solve(
                sigma=[[1.3, 0], [0, 0]], pi=[[0], [-1.5]], beta=[None, None, -1.3],
                sigma_bounds=([[0.01, 0], [0, 0]], [[5, 0], [0, 0]]), pi_bounds=([[0], [-10]], [[0], [0]]),
                optimization=pyblp.Optimization('l-bfgs-b', {'gtol': 1e-8}), se_type='clustered',
            )
            estimates = np.r_[results.sigma[0, 0], results.pi[1, 0], results.beta.flat, results.gamma.flat]
            ses = np.r_[results.sigma_se[0, 0], results.pi_se[1, 0], results.beta_se.flat, results.gamma_se.flat]
            costs = results.compute_costs()
            output[model] = {
                'estimates': estimates,
                'ses': ses,
                'markup_error': ((prices - costs) / prices).mean() - true_markups,
                'cost_mae': np.abs(costs - true_costs).mean(),
                'converged': bool(results.converged),
            }
        except Exception as exception:  # keep the Monte Carlo going, but record failures
            output[model] = {'error': repr(exception)}
    return seed, output


def main():
    replications = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    start = time.time()
    with multiprocessing.Pool(processes) as pool:
        outputs = dict(pool.map(replicate, range(replications)))
    print(f"{replications} replications in {time.time() - start:.0f}s\n")

    for model in MODELS:
        good = [o[model] for o in outputs.values() if 'error' not in o[model]]
        failures = replications - len(good)
        estimates = np.array([g['estimates'] for g in good])
        ses = np.array([g['ses'] for g in good])
        bias = estimates.mean(axis=0) - TRUTH
        rmse = np.sqrt(((estimates - TRUTH) ** 2).mean(axis=0))
        coverage = (np.abs(estimates - TRUTH) <= 1.96 * ses).mean(axis=0)
        print(f"=== {model} supply side ({len(good)} successful, {failures} failed, "
              f"{sum(not g['converged'] for g in good)} not converged)")
        print(f"   {'parameter':<22}{'true':>8}{'mean est':>10}{'bias':>9}{'rmse':>9}{'95% cov':>9}")
        for label, truth, mean, b, r, c in zip(LABELS, TRUTH, estimates.mean(axis=0), bias, rmse, coverage):
            print(f"   {label:<22}{truth:>8.3f}{mean:>10.3f}{b:>9.3f}{r:>9.3f}{c:>9.2f}")
        markup_errors = np.array([g['markup_error'] for g in good])
        cost_mae = np.array([g['cost_mae'] for g in good])
        print(f"   mean markup (p - c) / p error: mean {markup_errors.mean():+.4f}, rmse {np.sqrt((markup_errors ** 2).mean()):.4f}")
        print(f"   mean |c_hat - c_true|: {cost_mae.mean():.4f}\n")


if __name__ == '__main__':
    main()
