"""Check estimation with national pricing (pricing_ids = years) against the standard municipality-level supply side.

a. At the true parameters, the pricing-group markup equation recovers the true marginal costs exactly, whereas the
   standard market-by-market markup equation does not.
b. The analytic gradient of the GMM objective (pricing-group supply side) matches a finite-difference gradient.
c. Joint demand + supply estimation from perturbed starting values recovers the true parameters with pricing groups,
   but is biased with the standard (misspecified) market-level supply side.
d. Counterfactuals: equilibrium prices at estimated parameters reproduce observed prices, and simulated merger prices
   remain national.
"""

import time

import numpy as np

from national_pricing_dgp import TRUE, PRODUCT_FORMULATIONS, AGENT_FORMULATION, simulate, add_instruments
import pyblp
pyblp.options.digits = 3

pyblp.options.verbose = False
pyblp.options.collinear_atol = pyblp.options.collinear_rtol = 0

simulation, sim_results, product_data, agent_data = simulate(seed=0)
data = add_instruments({k: sim_results.product_data[k] for k in sim_results.product_data.dtype.names}, agent_data)
data['clustering_ids'] = product_data['clustering_ids']
true_costs = sim_results.costs

# the same data with and without pricing groups
data_standard = {k: v for k, v in data.items() if k not in {'pricing_ids', 'market_sizes'}}
problems = {
    'pricing groups (years)': pyblp.Problem(PRODUCT_FORMULATIONS, data, AGENT_FORMULATION, agent_data),
    'standard (municipality-year)': pyblp.Problem(PRODUCT_FORMULATIONS, data_standard, AGENT_FORMULATION, agent_data),
}
print(problems['pricing groups (years)'])

true_kwargs = dict(sigma=TRUE['sigma'], pi=TRUE['pi'], beta=[None, None, TRUE['beta'][2]])

# a. costs at the true parameters
print("\na. Marginal costs implied by the markup equation at the true parameters")
for name, problem in problems.items():
    results = problem.solve(**true_kwargs, method='1s', optimization=pyblp.Optimization('return'))
    costs = results.compute_costs()
    print(f"   {name:<30} max |c_hat - c_true| = {np.abs(costs - true_costs).max():.2e}, "
          f"mean |c_hat - c_true| = {np.abs(costs - true_costs).mean():.2e}")

# b. analytic vs. finite-difference gradient away from the truth
print("\nb. Gradient check (pricing groups) at perturbed parameters")
problem = problems['pricing groups (years)']
perturbed = dict(sigma=[[1.3, 0], [0, 0]], pi=[[0], [-1.5]], beta=[None, None, -1.3])
for method in ['1s']:
    analytic = problem.solve(**perturbed, method=method, optimization=pyblp.Optimization('return'))
    numerical = problem.solve(**perturbed, method=method, optimization=pyblp.Optimization('return'),
                              finite_differences=True)
    print(f"   analytic gradient:          {analytic.gradient.flatten()}")
    print(f"   finite-difference gradient: {numerical.gradient.flatten()}")
    print(f"   max relative difference:    "
          f"{np.max(np.abs(analytic.gradient - numerical.gradient) / (1e-8 + np.abs(numerical.gradient))):.2e}")

# c. estimation
print("\nc. Two-step GMM estimation from perturbed starting values (clustered by product-year)")
optimization = pyblp.Optimization('l-bfgs-b', {'gtol': 1e-8})
estimates = {}
for name, problem in problems.items():
    start = time.time()
    results = problem.solve(
        sigma=[[1.3, 0], [0, 0]], pi=[[0], [-1.5]], beta=[None, None, -1.3],
        sigma_bounds=([[0.01, 0], [0, 0]], [[5, 0], [0, 0]]), pi_bounds=([[0], [-10]], [[0], [0]]),
        optimization=optimization, se_type='clustered',
    )
    estimates[name] = results
    print(f"   {name} ({time.time() - start:.0f}s, converged={results.converged})")
    rows = [
        ('sigma_x', TRUE['sigma'][0][0], results.sigma[0, 0], results.sigma_se[0, 0]),
        ('pi_price_x_inv_income', TRUE['pi'][1][0], results.pi[1, 0], results.pi_se[1, 0]),
    ]
    rows += [(f'beta_{l}', t, b, s) for l, t, b, s in zip(['1', 'x', 'prices'], TRUE['beta'], results.beta.flat, results.beta_se.flat)]
    rows += [(f'gamma_{l}', t, g, s) for l, t, g, s in zip(['1', 'x', 'w'], TRUE['gamma'], results.gamma.flat, results.gamma_se.flat)]
    for label, truth, estimate, se in rows:
        print(f"      {label:<24} true {truth:+.3f}   estimate {estimate:+.3f}   (se {se:.3f})   t-stat vs truth {(estimate - truth) / se:+.2f}")
    costs = results.compute_costs()
    markups = results.compute_markups()
    true_markups = (sim_results.product_data.prices - true_costs) / sim_results.product_data.prices
    print(f"      mean markup: true {true_markups.mean():.4f}, estimated {markups.mean():.4f}; "
          f"mean |c_hat - c_true| = {np.abs(costs - true_costs).mean():.4f}")

# d. counterfactuals with pricing groups
print("\nd. Counterfactuals (pricing groups)")
results = estimates['pricing groups (years)']
observed_prices = np.c_[data['prices']]
prices = results.compute_prices()
print(f"   max |p(estimated equilibrium) - p(observed)| = {np.abs(prices - observed_prices).max():.2e}")
merger_firm_ids = np.where(data['firm_ids'].flatten() == 1, 0, data['firm_ids'].flatten())
merger_prices = results.compute_prices(firm_ids=merger_firm_ids)
keys = np.char.add(product_data['pricing_ids'].astype(str), np.char.add('_', product_data['product_ids'].astype(str)))
dispersion = max(np.ptp(merger_prices[keys == k]) for k in np.unique(keys))
merged = np.isin(data['firm_ids'].flatten(), [0, 1])
change = (merger_prices / observed_prices - 1).flatten()
print(f"   merger of firms 0 and 1: mean price change {100 * change[merged].mean():.2f}% (merging firms), "
      f"{100 * change[~merged].mean():.2f}% (rivals)")
print(f"   max within product-year dispersion of merger prices: {dispersion:.2e}")
