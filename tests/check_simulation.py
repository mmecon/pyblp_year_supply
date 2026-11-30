"""Check that the simulated national equilibrium is correct.

1. Prices are identical across municipalities for each product-year.
2. The group-level first-order conditions reported by the simulation are ~0.
3. Independent check: numerically differentiate each firm's total national profits,
       Pi_f(p) = sum_m M_m sum_{k in f} (p_k - c_k) s_km(p),
   with respect to each of its national prices (perturbing the price in every municipality at once) using only
   share computations, and verify that the derivatives are ~0. Also verify that the *municipality-level* first-order
   conditions are NOT satisfied (i.e., this is not the standard pyBLP equilibrium).
"""

import time

import numpy as np

from national_pricing_dgp import simulate
import pyblp
pyblp.options.digits = 3

pyblp.options.verbose = False

start = time.time()
simulation, sim_results, product_data, agent_data = simulate(seed=0)
print(f"Simulated {simulation.N} product-market rows, {simulation.T} markets, {simulation.G} pricing groups "
      f"in {time.time() - start:.1f}s.")

prices = sim_results.product_data.prices.flatten()
shares = sim_results.product_data.shares.flatten()
costs = sim_results.costs.flatten()

# 1. prices are national
keys = np.char.add(product_data['pricing_ids'].astype(str), np.char.add('_', product_data['product_ids'].astype(str)))
max_dispersion = max(np.ptp(prices[keys == k]) for k in np.unique(keys))
print(f"1. Max within product-year price dispersion across municipalities: {max_dispersion:.2e}")

# 2. reported group-level FOCs
max_norm = max(max(v.values()) for v in sim_results.profit_gradient_norms.values())
print(f"2. Max group-level profit gradient norm reported by the simulation: {max_norm:.2e}")
max_eigenvalue = max(max(np.max(e) for e in v.values()) for v in sim_results.profit_hessian_eigenvalues.values())
print(f"   Max profit Hessian eigenvalue (should be negative): {max_eigenvalue:.2e}")
print(f"   Contraction converged in all groups: {bool(sim_results.fp_converged.all())}")

# 3. independent finite-difference check of national profits
sizes = product_data['market_sizes']
firm_ids = product_data['firm_ids']


def national_profits(prices_vector):
    s = sim_results.compute_shares(prices=prices_vector).flatten()
    return {f: np.sum(sizes * (prices_vector - costs) * s * (firm_ids == f)) for f in np.unique(firm_ids)}


h = 1e-6
max_derivative = 0
max_relative = 0
for y in np.unique(product_data['pricing_ids'])[:2]:
    for j in np.unique(product_data['product_ids']):
        index = (product_data['pricing_ids'] == y) & (product_data['product_ids'] == j)
        f = firm_ids[index][0]
        up, down = prices.copy(), prices.copy()
        up[index] += h
        down[index] -= h
        derivative = (national_profits(up)[f] - national_profits(down)[f]) / (2 * h)
        scale = np.sum(sizes[index] * shares[index])
        max_derivative = max(max_derivative, abs(derivative))
        max_relative = max(max_relative, abs(derivative) / scale)
print(f"3. Max |d national profit / d national price| (first 2 years): {max_derivative:.2e} "
      f"(relative to quantity: {max_relative:.2e})")

# municipality-level FOCs are not satisfied
local_violation = 0
for t in np.unique(product_data['market_ids'])[:20]:
    index = product_data['market_ids'] == t
    for f in np.unique(firm_ids[index]):
        for j in np.flatnonzero(index & (firm_ids == f)):
            up, down = prices.copy(), prices.copy()
            up[j] += h
            down[j] -= h
            local = lambda p: np.sum((p - costs) * sim_results.compute_shares(prices=p).flatten() * index * (firm_ids == f))
            local_violation = max(local_violation, abs((local(up) - local(down)) / (2 * h)) / shares[j])
print(f"   Max relative municipality-level FOC violation (first 20 markets): {local_violation:.2e} "
      f"(non-zero, as expected under national pricing)")
