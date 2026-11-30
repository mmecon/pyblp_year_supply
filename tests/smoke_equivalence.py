"""With pricing_ids equal to market_ids, the grouped supply side must reproduce standard pyBLP exactly."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import pyblp
pyblp.options.digits = 3

pyblp.options.verbose = False
id_data = pyblp.build_id_data(T=20, J=8, F=3)
id_data = {k: id_data[k] for k in id_data.dtype.names}
id_data['product_ids'] = np.tile(np.arange(8), 20)
integration = pyblp.Integration('product', 4)
formulations = (pyblp.Formulation('1 + prices + x'), pyblp.Formulation('0 + x + prices'), pyblp.Formulation('1 + x + w'))
simulation = pyblp.Simulation(
    formulations, id_data, beta=[1, -3, 1], sigma=[[0.5, 0], [0, 0.3]], gamma=[1, 0.5, 0.5],
    integration=integration, seed=0, xi_variance=0.2, omega_variance=0.2, correlation=0.7, costs_type='log'
)
results = simulation.replace_endogenous()
problem = results.to_problem()
data = {k: results.product_data[k] for k in results.product_data.dtype.names}
data['pricing_ids'] = data['market_ids']
data['demand_instruments'], data['supply_instruments'] = results._compute_default_instruments()
problem_grouped = pyblp.Problem(formulations, data, integration=integration, costs_type='log')

for finite_differences in [False, True]:
    kwargs = dict(sigma=[[0.4, 0], [0, 0.2]], beta=[None, -2, None], method='1s', finite_differences=finite_differences,
                  optimization=pyblp.Optimization('return'))
    r0 = problem.solve(**kwargs)
    r1 = problem_grouped.solve(**kwargs)
    print(f"finite_differences={finite_differences}: |objective diff| = {abs(float(r0.objective) - float(r1.objective)):.2e}, "
          f"max |gradient diff| = {np.abs(r0.gradient - r1.gradient).max():.2e}, max |omega diff| = {np.abs(r0.omega - r1.omega).max():.2e}")

# simulation: grouped equilibrium with one market per group must equal the standard equilibrium
data_sim = dict(id_data)
data_sim['pricing_ids'] = data_sim['market_ids']
simulation_grouped = pyblp.Simulation(
    formulations, data_sim, beta=[1, -3, 1], sigma=[[0.5, 0], [0, 0.3]], gamma=[1, 0.5, 0.5],
    integration=integration, seed=0, xi_variance=0.2, omega_variance=0.2, correlation=0.7, costs_type='log'
)
results_grouped = simulation_grouped.replace_endogenous()
print(f"simulation: max |price diff| = {np.abs(results.product_data.prices - results_grouped.product_data.prices).max():.2e}, "
      f"max |share diff| = {np.abs(results.product_data.shares - results_grouped.product_data.shares).max():.2e}")

# post-estimation: costs, markups, and counterfactual prices must also match
r0 = problem.solve(sigma=[[0.5, 0], [0, 0.3]], beta=[None, -3, None], method='1s', optimization=pyblp.Optimization('return'))
r1 = problem_grouped.solve(sigma=[[0.5, 0], [0, 0.3]], beta=[None, -3, None], method='1s', optimization=pyblp.Optimization('return'))
merger = np.where(data['firm_ids'].flatten() == 2, 1, data['firm_ids'].flatten())
for name, f in [
        ('costs', lambda r: r.compute_costs()),
        ('markups', lambda r: r.compute_markups()),
        ('approximate merger prices', lambda r: r.compute_approximate_prices(firm_ids=merger)),
        ('merger prices', lambda r: r.compute_prices(firm_ids=merger)),
        ('costs in one market', lambda r: r.compute_costs(market_id=3))]:
    print(f"{name}: max |diff| = {np.abs(f(r0) - f(r1)).max():.2e}")
