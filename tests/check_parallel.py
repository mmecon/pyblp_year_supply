"""Check that pricing groups give identical results under pyblp.parallel (estimation, counterfactuals, simulation)."""

import numpy as np
from national_pricing_dgp import TRUE, PRODUCT_FORMULATIONS, AGENT_FORMULATION, simulate, add_instruments, build_data
import pyblp
pyblp.options.digits = 3

if __name__ == '__main__':
    pyblp.options.verbose = False
    pyblp.options.collinear_atol = pyblp.options.collinear_rtol = 0
    _, sim_results, product_data, agent_data = simulate(seed=3, Y=3, M=6, I=30)
    data = add_instruments({k: sim_results.product_data[k] for k in sim_results.product_data.dtype.names}, agent_data)
    data['clustering_ids'] = product_data['clustering_ids']
    problem = pyblp.Problem(PRODUCT_FORMULATIONS, data, AGENT_FORMULATION, agent_data)
    kwargs = dict(sigma=[[1.3, 0], [0, 0]], pi=[[0], [-1.5]], beta=[None, None, -1.3], method='1s',
                  optimization=pyblp.Optimization('return'))
    serial = problem.solve(**kwargs)
    with pyblp.parallel(3):
        parallel = problem.solve(**kwargs)
        par_costs = parallel.compute_costs()
        par_prices = parallel.compute_prices()
    print('objective diff', abs(serial.objective - parallel.objective).max())
    print('gradient diff ', np.abs(serial.gradient - parallel.gradient).max())
    print('costs diff    ', np.abs(serial.compute_costs() - par_costs).max())
    print('prices diff   ', np.abs(serial.compute_prices() - par_prices).max())
    # simulation under parallel
    pd, ad = build_data(seed=3, Y=3, M=6, I=30)
    sim = pyblp.Simulation(PRODUCT_FORMULATIONS, {k: v for k, v in pd.items() if k not in {'xi', 'omega'}},
                           beta=TRUE['beta'], sigma=TRUE['sigma'], pi=TRUE['pi'], gamma=TRUE['gamma'],
                           agent_formulation=AGENT_FORMULATION, agent_data=ad, xi=pd['xi'], omega=pd['omega'])
    with pyblp.parallel(3):
        par_sim = sim.replace_endogenous()
    print('sim prices diff', np.abs(par_sim.product_data.prices - sim_results.product_data.prices).max())
