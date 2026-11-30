"""Run a small municipality-demand/national-pricing example from a checkout."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tests'))
import numpy as np
import pyblp
pyblp.options.digits=3
from national_pricing_dgp import TRUE, PRODUCT_FORMULATIONS, AGENT_FORMULATION, simulate, add_instruments

pyblp.options.verbose=False
pyblp.options.collinear_atol=pyblp.options.collinear_rtol=0
_, simulated, pd, agents=simulate(Y=2,M=6,J=8,I=30,seed=7)
products=add_instruments({k:simulated.product_data[k] for k in simulated.product_data.dtype.names},agents)
products['clustering_ids']=pd['clustering_ids']
problem=pyblp.Problem(PRODUCT_FORMULATIONS,products,AGENT_FORMULATION,agents)
results=problem.solve(sigma=TRUE['sigma'],pi=TRUE['pi'],beta=[None,None,TRUE['beta'][2]],
                      method='1s',optimization=pyblp.Optimization('return'),se_type='clustered')
print(f'{problem.T} local demand markets; {problem.G} national pricing groups.')
print(f'Maximum true-cost recovery error: {np.max(np.abs(results.compute_costs()-simulated.costs)):.3e}')
print('See tests/release_smoke.py for assertions and independent profit checks.')
