"""Assert the core national-pricing behavior on a small synthetic economy."""
import json
import numpy as np
import pyblp
pyblp.options.digits = 3
from national_pricing_dgp import TRUE, PRODUCT_FORMULATIONS, AGENT_FORMULATION, simulate, add_instruments

pyblp.options.verbose = False
pyblp.options.collinear_atol = pyblp.options.collinear_rtol = 0

def main():
    _, simulated, pd, ad = simulate(Y=2, M=6, J=8, I=30, seed=7)
    data = add_instruments({k: simulated.product_data[k] for k in simulated.product_data.dtype.names}, ad)
    data['clustering_ids'] = pd['clustering_ids']
    problem = pyblp.Problem(PRODUCT_FORMULATIONS, data, AGENT_FORMULATION, ad)
    kwargs=dict(sigma=TRUE['sigma'], pi=TRUE['pi'], beta=[None,None,TRUE['beta'][2]], method='1s',
                optimization=pyblp.Optimization('return'),se_type='clustered')
    fit=problem.solve(**kwargs)
    numeric=problem.solve(**kwargs,finite_differences=True)
    cost_error=float(np.max(np.abs(fit.compute_costs()-simulated.costs)))
    prices=np.c_[data['prices']]
    price_error=float(np.max(np.abs(fit.compute_prices()-prices)))
    scaled_gradient=float(np.max(np.abs(fit.gradient-numeric.gradient)/np.maximum(1,np.abs(numeric.gradient))))
    merger=np.where(np.asarray(data['firm_ids']).ravel()==1,0,np.asarray(data['firm_ids']).ravel())
    merger_prices=fit.compute_prices(firm_ids=merger)
    keys=list(zip(pd['pricing_ids'],pd['product_ids']))
    dispersion=max(float(np.ptp(merger_prices[np.array([key==k for key in keys])])) for k in set(keys))
    assert cost_error<1e-8,cost_error
    assert price_error<1e-8,price_error
    assert scaled_gradient<2e-5,scaled_gradient
    assert dispersion<1e-10,dispersion
    index=np.array([k==keys[0] for k in keys]); firms=np.c_[data['firm_ids']]; firm=firms[index][0,0]
    sizes=np.c_[pd['market_sizes']]; h=1e-5
    up,down=prices.copy(),prices.copy(); up[index]+=h; down[index]-=h
    def profit(p):
        return float(np.sum(sizes*(p-simulated.costs)*simulated.compute_shares(prices=p)*(firms==firm)))
    derivative=(profit(up)-profit(down))/(2*h)
    quantity=float(np.sum(sizes[index]*np.c_[data['shares']][index]))
    relative=abs(derivative)/max(1.,quantity)
    assert relative<1e-6,relative
    print(json.dumps(dict(status='passed',version=pyblp.__version__,cost_error=cost_error,
                         observed_price_error=price_error,scaled_gradient_error=scaled_gradient,
                         merger_national_dispersion=dispersion,national_profit_derivative_scaled=relative),indent=2))

if __name__=='__main__': main()
