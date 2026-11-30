# PyBLP Year Supply

**Local demand markets. Common national prices.**

A research extension of [PyBLP 1.3.0](https://github.com/jeffgortmaker/pyblp) for settings where households make choices in many local markets, while firms set one price per product across a larger pricing region. For example, estimate demand in municipality-year markets and solve firms' supply conditions at the country-year level.

The extension is maintained by **Mirlind Mustafa**. Original PyBLP is by **Jeff Gortmaker and Christopher Conlon**. This is an independent fork, not an official PyBLP release.

## When to use it

Use this package when the geographic unit of demand differs from the unit at which firms choose prices. Population-weighted local shares and price derivatives are aggregated before the markup equation is solved. Products may be absent from some municipalities.

A large number of municipalities does not create one pricing variable per municipality: each pricing-group solve has dimension equal to the number of distinct products in that group. Local demand still has to be evaluated in every market. More products, agents, nonlinear parameters, or counterfactual iterations can be costly.

This package implements a different supply model from municipality-by-municipality pricing. It is **not** a combined build of `pyblp_fast` and the pricing-group extension.

## Install

Use a dedicated environment. Both this fork and official PyBLP import as `pyblp`; do not install competing forks in the same environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install "pyblp-year-supply[examples] @ git+https://github.com/mmecon/pyblp_year_supply.git"
```

From a downloaded checkout, use `python -m pip install '.[examples]'` instead. The distribution is `pyblp-year-supply`, while the Python import remains `pyblp`.

## Specify the pricing geography

For an existing PyBLP product table, add these columns before constructing `pyblp.Problem`:

```python
import pyblp
pyblp.options.digits = 3

# These columns describe your own data.
product_data["market_ids"] = product_data["municipality_year"]
product_data["pricing_ids"] = product_data["country_year"]
product_data["product_ids"] = product_data["model_id"]
product_data["market_sizes"] = product_data["population"]
product_data["clustering_ids"] = product_data["model_country_year"]

problem = pyblp.Problem(formulations, product_data,
                       agent_formulation, agent_data)
results = problem.solve(..., se_type="clustered")
costs = results.compute_costs()
merger_prices = results.compute_prices(firm_ids=merger_firm_ids)
```

- `pricing_ids`: one pricing group per demand market; e.g. country-year.
- `product_ids`: required; its first column matches the same product across markets and must be unique within each market.
- `market_sizes`: positive, finite, constant within each demand market. Omit for equal market weights.
- Prices and firm ownership should be common for each product within a pricing group. Warnings identify inconsistent inputs.
- Supply moments remain product-market observations. Repeated product-group shocks make appropriate clustering essential; at least product-group clustering is recommended for that sampling structure.

Without `pricing_ids`, the normal market-by-market code path is used. Supported grouped operations include joint demand/supply GMM, simulation, costs, markups, profits, approximate prices, equilibrium prices, and profit Hessians.

## Reproducible example and checks

After installing the package and example dependencies, run from a checkout:

```sh
python examples/national_pricing.py
python tests/release_smoke.py
python tests/smoke_equivalence.py
python tests/check_parallel.py
```

The release smoke test uses synthetic data and assertions for national prices, recovery of marginal costs at the known parameters, analytical versus numerical gradients, an independently differentiated national profit, and a merger counterfactual. No private dataset is required.

## Does it scale to many municipalities?

Fresh local checks on 29 November 2026 used Python 3.12.13, NumPy 2.5.0, SciPy 1.18.0, and one BLAS thread:

| Municipalities | Products in the pricing group | Agents per market | Timed GMM evaluation |
|---:|---:|---:|---:|
| 20 | 12 | 30 | 0.150 s |
| 100 | 12 | 30 | 0.663 s |
| 500 | 12 | 30 | 3.179 s |
| 1,000 | 12 | 30 | 6.322 s |
| 100 | 60 | 100 | 1.858 s |
| 500 | 60 | 100 | 9.717 s |

Each timing includes a one-step GMM objective, analytical gradient, and clustered covariance calculations at fixed parameters. It is **not** a complete estimation time. The first four are medians of three warmed runs; the fifth uses two warmed runs and the last is one warmed run. Availability is approximately 90%, so some products are missing from individual markets. Comparisons across the two designs are not controlled speed comparisons. A single pricing group gives too few independent clusters for full-rank clustered moment covariance in these performance fixtures; warnings were recorded, and the fixtures do not validate inference.

The national-pricing correctness check recovered true costs with maximum absolute error `5.4e-12`, reproduced observed prices within `8.9e-16`, and produced zero within-product/group dispersion after a merger. The scaled independent national profit derivative was `3.6e-10`. These are tests of the supplied synthetic specifications, not universal numerical guarantees.

Raw, scoped evidence is in [benchmarks/municipality-scaling.json](benchmarks/municipality-scaling.json), [benchmarks/larger-product-scaling.json](benchmarks/larger-product-scaling.json), and [benchmarks/equivalence-parallel.json](benchmarks/equivalence-parallel.json).

## Current limits

- Grouped supply does not implement passthrough, supply-side bootstrap, or supply-side optimal instruments; these calls explicitly reject unsupported use.
- Grouped equilibrium prices use a zeta contraction. Use fixed-point methods such as `simple` or `squarem`; methods requiring an analytical iteration Jacobian are unsupported.
- Constant national marginal costs and common pricing require an appropriate economic specification. Common observed prices alone do not establish these assumptions.
- Supply moments still weight product-group shocks through their repeated local rows. Clustering and instrument choices remain the researcher's responsibility.
- This extension is independently tested; it does not automatically incorporate the separate `pyblp_fast` optimization paths or Bayesian extensions.

The supplied longer development notes and historical Monte Carlo results are retained in [docs/development-notes.md](docs/development-notes.md), with their scope clearly separated from current release checks.

## License and citation

MIT, retaining upstream PyBLP copyright and attribution. See [LICENSE.txt](LICENSE.txt), [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt), [NOTICE.md](NOTICE.md), and [CITATION.cff](CITATION.cff). Cite the extension and the relevant original PyBLP methods.
