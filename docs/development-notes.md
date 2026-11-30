# Supplied development record

The results below describe historical development checks, not a new validation run or a guarantee. Current release evidence is in `benchmarks/municipality-scaling.json` and `tests/release_smoke.py`. Machine-specific instructions have been generalized.

# pyBLP with pricing groups (supply side by year / country-year)

This folder contains a modified copy of [pyBLP](https://github.com/jeffgortmaker/pyblp) **1.3.0** in `pyblp/`. Demand
is still estimated market-by-market (e.g., municipality-year markets). The supply side can now be computed at a
coarser **pricing group** level (e.g., year, or country-year), where firms set one national price per product.

Example setting: car demand where a market is a municipality in a year (as in Durrmeyer's French car-market paper),
but manufacturers set national list prices. A standard market-by-market supply side would assume each municipality
gets its own optimal price, which is wrong in that setting.

To use it, put this folder first on the Python path (or `pip install -e` a package built from it):

```python
import sys; sys.path.insert(0, 'path/to/pyblp_year_supply')
import pyblp
pyblp.__version__   # '1.3.0+pricing_groups'
```

`pricing_groups.patch` is the full diff against stock pyBLP 1.3.0.

## Usage

Add two optional fields to `product_data`:

| field | meaning |
|---|---|
| `pricing_ids` | The pricing group of each market, e.g. `year` or `country + '_' + year`. Every market belongs to exactly one group. |
| `market_sizes` | Market size `M_t` (e.g., population), constant within a market. It only weights markets inside a group. If omitted, markets in a group are weighted equally. |

`product_ids` is **required** when `pricing_ids` is given. Its first column says which rows are the same product
across a group's markets (e.g., a model ID). It must be unique within each market. A product does not need to be
sold in every market of its group.

```python
product_data['market_ids']     = municipality + '_' + year      # demand markets
product_data['pricing_ids']    = year                           # supply / pricing groups
product_data['product_ids']    = model_id
product_data['market_sizes']   = municipality_population        # or number of households
product_data['clustering_ids'] = model_id + '_' + year          # recommended, see below

problem = pyblp.Problem(product_formulations, product_data, agent_formulation, agent_data)
results = problem.solve(..., se_type='clustered')
costs   = results.compute_costs()                 # one cost per product-year (repeated across municipalities)
prices  = results.compute_prices(firm_ids=merger_firm_ids)   # national merger counterfactual
```

With no `pricing_ids`, the package behaves exactly like pyBLP 1.3.0. `Simulation` also accepts `pricing_ids` and
`market_sizes`, and solves for national equilibrium prices.

## What changes

Firm `f` chooses one price `p_jg` for each of its products in group `g` to maximize total profits across the group:

```
Π_fg = Σ_{t∈g} M_t Σ_{k∈f} (p_kg − c_kg) s_kt(p_g)
```

The first-order conditions stack the market-level FOCs, weighted by market size, onto the group's product list:

```
η_g = Δ_g⁻¹ Q_g,   Δ_g = Σ_{t∈g} w_t P_t' Δ_t P_t,   Q_g = Σ_{t∈g} w_t P_t' s_t,   w_t = M_t / Σ_{t∈g} M_t
```

Here `Δ_t = O_t ⊙ (−∂s_t/∂p_t)'` is pyBLP's usual market-level matrix, and `P_t` (J_t × J_g) picks the group's
products that are available in market `t`. Marginal costs are `c_jg = p_jg − η_jg`. This replaces pyBLP's
`η_t = Δ_t⁻¹ s_t`. When every market is its own group, the two formulas are identical.

Implementation:

* `pyblp/markets/pricing_group.py` (new) holds the group-level markup equation, the analytic Jacobian of `ω` with
  respect to the nonlinear parameters, a group-level ζ-contraction for equilibrium prices, and profit
  gradients/Hessians.
* During estimation, each market sends its `Δ_t`, `s_t` and (for analytic gradients) the parameter derivatives of
  `Δ_t` to a per-group accumulator. The group's costs and Jacobian are computed once all of its markets are in. This
  also works with `pyblp.parallel`.
* `Problem`, `Simulation`, and results methods such as `compute_costs`, `compute_markups`, `compute_profits`,
  `compute_prices`, `compute_approximate_prices`, and `compute_profit_hessians` all respect pricing groups.

## Tests (`tests/`)

The DGP is in `tests/national_pricing_dgp.py`:

* 8 years × 25 municipalities = 200 markets, with 12 car models and 4 firms. Each model is available in a
  municipality with probability 0.9, giving about 2,160 rows.
* Utility has a random coefficient on `x`, and price sensitivity varies with 1/income. Income distributions differ
  by municipality, so the optimal local markup differs across municipalities.
* Costs are national (`c_jy = 1 + 0.5 x_jy + w_jy + ω_jy`), and ξ is correlated with ω.
* Firms set national prices to maximize population-weighted profits.

| script | what it checks | result |
|---|---|---|
| `smoke_equivalence.py` | `pricing_ids = market_ids` reproduces stock pyBLP: estimation (analytic and finite-difference gradients), simulation, costs, markups, merger prices | differences 0 to 1e-15 |
| `check_simulation.py` | Simulated prices are national, group FOCs hold, and an independent finite-difference check of national profits passes | price dispersion 0, FOC norm 1e-13, d Π / d p ≈ 8e-10 (relative). Municipality-level FOCs are violated by up to 85%. |
| `check_estimation.py` (a) | Costs at the true parameters | pricing groups: max error 1e-11. Standard: mean error 0.075, max 0.33 |
| `check_estimation.py` (b) | Analytic vs finite-difference objective gradient | relative difference 2e-8 |
| `check_estimation.py` (c) | Two-step GMM with clustered SEs, one sample | mean markup: true 0.186, pricing groups 0.196, standard 0.164. Cost MAE: 0.025 vs 0.071 |
| `check_estimation.py` (d) | Counterfactuals | `compute_prices()` reproduces observed prices (1e-15). A merger of firms 0 and 1 gives national prices (dispersion 0). |
| `check_parallel.py` | Same problem solved serially and under `pyblp.parallel(3)` | differences ≤ 1e-14 (objective, gradient, costs, prices, simulated prices) |
| `monte_carlo.py` | 40 replications, pricing groups vs standard supply side | below, and in `tests/monte_carlo_output.txt` |

### Monte Carlo (40 replications, two-step GMM, SEs clustered by product-year)

| parameter | true | pricing groups: bias | RMSE | 95% coverage | standard: bias | RMSE | 95% coverage |
|---|---|---|---|---|---|---|---|
| σ_x | 1.0 | −0.089 | 0.323 | 0.95 | **−0.610** | 0.694 | 0.93 |
| π (price × 1/income) | −2.0 | +0.007 | 0.047 | 0.90 | −0.006 | 0.047 | 0.85 |
| β_1 | −2.0 | +0.009 | 0.187 | 0.95 | +0.056 | 0.216 | 0.95 |
| β_x | 1.5 | +0.083 | 0.378 | 0.95 | **+0.623** | 0.684 | **0.45** |
| β_price | −1.0 | −0.026 | 0.119 | 0.95 | **−0.123** | 0.169 | **0.75** |
| γ_1 | 1.0 | −0.009 | 0.056 | 0.97 | +0.048 | 0.083 | 0.82 |
| γ_x | 0.5 | +0.015 | 0.043 | 0.93 | +0.032 | 0.052 | 0.78 |
| γ_w | 1.0 | −0.007 | 0.073 | 0.90 | −0.014 | 0.079 | 0.90 |
| mean Lerner index error | | −0.002 | 0.010 | | **−0.030** | 0.033 | |
| mean \|ĉ − c\| | | 0.019 | | | 0.085 | | |

With pricing groups, estimates are essentially unbiased and coverage is close to 95%. With 40 replications, the
simulation error on a coverage rate is about ±0.035. The standard market-by-market supply side gets the markup
equation wrong. Because demand and supply are estimated jointly, that error also biases the demand parameters: σ_x
is shrunk toward 0, β_x and the price coefficient are biased, and markups are understated by about 3 percentage
points, against a true mean of about 0.19.

Run them from `tests/`, e.g. `python check_estimation.py` or `python monte_carlo.py 40 6` (40 replications, 6
processes).

## Caveats

* **Base version.** This copy is based on pyBLP **1.3.0**, not the 1.0.0 that was installed. 1.0.0 does not run under
  NumPy 2.x. 1.0.0's `compute_eta` also leaves out a transpose of the share-price Jacobian, which 1.3.0
  adds. That only changes markups when the Jacobian is asymmetric, i.e. when a consumer's marginal utility of price
  differs across products, such as with `log(prices)` or prices interacted with product characteristics. With price
  entering linearly, including random coefficients or demographic interactions on price and nested logit, the
  Jacobian is symmetric and 1.0.0's markups are correct.
* **Supply moments are still row-level.** pyBLP forms supply moments `Z_S' ω` over all product-market rows. With
  pricing groups, each product-year's `ω` is repeated in every municipality where the product is sold. That is
  fine for consistency, but it weights products by how many municipalities carry them, and the repeated rows are
  perfectly correlated. **Cluster standard errors at least at the product-year level** (`clustering_ids`, with
  `se_type='clustered'`). Supply instruments can vary by municipality (e.g., municipality income), which helps
  identification.
* **Prices and costs should be constant within product-group.** A warning is raised if `prices` differ across
  markets for the same product in the same group. The model then uses each market's own price in `c = p − η`, so
  costs would also vary. Firm ownership should also be constant within product-group (a warning is raised).
* **Not implemented with pricing groups** (raises `NotImplementedError`): `compute_passthrough`, `bootstrap` with a
  supply side, and `compute_optimal_instruments` with a supply side. Demand-only problems are unaffected.
* **Equilibrium prices** (`Simulation`, `compute_prices`) use a group-level ζ-contraction. Iteration methods that need
  an analytic Jacobian (e.g., `'lm'`, `'hybr'`) are not supported there. The default `'simple'` and `'squarem'` work.

## Petrin (2002) replication notebook

`petrin_replication.ipynb` replicates Petrin (2002), *Quantifying the Benefits of New Products: The Case of the
Minivan*, with the pyBLP 1.3 copy in this folder. It follows the specification of pyBLP's Petrin micro moments
tutorial:
* the same formulations;
* the same 10 CEX micro moments;
* Petrin's published estimates as starting values;
* BFGS with `gtol = 1e-4` and SQUAREM with `atol = 1e-13`;
* a clustered weighting matrix and clustered SEs.

The notebook then:
1. compares the estimates with the tutorial's and the paper's;
2. recomputes the 1984 minivan compensating variation;
3. plots own-price elasticities against prices (`petrin_price_elasticities.png`).

Run it from this folder with a fresh kernel, so that `import pyblp` picks up the local copy. Estimation takes roughly
20–30 minutes.
