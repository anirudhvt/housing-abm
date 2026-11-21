# housing-abm

An agent-based model of the Atlanta, Georgia housing market to model the effects of policies intended at restricting institutional investors. Constructed in Python with Mesa. Agents include renters, first-time buyers, repeat buyers, small landlords, and institutional investors trading homes and rentals over time. The policies modeled include: 
- a waiting period before investors can bid on new listings
- a soft and a hard cap on investor ownership
- a purchase tax
- a vacancy tax
- a progressive portfolio tax

Each policy is compared against a baseline across many random seeds, on homeownership rate, rental vacancy, price appreciation, and first-time buyers' share of purchases.

Structure follows Baptista et al. (2016), Bank of England Staff Working Paper 619. Inputs are calibrated with public Atlanta data: ACS, HMDA mortgage records, Zillow home value and rent indices, Case-Shiller, Fannie Mae loan performance data, and the Survey of Consumer Finances.

The paper is in `paper/`.

## Layout

| Folder | Contents |
|---|---|
| `src/housing_abm/` | Model code: agents, markets, behavioral equations, policies |
| `config/` | Baseline parameters and one file per policy scenario |
| `scripts/` | Data pulls, calibration, experiments, and figures |
| `tests/` | Unit and regression tests |
| `docs/` | Methodology notes |
| `paper/` | Paper and figures |

## Quick start

Requires Python 3.10 or later.

```bash
git clone https://github.com/anirudhvt/housing-abm.git
cd housing-abm
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Run one policy comparison using the data files already in the repo:

```bash
python scripts/run_policy_comparison.py \
    --policy config/policy_scenarios/vacancy_tax.yaml \
    --households 600 --seeds 60 --months 120 --spinup 120 \
    --output results/vacancy_tax.csv
```

## License

GPL-3.0. See `LICENSE`.
