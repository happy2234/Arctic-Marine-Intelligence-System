# notebooks/

Exploratory data analysis notebooks for AMIS research.

## Naming Convention

```
NB<number>_<author>_<short-description>.ipynb
```

Example: `NB01_smith_oisst_arctic_eda.ipynb`

## Guidelines

- Notebooks are for exploration and communication, not production code.
- Reusable logic extracted from notebooks belongs in `src/`.
- Always restart kernel and run all cells before committing.
- Use `nbconvert` to export notebooks as HTML for sharing.

## Planned Notebooks (Phase 2+)

| Notebook | Description |
|---|---|
| `NB01_oisst_eda.ipynb` | NOAA OISST Arctic SST exploration |
| `NB02_afsc_survey_eda.ipynb` | AFSC survey data exploration |
| `NB03_ice_trends.ipynb` | Sea ice extent trend analysis |
| `NB04_feature_engineering.ipynb` | Feature correlation and importance analysis |
| `NB05_model_baseline.ipynb` | Baseline Random Forest training and evaluation |
