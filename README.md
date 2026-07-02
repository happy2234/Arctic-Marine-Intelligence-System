# Arctic Marine Intelligence System (AMIS)

> **A scientific software platform for analyzing and forecasting climate-driven changes in Arctic marine ecosystems.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Hugging%20Face%20Spaces-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces)
[![Status](https://img.shields.io/badge/Status-Phase%201%20%E2%80%94%20Foundation-blue)](docs/CHANGELOG.md)

---

## Research Mission

Arctic marine ecosystems are undergoing rapid, measurable transformation driven by climate change. Sea surface temperatures are rising at twice the global average rate north of 60°N. Sea ice extent has declined precipitously over the past four decades. These changes directly restructure the distribution, abundance, and phenology of commercially and ecologically significant fish populations.

**AMIS exists to give researchers a reproducible, well-documented, extensible platform for:**

- Exploring multi-decade climate observations (SST, sea ice, bathymetry)
- Quantifying long-term warming and ice-loss trends
- Mapping fisheries survey observations against environmental gradients
- Forecasting species distribution shifts under changing conditions
- Interpreting model predictions with explainable AI methods
- Exporting publication-quality figures and processed datasets

This platform is designed to meet the software quality standards of research institutions such as NOAA, NASA JPL, and academic oceanography laboratories.

---

## Primary Research Question

> *How does climate change alter Arctic marine ecosystems, and can machine learning forecast future changes in fish distribution using environmental observations?*

---

## Data Sources

| Dataset | Provider | Variables | Access |
|---|---|---|---|
| OISST v2.1 | NOAA | Sea Surface Temperature | ERDDAP / OPeNDAP |
| Bottom Trawl Survey | NOAA AFSC | Species catch, CPUE, depth | FOSS API |
| Sea Ice Index | NSIDC | Ice extent, concentration | FTP / HTTPS |
| Global Ocean SST | Copernicus Marine | SST, SST anomaly | CMEMS API |
| ERA5 (future) | ECMWF / Copernicus | Atmospheric forcing | CDS API |

---

## Architecture

```
Arctic-Marine-Intelligence-System/
│
├── app/                        # Gradio web application
│   ├── app.py                  # Entry point
│   ├── pages/                  # One module per dashboard tab
│   └── components/             # Reusable UI components
│
├── src/                        # Scientific Python library
│   ├── data/                   # Data loaders and registry
│   ├── preprocessing/          # Cleaning, normalization, resampling
│   ├── features/               # Feature engineering
│   ├── climate/                # SST and sea ice analysis
│   ├── fisheries/              # Survey data processing
│   ├── models/                 # ML model implementations
│   ├── explainability/         # SHAP-based model interpretation
│   ├── visualization/          # Chart and map factories
│   ├── forecasting/            # Forecast pipeline orchestration
│   └── utils/                  # Config, logging, geo utilities
│
├── config/                     # YAML configuration files
├── data/                       # Raw, processed, and external data
├── models/                     # Trained model artifacts
├── outputs/                    # Generated figures and datasets
├── notebooks/                  # Exploratory analysis notebooks
├── tests/                      # Unit and integration tests
└── docs/                       # Documentation
```

---

## Installation

### Prerequisites

- Python 3.10 or later
- `pip` or `conda`
- (Optional) GDAL system libraries for full GeoPandas support

### Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<org>/Arctic-Marine-Intelligence-System.git
cd Arctic-Marine-Intelligence-System

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the dashboard
python app/app.py
```

The dashboard will be available at `http://localhost:7860`.

### GeoPandas / GDAL (Linux/macOS)

```bash
sudo apt-get install -y libgdal-dev libproj-dev   # Ubuntu/Debian
# or
brew install gdal proj                              # macOS
pip install gdal==$(gdal-config --version) geopandas
```

---

## Dashboard Overview

| Tab | Description |
|---|---|
| **Research Overview** | Platform mission, dataset status, quick start guide |
| **Climate Explorer** | SST maps, temperature trends, sea ice timeline |
| **Fisheries Survey** | Species distribution maps, AFSC survey explorer |
| **Species Forecast** | ML-driven distribution forecasts with uncertainty |
| **Model Explainability** | SHAP global and local feature importance |
| **Export** | Publication figures, processed dataset downloads |

---

## Machine Learning Pipeline

```
Raw Observations
    │
    ▼
Preprocessing (cleaning, normalization, spatial join)
    │
    ▼
Feature Engineering (SST anomaly, ice index, lag features)
    │
    ▼
Model Training (Random Forest / XGBoost)
    │
    ▼
Evaluation (RMSE, R², ROC-AUC)
    │
    ▼
SHAP Explanation (global + local feature importance)
    │
    ▼
Forecast Map + Confidence Intervals
```

---

## Development

```bash
# Run tests
pytest tests/ -v

# Format code
black src/ app/ tests/
ruff check src/ app/ tests/

# Type checking
mypy src/
```

---

## Roadmap

| Phase | Status | Description |
|---|---|---|
| **Phase 1** | ✅ Complete | Project structure, Gradio skeleton, configuration |
| **Phase 2** | 🔜 Planned | NOAA OISST and AFSC data ingestion, preprocessing |
| **Phase 3** | 🔜 Planned | Climate analysis modules, SST/ice trend visualization |
| **Phase 4** | 🔜 Planned | ML training pipeline, Random Forest + XGBoost |
| **Phase 5** | 🔜 Planned | SHAP explainability, forecast maps |
| **Phase 6** | 🔜 Planned | Hugging Face Spaces deployment, documentation |

---

## Contributing

Contributions are welcome. Please read [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) before submitting a pull request.

---

## Citation

If you use AMIS in published research, please cite:

```bibtex
@software{amis2024,
  title   = {Arctic Marine Intelligence System (AMIS)},
  year    = {2024},
  url     = {https://github.com/<org>/Arctic-Marine-Intelligence-System},
  license = {Apache-2.0}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
