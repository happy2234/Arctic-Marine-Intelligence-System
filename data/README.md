# data/

This directory stores all scientific data used by AMIS.

## Structure

```
data/
├── raw/          ← Original downloaded files; never modified after download
├── processed/    ← Cleaned, normalized datasets ready for analysis
└── external/     ← Third-party reference datasets (bathymetry, shapefiles, etc.)
```

## Rules

- **Never commit data files to git.** See `.gitignore`.
- Raw files should be downloaded once and treated as immutable.
- Document the download provenance of each dataset in `data/raw/SOURCES.md` (created during Phase 2).
- Processed files should be fully reproducible from raw files via the preprocessing pipeline.

## Storage Estimate (Phase 2+)

| Dataset | Format | Approx. Size |
|---|---|---|
| NOAA OISST (2000–2023, Arctic subset) | NetCDF | ~2 GB |
| AFSC Survey (all years) | CSV / Parquet | ~50 MB |
| NSIDC Sea Ice Index (monthly) | CSV | ~5 MB |
| ETOPO Bathymetry (Arctic) | NetCDF | ~200 MB |
