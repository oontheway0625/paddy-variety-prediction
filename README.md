# PaddyWise Streamlit — Final Deployment Version

This is the simplified deployment-only version of the PaddyWise Random Forest
application. It intentionally excludes the model-training script to prevent it
from being selected as the Streamlit entry point.

## Streamlit deployment settings

- Repository: your GitHub repository
- Branch: `main`
- Main file path: `app.py`
- Python version: 3.11

## Required repository structure

```text
.
├── app.py
├── requirements.txt
├── paddydataset.csv
├── artifacts/
│   ├── model_metadata.json
│   └── random_forest_model.joblib
└── .streamlit/
    └── config.toml
```

Upload the contents of this folder to the GitHub repository root. Do not upload
the ZIP file itself and do not place these files inside another outer folder.

The only correct Main file path is:

```text
app.py
```
