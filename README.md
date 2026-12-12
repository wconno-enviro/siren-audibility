# Siren Audibility and Neighborhood Vulnerability in Detroit (SI 544 Final Project)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wconno-enviro/si544-siren-audibility/blob/main/siren_analysis.ipynb)

Connor Wright, University of Michigan School for Environment and Sustainability

Logistic regression of whether a City of Detroit census tract contains a low-audibility siren area (75 dB or below), predicted from socioeconomic vulnerability score, share of residents aged 65+, and population density.

## Run it

**In the browser (no install):** click the Open in Colab badge above, then Runtime > Run all. The notebook loads the CSVs from this repo.

**Locally:**

```
pip install -r requirements.txt
jupyter notebook siren_analysis.ipynb
```

Keep the CSVs in the same folder as the notebook. `analysis_isodet.py` is the same analysis as a plain script (run it from this folder).

## Files

| File | What it is |
|---|---|
| `siren_analysis.ipynb` | Main notebook: data cleaning, models, verification checks, all figures |
| `analysis_isodet.py` | Script version of the analysis |
| `socioeconomicensus_full.csv` | All census tracts in the ArcGIS export, with ACS demographics |
| `socioeconomicensus.csv` | Tract pieces inside low-audibility (75 dB or below) areas |
| `requirements.txt` | Python packages |
