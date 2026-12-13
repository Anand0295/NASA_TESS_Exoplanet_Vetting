# NASA TESS Exoplanet Transit Vetting

## About Dataset

This project extends the NASA Exoplanet Archive workflow from Project 5's official NASA data sources to the Transiting Exoplanet Survey Satellite (TESS) Objects of Interest (`toi`) catalog (`https://exoplanetarchive.ipac.caltech.edu/TAP/sync`). The cached dataset (`data/tess_toi_raw.csv`) holds 8,183 TESS transit detections categorized by the TESS Follow-up Observing Program Working Group (`tfopwg_disp`): Confirmed Planets (`CP`, 822), Known Planets (`KP`, 609), False Positives (`FP`, 1,322), False Alarms (`FA`, 98), and unvetted Planet Candidates / Ambiguous Candidates (`PC`, 4,828; `APC`, 494).

To prevent host-star target leakage, we group-split labeled objects (`CP`/`KP` = `1` vs `FP`/`FA` = `0`) by TESS Input Catalog star ID (`tid`) using `GroupShuffleSplit` and `GroupKFold`, and hold out `PC`/`APC` candidates exclusively for final ranking. Numerical orbital and stellar properties are scaled with `StandardScaler` alongside a `OneHotEncoder`-encoded spectral class (`star_type` derived from `st_teff`).

In `EDA.ipynb`, we benchmark classification models only — Logistic Regression (Ridge L2 and Lasso L1), Decision Tree, Random Forest, KNN, SVC, Gaussian Naive Bayes, XGBoost, and a PyTorch LSTM — plus a 10%–100% learning curve and feature importance analysis, exporting only the single best generalized pipeline to `tess_model.pkl` and candidate rankings to `cleaned_tess_toi.csv`.

## Dataset Features

- **tid:** TESS Input Catalog host star identifier (used for grouped splitting).
- **pl_orbper:** Orbital period in days.
- **pl_trandurh:** Transit duration in hours.
- **pl_trandep:** Transit depth in parts per million (ppm).
- **pl_rade:** Planet radius in Earth radii.
- **pl_eqt:** Planet equilibrium temperature in Kelvin.
- **pl_insol:** Insolation flux in Earth flux units.
- **st_teff:** Host star effective temperature in Kelvin.
- **st_rad:** Host star radius in Solar radii.
- **st_logg:** Host star surface gravity ($\log g$ in $\text{cm/s}^2$).
- **star_type:** Spectral class (`M`, `K`, `G`, `F`, `A_Hot`) derived from `st_teff` (categorical).
- **tfopwg_disp:** TESS disposition (`CP`/`KP`, `FP`/`FA`, or held-out `PC`/`APC`).

## Potential Applications

- Ranking over 5,300 unvetted TESS Planet Candidates (`PC`/`APC`) for ground-based radial velocity and spectroscopic follow-up.
- Studying how transit depth, planet radius, and stellar surface gravity distinguish real exoplanets from eclipsing binary false positives.
- Evaluating model generalization across training set fractions from 10% to 100% of host stars.

## Learning Objectives

- Prevent host-star data leakage with `GroupShuffleSplit` and `GroupKFold` on `tid`.
- Handle real astronomical missingness cleanly inside a `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) pipeline.
- Compare regularized linear classifiers, ensembles, kernel, probabilistic, and LSTM models using accuracy, confusion matrices, and classification reports.

## Dataset Characteristics

- **Source:** Official NASA Exoplanet Archive TAP Service (`https://exoplanetarchive.ipac.caltech.edu/TAP/sync`, `toi` table).
- **Records:** 8,183 TESS Objects of Interest (`2,851` labeled planets/false positives + `5,322` candidates).
- **Format:** Tabular CSV (`data/tess_toi_raw.csv` and `cleaned_tess_toi.csv`).
- **Domain:** Exoplanet transit astrophysics and TESS mission vetting.

This project pairs reproducible notebook-first training in `EDA.ipynb` with an interactive vetting dashboard in `app.py`.

## Live App

Explore the deployed interactive dashboard on Streamlit Community Cloud: https://9qhmlgeshdyjghgakrgart.streamlit.app/
