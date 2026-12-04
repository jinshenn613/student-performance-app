# GradeScope | Student Performance Analytics

An interactive Streamlit dashboard for analysing and predicting Portuguese student performance (`G1`, `G2`, and `G3`) across Linear Regression, K-Nearest Neighbour (KNN), Support Vector Machine (SVM), and Bayes Classification (Gaussian Naive Bayes), complete with Statistical Inferential Testing, 3D Live Gauges, and a playable 3D Interactive Student Simulator.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_application.py
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (`origin/main`).
2. Open https://share.streamlit.io
3. Choose **New app** (or reboot/update the existing app linked to `jinshenn613/student-performance-app`).
4. Select `jinshenn613/student-performance-app` (`main` branch) and set **Main file path** to `streamlit_application.py`.
5. Click **Deploy**.
