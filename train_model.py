from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.cluster import KMeans

from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)


def calc_mape(y_true, y_pred) -> float:
    """Mean Absolute Percentage Error (%) computed on non-zero actual G3 grades."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mask = y_t > 0
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs((y_t[mask] - y_p[mask]) / y_t[mask])) * 100.0)


def calc_directional_accuracy(y_true, y_pred, ref_mean: float) -> float:
    """Percentage of test students correctly predicted above/below the training mean."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_t >= ref_mean) == (y_p >= ref_mean)) * 100.0)


# 1. Anchor all paths to this script's folder
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "Results"
DATASET_PATH = BASE_DIR / "Dataset" / "student-por.csv"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

print("Saving models & results into:", BASE_DIR)


# 2. Load dataset
df = pd.read_csv(DATASET_PATH, sep=";")
df = df.drop_duplicates().reset_index(drop=True)

print("Dataset Shape:", df.shape)


# 3. Select features and target (exclude G1 and G2 for early prediction)
X = df.drop(columns=["G1", "G2", "G3"])
y = df["G3"]


# 4. Identify numerical and categorical features
numerical_features = X.select_dtypes(include=["number"]).columns
categorical_features = X.select_dtypes(include=["object", "string", "category"]).columns


# 5. Create preprocessing pipeline
def create_preprocessor():
    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])

    return ColumnTransformer([
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features),
    ])


# 6. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
train_mean = float(y_train.mean())


# 7. Define the three supervised regression models
models = {
    "Linear Regression": LinearRegression(),
    "K-Nearest Neighbour (KNN)": KNeighborsRegressor(
        n_neighbors=5,
        weights="distance",
    ),
    "Support Vector Machine (SVM)": SVR(
        kernel="rbf",
        C=1.0,
        epsilon=0.1,
    ),
}


# 8. Train and evaluate all 3 models on the 80/20 hold-out test set
results = []
trained_pipelines = {}

for name, regressor in models.items():
    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("regressor", regressor),
    ])

    pipeline.fit(X_train, y_train)
    trained_pipelines[name] = pipeline

    y_pred_test = np.clip(pipeline.predict(X_test), 0.0, 20.0)
    test_mae = float(mean_absolute_error(y_test, y_pred_test))
    test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_test)))
    test_r2 = float(r2_score(y_test, y_pred_test))
    test_mape = calc_mape(y_test, y_pred_test)
    test_da = calc_directional_accuracy(y_test, y_pred_test, train_mean)

    results.append({
        "Model": name,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test MAPE (%)": test_mape,
        "Directional Accuracy (%)": test_da,
        "Test R2": test_r2,
    })

    print(f"\nModel: {name}")
    print(f"  Test MAE:                 {test_mae:.3f}")
    print(f"  Test RMSE:                {test_rmse:.3f}")
    print(f"  Test MAPE (%):            {test_mape:.2f}%")
    print(f"  Directional Accuracy (%): {test_da:.1f}%")
    print(f"  Test R2 Score:            {test_r2:.3f}")


# 9. Decide best model using multi-metric average rank
#    (Lower Test MAE, Test RMSE, Test MAPE; Higher Directional Accuracy)
comparison_df = pd.DataFrame(results)
comparison_df["Average Rank"] = (
    comparison_df["Test MAE"].rank(ascending=True)
    + comparison_df["Test RMSE"].rank(ascending=True)
    + comparison_df["Test MAPE (%)"].rank(ascending=True)
    + comparison_df["Directional Accuracy (%)"].rank(ascending=False)
) / 4.0

comparison_df = comparison_df.sort_values(
    ["Average Rank", "Test MAE"]
).reset_index(drop=True)

best_row = comparison_df.iloc[0]
best_model_name = str(best_row["Model"])
best_model = trained_pipelines[best_model_name]

print("\n========== BEST MODEL (MULTI-METRIC DECISION) ==========")
print("Selected Model:          ", best_model_name)
print("Average Rank (4 Metrics):", round(float(best_row["Average Rank"]), 2))
print("Test MAE:                ", round(float(best_row["Test MAE"]), 3))
print("Test RMSE:               ", round(float(best_row["Test RMSE"]), 3))
print("Test MAPE (%):           ", f"{float(best_row['Test MAPE (%)']):.2f}%")
print("Directional Accuracy (%):", f"{float(best_row['Directional Accuracy (%)']):.1f}%")
print("Test R2 Score:           ", round(float(best_row["Test R2"]), 3))


# 10. Compare with a baseline model
baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

baseline_mae = float(mean_absolute_error(y_test, baseline_pred))
baseline_mape = calc_mape(y_test, baseline_pred)
baseline_da = calc_directional_accuracy(y_test, baseline_pred, train_mean)

print("\n========== BASELINE MODEL ==========")
print("Baseline MAE:                 ", round(baseline_mae, 3))
print("Baseline MAPE (%):            ", f"{baseline_mape:.2f}%")
print("Baseline Directional Acc. (%):", f"{baseline_da:.1f}%")


# 11. Save regression comparison and evaluation results
comparison_df.to_csv(RESULTS_DIR / "regression_comparison.csv", index=False)

pd.DataFrame([{
    "Best Model": best_model_name,
    "Average Rank": float(best_row["Average Rank"]),
    "Test MAE": float(best_row["Test MAE"]),
    "Test RMSE": float(best_row["Test RMSE"]),
    "Test MAPE (%)": float(best_row["Test MAPE (%)"]),
    "Directional Accuracy (%)": float(best_row["Directional Accuracy (%)"]),
    "Test R2": float(best_row["Test R2"]),
    "Baseline MAE": baseline_mae,
    "Baseline MAPE (%)": baseline_mape,
    "Baseline Directional Accuracy (%)": baseline_da,
}]).to_csv(RESULTS_DIR / "model_evaluation.csv", index=False)


# 12. Save the best trained regression model
joblib.dump(best_model, MODELS_DIR / "student_model.joblib")
print("\nBest regression model saved successfully!")


# 13. K-Means Clustering (student characteristics only; G3 excluded)
print("\n========== K-MEANS CLUSTERING ==========")

clustering_preprocessor = create_preprocessor()
X_cluster = clustering_preprocessor.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_cluster)
sil_score = float(silhouette_score(X_cluster, cluster_labels))

print("K-Means Silhouette Score:", round(sil_score, 3))


# 14. Add cluster labels and compute summary
cluster_results = df.copy()
cluster_results["Cluster"] = cluster_labels

cluster_summary = cluster_results.groupby("Cluster").agg(
    Student_Count=("G3", "count"),
    Average_Final_Grade=("G3", "mean"),
    Average_Absences=("absences", "mean"),
    Average_Study_Time=("studytime", "mean"),
).reset_index()

print("\nCluster Summary:")
print(cluster_summary.round(2))


# 15. Save clustering results and model
cluster_results.to_csv(RESULTS_DIR / "student_clusters.csv", index=False)
cluster_summary.to_csv(RESULTS_DIR / "clustering_summary.csv", index=False)

joblib.dump(
    {
        "preprocessor": clustering_preprocessor,
        "model": kmeans,
    },
    MODELS_DIR / "student_clustering.joblib",
)


# 16. Final summary
print("\n========== TRAINING COMPLETED ==========")
print("1. Linear Regression")
print("2. K-Nearest Neighbour (KNN)")
print("3. Support Vector Machine (SVM)")
print("4. Clustering (K-Means, k=3)")
print("\nBest Regression Model:", best_model_name)
print("Saved to:", MODELS_DIR, "and", RESULTS_DIR)