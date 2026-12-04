"""
Kalp Hastalığı Sınıflandırması - Extra Trees (Extremely Randomized Trees)

Veri seti : https://www.kaggle.com/datasets/oktayrdeki/heart-disease
Algoritma : ExtraTreesClassifier (scikit-learn)

Extra Trees, Random Forest'a benzer bir topluluk (ensemble) yöntemidir; farkı,
her düğümde bölme eşiğini en iyi değeri aramak yerine rastgele seçmesi ve
varsayılan olarak bootstrap örneklemesi kullanmamasıdır. Bu, varyansı azaltır
ve eğitimi hızlandırır.

- Model parametreleri `model_params` değişkeninde tutulur.
- Değerlendirme metrikleri (Accuracy, Precision, Recall, F1) `metrics`
  değişkeninde tutulur.
"""

from pathlib import Path
import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
TARGET = "Heart Disease Status"
DATA_PATH = Path(__file__).parent / "data" / "heart_disease.csv"


def load_data() -> pd.DataFrame:
    """Veriyi yerel klasörden okur; yoksa Kaggle'dan indirir."""
    if not DATA_PATH.exists():
        import kagglehub  # pip install kagglehub

        folder = Path(kagglehub.dataset_download("oktayrdeki/heart-disease"))
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        DATA_PATH.write_bytes((folder / "heart_disease.csv").read_bytes())
    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------------------
# 1) Veri
# ---------------------------------------------------------------------------
df = load_data()
df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = (df[TARGET] == "Yes").astype(int)  # Yes -> 1 (hasta), No -> 0

numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# ---------------------------------------------------------------------------
# 2) Model parametreleri (değişkende tutuluyor)
# ---------------------------------------------------------------------------
model_params = {
    "n_estimators": 300,          # ağaç sayısı
    "criterion": "entropy",       # bölme kalitesi ölçütü
    "max_depth": 12,              # ağaç derinliği sınırı
    "min_samples_split": 4,
    "min_samples_leaf": 2,
    "max_features": "sqrt",       # her bölmede değerlendirilecek özellik sayısı
    "bootstrap": False,           # Extra Trees varsayılanı
    "class_weight": "balanced",   # sınıf dengesizliği (%80 No / %20 Yes) için
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# 3) Ön işleme + Model
# ---------------------------------------------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", SimpleImputer(strategy="median"), numeric_cols),
        (
            "cat",
            Pipeline(
                steps=[
                    ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categorical_cols,
        ),
    ]
)

model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("classifier", ExtraTreesClassifier(**model_params)),
    ]
)

# ---------------------------------------------------------------------------
# 4) Eğitim
# ---------------------------------------------------------------------------
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------------------------------------------------------------
# 5) Metrikler (değişkende tutuluyor)
# ---------------------------------------------------------------------------
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred, zero_division=0),
    "recall": recall_score(y_test, y_pred, zero_division=0),
    "f1_score": f1_score(y_test, y_pred, zero_division=0),
}

if __name__ == "__main__":
    print("Algoritma: ExtraTreesClassifier")
    print(f"Eğitim: {len(X_train)} örnek | Test: {len(X_test)} örnek\n")

    print("Model parametreleri (model_params):")
    print(json.dumps(model_params, indent=2, ensure_ascii=False))

    print("\nMetrikler (metrics) - pozitif sınıf: Heart Disease = Yes")
    for name, value in metrics.items():
        print(f"  {name:<10}: {value:.4f}")

    print("\nKarmaşıklık matrisi [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, y_pred))

    print("\nSınıflandırma raporu:")
    print(classification_report(y_test, y_pred, target_names=["No", "Yes"], zero_division=0))

    results_path = Path(__file__).parent / "results.json"
    results_path.write_text(
        json.dumps({"algorithm": "ExtraTreesClassifier", "model_params": model_params,
                    "metrics": metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Sonuçlar kaydedildi: {results_path.name}")
