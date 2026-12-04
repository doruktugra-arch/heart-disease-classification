# Kalp Hastalığı Sınıflandırması — Extra Trees

**Veri seti:** [Kaggle – Heart Disease (oktayrdeki)](https://www.kaggle.com/datasets/oktayrdeki/heart-disease) — 10.000 kayıt, 20 özellik, hedef: `Heart Disease Status` (Yes/No)

**Algoritma:** `ExtraTreesClassifier` (Extremely Randomized Trees, scikit-learn)

Extra Trees, Random Forest gibi çok sayıda karar ağacının oylamasıyla tahmin yapar. Farkı şu: her düğümde bölme eşiğini en iyi değeri arayarak değil rastgele seçer ve varsayılan olarak bootstrap örneklemesi kullanmaz. Bu sayede varyans düşer ve eğitim hızlanır.

## Nasıl çalışır?

1. Eksik sayısal değerler medyan ile, eksik kategorik değerler `"Missing"` ile doldurulur.
2. Kategorik sütunlar One-Hot Encoding ile sayısala çevrilir.
3. Veri %80 eğitim / %20 test olarak (stratified) ayrılır.
4. Sınıf dengesizliği (%80 No, %20 Yes) için `class_weight="balanced"` kullanılır.

## Değişkenler

| Değişken | İçerik |
|---|---|
| `model_params` | Modelin tüm hiperparametreleri (dict) |
| `metrics` | `accuracy`, `precision`, `recall`, `f1_score` (dict) |

Sonuçlar çalıştırma sonunda `results.json` dosyasına da yazılır.

## Çalıştırma

```bash
pip install -r requirements.txt
python train.py
```

`data/heart_disease.csv` yoksa script veri setini `kagglehub` ile Kaggle'dan kendisi indirir.

## Sonuçlar (test seti, pozitif sınıf = Yes)

| Metrik | Değer |
|---|---|
| Accuracy | 0.7695 |
| Precision | 0.2301 |
| Recall | 0.0650 |
| F1 Score | 0.1014 |

**Not:** Bu veri setindeki özellikler hedef değişkenle neredeyse hiç ilişkili değil; büyük olasılıkla sentetik bir veri seti. Bu yüzden hangi algoritma kullanılırsa kullanılsın "Yes" sınıfı için Precision/Recall/F1 düşük çıkıyor. Accuracy'nin ~%77 olması da çoğunluk sınıfının (%80 "No") etkisinden kaynaklanıyor.
