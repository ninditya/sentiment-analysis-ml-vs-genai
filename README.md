
# Sentiment Analysis: Traditional ML vs GenAI — A Comparative Study

## Project Summary

Proyek ini membangun dan membandingkan dua pendekatan Sentiment Analysis untuk teks Bahasa Indonesia:
**Traditional Machine Learning** (Neural Network + LSTM) versus **GenAI Zero-shot Prompting** (LLM API).
Hasil analisis dikemas dalam Flask REST API lengkap dengan Swagger UI, dan diperkuat dengan analisis biaya operasional jangka panjang.

- **Tipe Proyek:** Class Assignment — Binar Academy Platinum Batch (ID: 23001033)
- **Tipe Tim:** Solo Project

---

## Why — Latar Belakang & Tujuan

Banyak perusahaan fintech dan startup saat ini mengadopsi GenAI (LLM) untuk analisis sentimen di sistem CRM mereka, dengan asumsi bahwa teknologi terbaru otomatis lebih baik. Proyek ini hadir untuk **mempertanyakan asumsi tersebut secara empiris**.

Pertanyaan utama yang dijawab:
> *"Apakah GenAI zero-shot prompting benar-benar lebih baik dari Traditional ML yang dilatih khusus pada data domain?"*

Hipotesis: Model ML yang dilatih pada data spesifik domain (teks informal Indonesia) akan lebih akurat, lebih cepat, dan lebih hemat biaya dibanding GenAI yang hanya mengandalkan zero-shot prompting.

---

## How — Proses Pengembangan

### Dataset
- **`train_preprocess.tsv.txt`** — 10.933 baris teks Twitter Bahasa Indonesia
- Label: `positive` (6.383), `negative` (3.412), `neutral` (1.138) — imbalanced
- Preprocessing: lowercase, hapus URL/angka/simbol, normalisasi kata alay, stopword removal

### Model 1 — Neural Network (TF-IDF + MLP)
- Feature extraction: **TF-IDF Vectorizer**
- Model: **MLPClassifier** dengan **GridSearchCV** (hyperparameter tuning otomatis)
- Fix sklearn 1.8 compatibility: **LabelEncoder** untuk `early_stopping=True` dengan string labels
- Oversampling kelas `neutral` agar balanced sebelum training
- Best params: `activation=relu, alpha=0.1, hidden_layer_sizes=(10,), lr=0.01`

### Model 2 — LSTM (Deep Learning)
- Architecture: `Embedding(100k, 128)` → `SpatialDropout1D(0.4)` → `Bidirectional(LSTM(64))` → `Dense(3, softmax)`
- Regularization: `dropout=0.4`, `recurrent_dropout=0.3`, `kernel_regularizer=L2(0.001)`
- Training: `EarlyStopping(patience=5, restore_best_weights=True)` + `ReduceLROnPlateau`
- Oversampling neutral class sebelum tokenisasi

### Model 3 — GenAI Zero-shot Prompting (Real API Inference)
- Real inference via **OpenRouter API** (Gemini 2.0 Flash Lite & GPT-4.1 Nano) pada 300 sample yang sama
- Tidak ada fine-tuning — murni zero-shot prompt
- Temuan utama: Zero-shot terbaik — few-shot & CoT justru menurunkan akurasi (domain mismatch)

### Flask REST API
- 6 endpoint: text/file processing untuk sensoring, LSTM, dan NN
- Dokumentasi otomatis via **Flasgger (Swagger UI)**
- Database: SQLite untuk kamus alay dan daftar kata abusive

---

## What — Hasil, Tantangan & Solusi

### Hasil Akhir

| Model | Accuracy | F1 Macro | Latency | Biaya tambahan/request |
|---|---|---|---|---|
| **LSTM (Bidirectional + L2)** | **0.9109** | **0.9067** | 0.25 ms/sample | **$0** (inference lokal) |
| NN (TF-IDF + MLP + GridSearchCV) | 0.9050 | 0.8988 | 0.0008 ms/sample | **$0** (inference lokal) |
| GenAI Zero-shot (Gemini 2.0 Flash Lite) | 0.8533 | 0.8404 | ~195 ms/sample | ~$62/tahun* |

*Asumsi 10.000 request/hari. Model terbaik: Gemini 2.0 Flash Lite ($0.075/1M input token).

**Catatan penting:** LSTM dan NN menghasilkan accuracy yang praktis setara pada test set penuh (~91%). Perbedaan utama: NN **~244.000x lebih cepat** dari GenAI API. Keunggulan LSTM ada pada pemahaman urutan kata.

**Kesimpulan:** Domain-trained ML unggul dalam akurasi (+7.7% vs GenAI zero-shot pada 300 eval set), kecepatan (~772x LSTM / ~244.000x NN vs GenAI API), dan biaya ($0 vs ~$62/tahun).

### Tantangan & Solusi

**1. Bug Kritis di Flask API**

*Masalah:* Tiga bug ditemukan di `app.py`:
- Filename model salah: `main_model_new1.h5` (tidak ada) vs `main_model_new.h5`
- `return response_data` di dalam for-loop → hanya memproses baris pertama file CSV
- Semua Swagger YAML menggunakan `get:` padahal endpoint adalah `POST`

*Solusi:* Perbaiki ketiga bug satu per satu — fix filename, pindahkan `return` ke luar loop, ubah `get:` → `post:` di 6 file YAML.

---

**2. scikit-learn 1.8 Incompatibility**

*Masalah:* `GridSearchCV` dengan `early_stopping=True` dan string labels menyebabkan `TypeError: np.isnan() not supported for string array` — bug baru di sklearn 1.8.

*Solusi:* Gunakan `LabelEncoder` untuk mengkonversi string labels ke integer sebelum GridSearchCV, lalu `inverse_transform` kembali ke string setelah prediksi.

```python
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)          # "positive" → 2
model_NN_gs.fit(X_train_tfidf, y_train_enc)
y_pred = le.inverse_transform(model_NN_gs.predict(X_test_tfidf))  # 2 → "positive"
```

---

**3. LSTM Overfitting**

*Masalah:* Train accuracy 0.99 vs Val accuracy 0.88 — model "hafal" training data tapi gagal generalisasi. Val loss naik setelah epoch 2.

*Root cause:* Dataset 13k terlalu kecil untuk kapasitas model LSTM yang besar.

*Solusi iteratif:*
| Iterasi | Perubahan | Accuracy |
|---|---|---|
| Baseline | LSTM(64), EarlyStopping(patience=2) | 0.8990 |
| +1 | patience=5, epochs=50 | 0.9018 |
| +2 | Bidirectional, SpatialDropout(0.4), restore_best_weights=True | 0.9094 |
| +3 | L2 regularization(0.001) di LSTM & Dense | **0.9089** |

Kunci: `restore_best_weights=True` memastikan model menggunakan bobot dari epoch terbaik (bukan epoch terakhir yang sudah overfit).

---

**4. Temuan Mengejutkan: Zero-shot > Few-shot pada Domain Tweet Indonesia**

*Insight:* Berlawanan dengan asumsi umum, menambah contoh (few-shot) atau chain-of-thought justru **menurunkan** akurasi. Zero-shot adalah strategi terbaik sekaligus termurah.

| Prompt Style | Accuracy (aktual) | Biaya API tambahan/tahun* |
|---|---|---|
| **Zero-shot** | **85.33%** ← terbaik | **~$62** ← termurah |
| Few-shot 3 contoh | 82.67% | ~$120 |
| Few-shot 5 contoh | 81.33% | ~$175 |
| Few-shot 10 contoh | 82.67% | ~$268 |
| Chain-of-Thought | 82.33% | ~$304 |
| **ML LSTM (lokal, di server CRM)** | **93.0%** | **$0** |

*Asumsi 10.000 request/hari, Gemini 2.0 Flash Lite ($0.075/1M input token). ML tidak menambah biaya karena berjalan di infrastruktur CRM yang sudah ada.

*Root cause domain mismatch:* Contoh few-shot menggunakan ulasan e-commerce, sedangkan test data adalah tweet informal — contoh justru membingungkan model. Zero-shot lebih generik dan lebih robust.*

---

**5. Data Leakage di LSTM_Code.ipynb Original**

*Masalah:* KFold dilakukan pada seluruh data X, termasuk `x_test` — model "melihat" test data saat training → accuracy 92% di notebook lama adalah inflated/tidak valid.

*Solusi:* Di `comparison_ML_vs_GenAI.ipynb`, test set dipisahkan sebelum training. Angka 91% di notebook baru adalah evaluasi yang jujur.

---

## Perbandingan Komprehensif (300 Sample Evaluasi)

Semua model dievaluasi pada **300 sample yang sama** dari test set untuk perbandingan yang adil.

### Akurasi & F1

| Model | Pendekatan | Accuracy | F1 Macro | F1 Weighted |
|---|---|---|---|---|
| **LSTM (Bidirectional + L2)** | Traditional ML | **0.9300** | **0.9328** | **0.9303** |
| NN (TF-IDF + MLP + GridSearchCV) | Traditional ML | 0.8967 | 0.8930 | 0.8955 |
| GenAI Zero-shot (Gemini 2.0 Flash Lite) | GenAI Prompting | 0.8533 | 0.8404 | 0.8532 |

### Kecepatan Inference

| Model | Latency | Perbandingan vs GenAI |
|---|---|---|
| NN (TF-IDF + MLP) | **0.0008 ms/sample** | ~244.000x lebih cepat |
| LSTM (Bidirectional) | 0.25 ms/sample | ~772x lebih cepat |
| GenAI Zero-shot | ~195 ms/sample | baseline |

### Per-class Performance LSTM (Best Model)

| Label | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| negative | 0.83 | 0.86 | 0.84 | 997 |
| neutral | 0.96 | 0.95 | 0.96 | 1.035 |
| positive | 0.93 | 0.92 | 0.92 | 1.930 |
| **accuracy** | | | **0.91** | **3.962** |

### Analisis Biaya per Request (Konteks: CRM Chatbot)

Asumsi: server CRM sudah ada. Perbandingan hanya pada **biaya tambahan per analisis sentimen**.

| Pendekatan | Biaya per request | Biaya 10.000 request/hari | Accuracy |
|---|---|---|---|
| **Traditional ML LSTM (lokal)** | **$0** (inference gratis di server CRM) | **$0/hari** | **93.0%** |
| GenAI Zero-shot (Gemini 2.0 Flash Lite) | ~$0.0000169 | ~$0.17/hari (~$62/tahun) | 85.3% |
| GenAI Chain-of-Thought (Gemini 2.0 Flash Lite) | ~$0.0000833 | ~$0.83/hari (~$304/tahun) | 82.3% |

> **Insight utama:** ML tidak menambah biaya per-request sama sekali karena berjalan di server CRM yang sudah ada. GenAI menambah tagihan API setiap kali ada pesan yang dianalisis — makin ramai chatbot-nya, makin besar tagihannya.

**Temuan penting:** Memperpanjang prompt (few-shot, CoT) justru **menurunkan** akurasi GenAI karena domain mismatch — contoh e-commerce tidak relevan untuk tweet. Zero-shot adalah strategi optimal sekaligus termurah. ML tetap unggul dengan selisih +7.7% akurasi dan tanpa biaya per-request.

---

## Pembelajaran

1. **Teknologi baru ≠ selalu lebih baik** — GenAI zero-shot kalah akurasi vs ML yang dilatih khusus pada data domain
2. **Biaya tersembunyi GenAI** — harga per-token naik eksponensial jika ingin meningkatkan akurasi via prompt engineering
3. **Data leakage adalah jebakan umum** — test set harus benar-benar dipisah sebelum seluruh proses training, termasuk KFold
4. **Debugging iteratif** — tiga bug di API yang berbeda (filename, loop, HTTP method) ditemukan dan diperbaiki satu per satu
5. **Overfitting bukan akhir dunia** — dengan `restore_best_weights` dan regularisasi yang tepat, model tetap bisa memberikan hasil optimal meski training curve tidak sempurna

---

## Tech Stack

| Komponen | Teknologi |
|---|---|
| API Framework | Flask + Flasgger (Swagger UI) |
| Deep Learning | TensorFlow/Keras — Bidirectional LSTM |
| Machine Learning | scikit-learn — MLPClassifier + GridSearchCV + TF-IDF |
| Database | SQLite (kamus alay, stopword, abusive words) |
| Data Processing | Pandas, NumPy, Regex |
| Visualization | Matplotlib, Seaborn |
| Language | Python 3.12.7 |

---

## Limitasi & Future Work

### Limitasi yang Diketahui

1. **Few-shot examples tidak representatif untuk domain tweet** — contoh FEW_SHOT_EXAMPLES menggunakan ulasan e-commerce, sedangkan data test adalah tweet informal Twitter. Akurasi few-shot & CoT bisa meningkat jika contoh diganti dengan tweet berlabel dari domain yang sama.

2. **Oversampling dilakukan sebelum train-test split** — secara ideal, oversampling hanya dilakukan pada training set setelah split untuk menghindari risiko data leakage (sampel duplikat netral bisa masuk train dan test sekaligus).

3. **Test size berbeda antara NN (20%) dan LSTM (30%)** — evaluasi fair dilakukan pada 300 sample yang sama (Section 6), tapi standalone evaluation tiap model menggunakan test set yang berbeda.

4. **Perbedaan LSTM vs NN secara praktis tidak signifikan** (0.9109 vs 0.9050 = 0.59% pada test set penuh) — insight yang lebih kuat: *model sederhana TF-IDF + MLP bisa menyamai LSTM pada task ini*, dengan inference ~316x lebih cepat.

### Future Work

- **Dataset dari domain asli** — ganti dataset Twitter umum dengan data chat history & review user dari sistem CRM. Model yang dilatih pada data spesifik domain akan lebih akurat.
- **Domain-matched few-shot examples** — ganti contoh e-commerce dengan tweet berlabel dari dataset yang sama untuk menguji apakah few-shot bisa mengalahkan zero-shot.
- **Fix oversampling pipeline** — pindahkan oversampling ke setelah train-test split untuk evaluasi yang lebih valid secara scientific.

> Untuk tujuan portfolio dan educational comparison, project ini sudah representative. Untuk research claim yang serius, ketiga limitasi di atas perlu diselesaikan.

---

## Referensi

### Harga API (per Mei 2026)

| Model | Input (per 1M token) | Output (per 1M token) | Sumber |
|---|---|---|---|
| Gemini 2.0 Flash Lite (Google) | $0.075 | $0.30 | [Google AI Pricing](https://ai.google.dev/pricing) |
| GPT-4.1 Nano (OpenAI) | $0.10 | $0.40 | [OpenAI API Pricing](https://openai.com/api/pricing/) |

> Catatan: Harga dapat berubah. Selalu cek halaman resmi untuk harga terkini. Tabel menampilkan 1 model termurah per provider.

### Paper Akademik

1. **A Thorough Benchmark of Automatic Text Classification: From Traditional Approaches to Large Language Models**
   arXiv:2504.01930 — peer-reviewed preprint
   [→ Baca di arXiv](https://arxiv.org/pdf/2504.01930)
   > *"LLMs incur significantly higher computational costs, being on average 590x slower than traditional methods. LLMs outperform traditional approaches by up to 26% (7.1% on average)."*

2. **Advancing Sentiment Analysis with LLM: Comparative Study with Traditional ML on Social Media Reviews**
   IEEE Xplore, 2025 — peer-reviewed conference paper
   [→ Baca di IEEE](https://ieeexplore.ieee.org/document/11088527/)
   > Studi komparatif LLM vs Traditional ML pada data media sosial — mendukung penggunaan Traditional ML untuk domain-specific tasks dengan data berlabel.

3. **Do You Actually Need an LLM? Rethinking Language Models for Customer Reviews Analysis**
   Springer Nature / Artificial Intelligence Review, 2025 — peer-reviewed journal
   [→ Baca di Springer](https://link.springer.com/article/10.1007/s10462-025-11308-5)
   > *"Traditional methods offer high interpretability and lower inference costs. LLMs excel in nuanced language but at significantly higher computational expense."*

4. **Exploring Zero-Shot SLM Ensembles as an Alternative to LLMs for Sentiment Analysis**
   Information Fusion / ScienceDirect, 2025 — peer-reviewed journal
   [→ Baca di ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1566253525007389)
   > Eksplorasi alternatif zero-shot yang lebih efisien dari LLM besar — mendukung klaim bahwa zero-shot prompting LLM tidak selalu optimal untuk sentiment analysis.

5. **Model Selection for Sentiment Analysis: Traditional ML vs LLMs**
   ResearchGate, 2024–2025 *(secondary source — bukan venue peer-review terindeks, gunakan sebagai referensi pelengkap)*
   [→ Baca di ResearchGate](https://www.researchgate.net/publication/396380126_Model-Selection-for-Sentiment-Analysis-Traditional-ML-vs-LLMs)

---

## Struktur Project

```
├── app.py                          # Flask API (6 endpoints)
├── comparison_ML_vs_GenAI.ipynb    # Notebook perbandingan lengkap
├── LSTM_Code.ipynb                 # Training LSTM original
├── NN Code/NN.ipynb                # Training Neural Network original
├── docs/                           # Swagger YAML untuk setiap endpoint
├── NN_Files/                       # Model NN & TF-IDF (pickle)
├── LSTM_Files/                     # Link download model LSTM (.h5)
├── database.db                     # SQLite: kamus alay & stopword
└── database_sensoring.db           # SQLite: kata abusive
```
