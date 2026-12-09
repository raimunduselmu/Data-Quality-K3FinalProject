# Peningkatan Kualitas Label Data Diabetes melalui Adaptasi Metode Untrainable Data Cleansing (UDC)

Final project mata kuliah **Kualitas Data** — Kelompok 3
Program Studi Sains Data, Fakultas Teknologi Informasi dan Sains Data, Universitas Sebelas Maret (2026)
Dosen pengampu: Taufiq Odhi Dwi Putra, S.Kom., M.Sc.

## Ringkasan

Label yang salah pada data latih membuat model mempelajari pola yang keliru, dan memeriksa label secara manual mahal serta lambat. Project ini mengadaptasi metode **Untrainable Data Cleansing (UDC)** (Dakka et al., 2021), yang semula dirancang untuk data citra medis, ke **data tabular prediksi diabetes**.

Setiap baris data latih dinilai oleh empat model yang tidak pernah melihat baris tersebut (prediksi *out-of-fold*). Baris yang labelnya konsisten ditolak model dianggap berlabel salah lalu dihapus. Untuk mengukur kemampuan UDC, label data latih dirusak secara sengaja (0–40%) dan daftar label yang dirusak disimpan sebagai kunci jawaban. Kunci jawaban hanya dipakai untuk evaluasi, tidak untuk deteksi.

### Pertanyaan penelitian
1. **RQ1:** Seberapa tepat UDC mendeteksi label yang salah?
2. **RQ2:** Apakah pembersihan UDC meningkatkan performa model dibanding tanpa penghapusan dan penghapusan acak?
3. **RQ3:** Bagaimana UDC memperlakukan tiap kelas, dan bagaimana pengaruh threshold 0,60 / 0,75 / 0,90?

## Hasil utama

| Temuan | Hasil |
|---|---|
| Deteksi label salah (noise 10–40%, rata-rata 3 seed) | Recall 0,93–0,96; precision 0,79–0,95 |
| Balanced accuracy noise 20% (rata-rata 4 model, 3 seed) | Tanpa hapus 0,787 → **UDC 0,816**; hapus acak 0,785 |
| Konsistensi | UDC unggul atas tanpa hapus dan hapus acak di 3/3 seed pada noise 10–40% |
| Data tanpa noise | Pembersihan sedikit menurunkan performa (0,832 → 0,822) |
| Per kelas (noise 20%, seed 42) | Noise 0→1 ditemukan 99,8%; noise 1→0 hanya 57,7%; 32,2% pasien diabetes berlabel benar ikut terhapus |
| Threshold | 0,60 ≈ 0,75; 0,90 kehilangan banyak label rusak pada noise tinggi. **0,75 dipilih sebagai ambang utama** |

**Kesimpulan:** UDC efektif meningkatkan akurasi label, tetapi lebih tepat dipakai sebagai alat penyaring untuk menandai data yang perlu ditinjau ulang, bukan untuk menghapus data secara otomatis.

## Dataset

- **Sumber:** [Diabetes Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset)
- **Ukuran:** 100.000 baris, 8 fitur, 1 target (`diabetes`: 0 = tidak, 1 = ya)
- **Fitur:** `gender`, `age`, `hypertension`, `heart_disease`, `smoking_history`, `bmi`, `HbA1c_level`, `blood_glucose_level`
- **Persiapan:** hapus 3.854 duplikat → 96.146 baris → sampel acak 40.000 baris → split stratified 70:30 (28.000 latih, 12.000 uji). Label data uji tidak pernah diubah.

## Metode

```
Data latih ──► Injeksi label noise (0–40% per kelas) + simpan kunci jawaban
          ──► Deteksi UDC: 4 model × 5-fold × 2 pengulangan = 8 suara per baris
          ──► wrong_rate = prediksi salah / 8
          ──► wrong_rate ≥ 0,75 (min. 6 dari 8 suara) → baris dihapus
          ──► Latih ulang 4 model ──► Evaluasi pada data uji bersih
```

**Model:** Logistic Regression, MLP (64, 32), Random Forest (200 pohon), Histogram Gradient Boosting.

**Kondisi pembanding** (jumlah baris dihapus sama dengan UDC):

| Kondisi | Keterangan |
|---|---|
| `tanpa_hapus` | Latih dengan seluruh data ber-noise |
| `UDC` | Hapus baris yang ditandai UDC |
| `hapus_acak` | Hapus baris acak dengan jumlah total sama |
| `hapus_acak_per_label` | Hapus acak dengan jumlah per label tertera sama |

**Metrik:** balanced accuracy, F1 dan recall kelas positif, PR-AUC; precision dan recall deteksi terhadap kunci jawaban.

### Perbedaan dengan paper

| Aspek | Paper (Dakka et al., 2021) | Project ini |
|---|---|---|
| Data | Citra | Tabular |
| Model | CNN (ResNet, DenseNet) | 4 model klasik |
| Penilaian | n arsitektur × k fold | Hanya prediksi out-of-fold (8 suara) |
| Keputusan | Correct / incorrect / noisy | Pertahankan atau hapus |
| Ambang | Tidak disebut eksplisit | 0,75; diuji juga 0,60 dan 0,90 |

## Struktur notebook

| Bagian | Isi |
|---|---|
| 1 | Import library dan dataset |
| 2 | Audit kualitas data dan cleaning dasar |
| 3 | Exploratory Data Analysis |
| 4 | Sampling, split train/test, preprocessing, dan model |
| 5 | Baseline dan simulasi label noise |
| 6 | Modul deteksi UDC |
| 7 | Satu putaran UDC (deteksi → hapus → latih ulang) |
| 8 | Eksperimen penuh: semua tingkat noise × 3 seed |
| 9 | Analisis per kelas dan eksperimen threshold |

## Cara menjalankan

### Google Colab (disarankan)
1. Buka notebook di Google Colab.
2. Pilih **Runtime → Run all**. Dataset dimuat otomatis dari repositori ini.
3. Waktu jalan ±30–40 menit; bagian 8 (multi-seed) adalah yang paling lama. Hasil antara disimpan sebagai CSV sehingga proses dapat dilanjutkan bila sesi terputus.

### Lokal (VS Code / Jupyter)
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib ipykernel
```
Ganti `OUTPUT_DIR = "/content"` menjadi folder lokal (misalnya `"output"`) dan sesuaikan path `/content/...` lainnya di notebook.

> Hasil HistGB dan MLP dapat sedikit berbeda bila versi pustaka berbeda. Pola hasil tetap sama.

## File keluaran utama

| File | Isi |
|---|---|
| `cleaning_summary.json` | Ringkasan audit dan cleaning |
| `train_clean.csv`, `test_clean.csv` | Data latih dan uji bersih |
| `train_noisy_XXpct.csv`, `noise_ground_truth_XXpct.csv` | Data latih ber-noise dan kunci jawabannya |
| `baseline_noise_results.csv` | Performa model pada data bersih dan ber-noise |
| `udc_flags_XXpct.csv` | Skor deteksi UDC per baris |
| `udc_multiseed_metrics.csv` | Performa per model, seed, noise, dan kondisi |
| `udc_multiseed_removal_log.csv` | Jumlah dan komposisi baris yang dibuang |
| `udc_multiseed_detection_quality.csv` | TP, FP, FN, precision, recall per seed |
| `w6_*.csv` | Analisis per kelas dan eksperimen threshold |

## Keterbatasan
- Label dibalik secara acak, sedangkan kesalahan nyata cenderung menumpuk pada kasus *borderline*.
- UDC tidak membedakan label salah dari kasus sulit yang valid.
- Satu dataset dan satu pembagian latih-uji; eksperimen threshold hanya pada seed 42.

## Anggota kelompok

| NIM | Nama | Peran |
|---|---|---|
| L0225029 | Raimundus Ilmu Eleison | Project Leader |
| L0225031 | Andra Rahmadika Putra | Data Engineer |
| L0225032 | Faiz Hikmal Athallah | Implementor UDC (identifikasi) |
| L0225022 | Gerald Nafis Lathufa | Implementor UDC (eksklusi dan integrasi) |
| L0225008 | Nastiti Ardiyanti Widyadana | Evaluator dan analisis |
| L0225048 | Sari Nugraheni Setiasih | Dokumentasi dan presentasi |

## Referensi
- Dakka, M. A., et al. (2021). Automated detection of poor-quality data: Case studies in healthcare. *Scientific Reports, 11*, 18005. https://doi.org/10.1038/s41598-021-97341-0
- Mustafa, M. (2023). *Diabetes prediction dataset* [Data set]. Kaggle.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.