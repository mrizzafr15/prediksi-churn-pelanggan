# Mini Project End-to-End Machine Learning: Prediksi Risiko Churn Pelanggan

Proyek ini disusun mengikuti kerangka **CRISP-DM** dan materi Pertemuan 1–15 Mata Kuliah Machine Learning (FTIK UNINDRA):

1. **Business & Data Understanding**: Analisis masalah retensi pelanggan telekomunikasi menggunakan dataset publik *Telco Customer Churn* (7.043 baris, 21 kolom).
2. **Data Preparation & Pipeline**: Pemisahan train-test stratified 80:20, fitur turunan (`jumlah_layanan`, `rasio_biaya`), serta `ColumnTransformer` + `Pipeline` untuk mencegah *data leakage*.
3. **Modeling & Tuning**: Uji strategi *imbalanced data* (SMOTE vs `class_weight='balanced'`) dan komparasi 4 algoritma (Decision Tree, SVM, Random Forest, Gradient Boosting) dengan Stratified 5-Fold Cross-Validation.
4. **Evaluasi & Deployment**: Evaluasi tunggal pada *test set*, *error analysis* (FN/FP), serialisasi pipeline (`models/model_terbaik.pkl`), dan aplikasi web interaktif dengan Streamlit (`app.py`).

## Cara Menjalankan

1. Jalankan pelatihan dan evaluasi model (opsional, karena `models/model_terbaik.pkl` sudah tersedia):
   ```bash
   python src/train.py
   ```
2. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
