import json
import os
import sys

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.features import RAW_INPUT_COLS  # noqa: E402

MODEL_PATH = os.path.join(PROJECT_DIR, "models", "model_terbaik.pkl")
INFO_PATH = os.path.join(PROJECT_DIR, "models", "model_info.json")
SAMPLE_DATA_PATH = os.path.join(PROJECT_DIR, "data", "telco_churn.csv")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(INFO_PATH, "r", encoding="utf-8") as f:
        info = json.load(f)
    return model, info


def validate_single_input(tenure, monthly_charges, total_charges):
    warnings_list = []
    if tenure == 0 and total_charges > monthly_charges:
        warnings_list.append(
            "Lama berlangganan 0 bulan tetapi total tagihan lebih besar dari biaya bulanan. "
            "Periksa kembali apakah total tagihan sudah sesuai."
        )
    if tenure >= 3 and total_charges < monthly_charges:
        warnings_list.append(
            "Lama berlangganan sudah 3 bulan atau lebih, namun total tagihan tercatat lebih kecil "
            "dari tagihan bulanan."
        )
    return warnings_list


def interpret_risk(prob, threshold):
    if prob >= threshold:
        return (
            "Risiko Tinggi (Berpotensi Churn)",
            "Prioritaskan untuk dihubungi tim retensi. Pertimbangkan penawaran perpanjangan "
            "kontrak tahunan, evaluasi kendala layanan, atau insentif tagihan.",
        )
    if prob >= 0.35:
        return (
            "Risiko Sedang (Perlu Dipantau)",
            "Masukkan ke daftar pemantauan berkala. Cek kepuasan layanan dan tawarkan opsi "
            "layanan pendukung bila belum aktif.",
        )
    return (
        "Risiko Rendah (Cenderung Bertahan)",
        "Kondisi pelanggan relatif stabil. Pertahankan kualitas layanan reguler tanpa perlu "
        "promo retensi khusus.",
    )


def main():
    st.set_page_config(
        page_title="Prediksi Risiko Churn Pelanggan",
        layout="wide",
    )

    st.title("Aplikasi Prediksi Risiko Churn Pelanggan Telekomunikasi")
    st.caption(
        "Implementasi pipeline Machine Learning end-to-end (preprocessing + Random Forest) "
        "untuk membantu prioritas program retensi pelanggan."
    )

    if not os.path.exists(MODEL_PATH) or not os.path.exists(INFO_PATH):
        st.error("File model atau metadata belum tersedia. Jalankan src/train.py terlebih dahulu.")
        return

    model, info = load_artifacts()
    threshold = float(info["decision_threshold"])
    metrics = info["test_metrics_at_threshold"]
    ref_stats = info["train_reference_stats"]

    with st.sidebar:
        st.header("Ringkasan Model")
        st.write(f"Model aktif: **{info['best_model_name']}**")
        st.write(f"Ambang keputusan: **{threshold:.2f}**")
        st.metric("Recall (Test Set)", f"{metrics['recall']:.1%}")
        st.metric("F1-Score (Test Set)", f"{metrics['f1']:.3f}")
        st.metric("PR-AUC (Test Set)", f"{metrics['pr_auc']:.3f}")
        st.divider()
        st.caption(
            "Batas penggunaan: hasil prediksi berupa estimasi probabilitas untuk alat bantu "
            "tim retensi, bukan keputusan otomatis yang mengikat."
        )

    tab_single, tab_batch, tab_info = st.tabs(
        ["Prediksi Tunggal", "Prediksi Batch (CSV)", "Evaluasi & Monitoring"]
    )

    with tab_single:
        st.subheader("Masukkan Data Pelanggan")
        with st.form("form_prediksi_churn"):
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown("**1. Profil Pelanggan**")
                gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
                senior = st.selectbox(
                    "Pelanggan Lansia (Senior Citizen)",
                    options=[0, 1],
                    format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
                )
                partner = st.selectbox("Memiliki Pasangan (Partner)", ["No", "Yes"])
                dependents = st.selectbox("Memiliki Tanggungan (Dependents)", ["No", "Yes"])
                tenure = st.number_input("Lama Berlangganan (bulan)", min_value=0, max_value=120, value=6)

            with col2:
                st.markdown("**2. Layanan yang Digunakan**")
                phone_service = st.selectbox("Layanan Telepon", ["Yes", "No"])
                multiple_lines_opts = ["No phone service"] if phone_service == "No" else ["No", "Yes", "No phone service"]
                multiple_lines = st.selectbox("Multi-jalur Telepon", multiple_lines_opts)
                internet_service = st.selectbox("Layanan Internet", ["Fiber optic", "DSL", "No"])

                if internet_service == "No":
                    addon_opts = ["No internet service"]
                else:
                    addon_opts = ["No", "Yes", "No internet service"]

                online_security = st.selectbox("Online Security", addon_opts)
                online_backup = st.selectbox("Online Backup", addon_opts)
                device_protection = st.selectbox("Device Protection", addon_opts)
                tech_support = st.selectbox("Tech Support", addon_opts)
                streaming_tv = st.selectbox("Streaming TV", addon_opts)
                streaming_movies = st.selectbox("Streaming Movies", addon_opts)

            with col3:
                st.markdown("**3. Kontrak & Tagihan**")
                contract = st.selectbox("Jenis Kontrak", ["Month-to-month", "One year", "Two year"])
                paperless = st.selectbox("Tagihan Tanpa Kertas (Paperless)", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Metode Pembayaran",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)",
                    ],
                )
                monthly_charges = st.number_input(
                    "Biaya Bulanan (USD)", min_value=0.0, max_value=500.0, value=75.0, step=1.0
                )
                default_total = float(round(tenure * monthly_charges, 2))
                total_charges = st.number_input(
                    "Total Tagihan Selama Berlangganan (USD)",
                    min_value=0.0,
                    max_value=50000.0,
                    value=default_total,
                    step=10.0,
                )

            submitted = st.form_submit_button("Hitung Risiko Churn")

        if submitted:
            warnings_list = validate_single_input(tenure, monthly_charges, total_charges)
            for w_msg in warnings_list:
                st.warning(w_msg)

            input_row = {
                "gender": gender,
                "SeniorCitizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
            df_in = pd.DataFrame([input_row], columns=RAW_INPUT_COLS)
            prob_churn = float(model.predict_proba(df_in)[0, 1])
            pred_label = "Churn (Ya)" if prob_churn >= threshold else "Aman (Tidak)"
            status_text, action_text = interpret_risk(prob_churn, threshold)

            st.divider()
            res_col1, res_col2, res_col3 = st.columns(3)
            res_col1.metric("Probabilitas Churn", f"{prob_churn:.1%}")
            res_col2.metric("Prediksi Kelas", pred_label)
            res_col3.metric("Ambang Keputusan", f"{threshold:.0%}")

            st.progress(min(max(prob_churn, 0.0), 1.0))

            if prob_churn >= threshold:
                st.error(f"**{status_text}** — {action_text}")
            elif prob_churn >= 0.35:
                st.warning(f"**{status_text}** — {action_text}")
            else:
                st.success(f"**{status_text}** — {action_text}")

            with st.expander("Catatan Interpretasi & Batas Penggunaan"):
                st.write(
                    "Skor probabilitas dihitung melalui pipeline terlatih yang sama dengan proses "
                    "training (imputasi, feature engineering, encoding, dan scaling). "
                    "Faktor paling berpengaruh pada model antara lain jenis kontrak, lama berlangganan "
                    "(tenure), rasio tagihan, ketersediaan Tech Support/Online Security, dan jenis internet."
                )
                st.write(
                    "Batasan: model hanya membaca pola dari data historis pelanggan dan tidak mengetahui "
                    "faktor eksternal seperti pindah alamat atau promo kompetitor. Keputusan akhir tetap "
                    "berada di tangan tim layanan pelanggan."
                )

    with tab_batch:
        st.subheader("Prediksi Beberapa Pelanggan Sekaligus & Cek Data Drift")
        st.write(
            "Unggah file CSV yang memiliki kolom sesuai format dataset Telco Customer Churn, "
            "atau gunakan contoh 20 baris data untuk simulasi."
        )

        uploaded = st.file_uploader("Unggah file CSV", type=["csv"])
        use_sample = st.button("Gunakan 20 Contoh Data dari Dataset")

        df_batch = None
        if uploaded is not None:
            df_batch = pd.read_csv(uploaded)
        elif use_sample and os.path.exists(SAMPLE_DATA_PATH):
            df_batch = pd.read_csv(SAMPLE_DATA_PATH).sample(20, random_state=42)

        if df_batch is not None:
            missing_cols = [c for c in RAW_INPUT_COLS if c not in df_batch.columns]
            if missing_cols:
                st.error(f"Kolom berikut tidak ditemukan di file CSV: {missing_cols}")
            else:
                X_batch = df_batch[RAW_INPUT_COLS].copy()
                probs = model.predict_proba(X_batch)[:, 1]
                preds = (probs >= threshold).astype(int)

                out_df = df_batch.copy()
                out_df["probabilitas_churn"] = probs.round(4)
                out_df["prediksi_churn"] = ["Ya" if p == 1 else "Tidak" for p in preds]

                st.dataframe(out_df.head(20), use_container_width=True)

                # Pemantauan data drift sederhana dibanding statistik train
                batch_tenure = pd.to_numeric(X_batch["tenure"], errors="coerce").mean()
                batch_monthly = pd.to_numeric(X_batch["MonthlyCharges"], errors="coerce").mean()
                d1, d2, d3 = st.columns(3)
                d1.metric(
                    "Rata-rata Tenure Batch",
                    f"{batch_tenure:.1f} bln",
                    delta=f"{batch_tenure - ref_stats['tenure_mean']:+.1f} vs train",
                )
                d2.metric(
                    "Rata-rata MonthlyCharges Batch",
                    f"${batch_monthly:.2f}",
                    delta=f"{batch_monthly - ref_stats['monthly_mean']:+.2f} vs train",
                )
                d3.metric("Proporsi Terdeteksi Berisiko", f"{preds.mean():.1%}")

                csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Unduh Hasil Prediksi (CSV)",
                    data=csv_bytes,
                    file_name="hasil_prediksi_churn.csv",
                    mime="text/csv",
                )

    with tab_info:
        st.subheader("Performa Model dan Pengendalian Risiko Deployment")
        col_a, col_b = st.columns(2)
        with col_a:
            cmp_img = os.path.join(PROJECT_DIR, "outputs", "model_comparison_f1.png")
            if os.path.exists(cmp_img):
                st.image(cmp_img, caption="Perbandingan F1-Score CV vs Test Set")
        with col_b:
            fi_img = os.path.join(PROJECT_DIR, "outputs", "feature_importance.png")
            if os.path.exists(fi_img):
                st.image(fi_img, caption="10 Fitur Paling Berpengaruh pada Random Forest")

        st.markdown("**Empat Risiko Deployment dan Pengendaliannya**")
        risk_table = pd.DataFrame([
            {
                "Risiko": "Data Drift",
                "Penyebab": "Perubahan profil pelanggan atau paket tarif baru di lapangan.",
                "Pengendalian": "Membandingkan rata-rata fitur input (tenure, tagihan bulanan) dengan referensi data latih.",
            },
            {
                "Risiko": "Performance Drift",
                "Penyebab": "Pola perilaku churn bergeser seiring waktu atau muncul kompetitor baru.",
                "Pengendalian": "Evaluasi ulang metrik Recall dan F1 secara berkala terhadap label churn aktual.",
            },
            {
                "Risiko": "Input Tidak Valid",
                "Penyebab": "Kesalahan pengisian angka negatif, kolom hilang, atau inkonsistensi layanan.",
                "Pengendalian": "Validasi tipe & rentang nilai di form UI dan pemeriksaan skema kolom sebelum prediksi.",
            },
            {
                "Risiko": "Bias & Salah Penggunaan",
                "Penyebab": "Model dipakai sebagai keputusan sepihak tanpa tinjauan konteks manusia.",
                "Pengendalian": "Audit performa per kelompok (mis. SeniorCitizen) dan menempatkan skor hanya sebagai prioritas retensi.",
            },
        ])
        st.table(risk_table)


if __name__ == "__main__":
    main()
