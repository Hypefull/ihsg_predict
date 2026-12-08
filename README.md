# IHSG Next-Day Direction Predictor

Proyek **UAS TIF16 Kecerdasan Buatan**: model klasifikasi untuk memprediksi arah **Indeks Harga Saham Gabungan (IHSG)** pada hari bursa berikutnya (**NAIK** atau **TURUN**), lengkap dengan aplikasi web Streamlit untuk mencoba modelnya.

> **Proyek edukasi, bukan saran investasi.** Pergerakan harian indeks saham sangat *noisy*. Akurasi model hanya sedikit di atas (atau bahkan di bawah) tebakan kelas mayoritas. Lihat bagian [Hasil dan keterbatasan](#hasil-dan-keterbatasan).

---

## Isi repositori

```
ihsg_predict/
├── ihsg_prediction.ipynb   # Notebook: preprocessing, EDA, modeling, evaluasi, ekspor model
├── app.py                  # Aplikasi Streamlit (dashboard prediksi)
├── best_model.joblib       # Paket model hasil ekspor notebook (3 pipeline + metrik)
├── requirements.txt        # Dependensi aplikasi
└── README.md
```

## Ringkasan

| Item | Keterangan |
| --- | --- |
| Tugas | Klasifikasi biner arah penutupan IHSG hari berikutnya |
| Target | `1` = NAIK (Close *t+1* > Close *t*), `0` = TURUN (Close *t+1* ≤ Close *t*) |
| Fitur | 25 fitur: teknikal IHSG, kurs USD/IDR, dan kalender |
| Model | Logistic Regression, Random Forest, Gradient Boosting (`HistGradientBoostingClassifier`), dibandingkan dengan Dummy (kelas mayoritas) |
| Data latih | 2001-07-27 s.d. 2021-12-29 (4.789 observasi) |
| Data uji | 2022-01-03 s.d. 2026-10-19 (1.146 observasi), split kronologis |
| Sumber data | Yahoo Finance (`^JKSE` untuk IHSG, `IDR=X` untuk USD/IDR) |

### Dataset notebook

Notebook mengunduh dua dataset Hugging Face (revisi dipatok agar hasil bisa direproduksi) dan menyimpan salinannya ke folder `data/`:

- IHSG: [`rillzx/daily-IHSG`](https://huggingface.co/datasets/rillzx/daily-IHSG) (salinan dari `theonegareth/daily-IHSG`, penulis asli Gareth Aurelius Harrison)
- USD/IDR: [`theonegareth/daily-usd-idr`](https://huggingface.co/datasets/theonegareth/daily-usd-idr)

Setelah di-*merge* (inner join pada tanggal), data berukuran 5.956 baris, dari 2001-06-28 sampai 2026-10-20.

---

## Fitur (25)

| Kelompok | Jumlah | Fitur |
| --- | :---: | --- |
| Tren dan moving average | 9 | `ret_1d`, `ret_5d`, `ret_10d`, `close_sma5/10/20`, `close_ema5/10/20` |
| Momentum dan volatilitas | 8 | `rsi14` (Wilder), `macd`, `macd_signal`, `bb_pctb`, `stoch_k`, `atr14_pct`, `vol10`, `volume_chg` |
| Kurs USD/IDR | 4 | `fx_ret_1d`, `fx_ret_5d`, `fx_close_sma10`, `fx_vol10` (di-*lag* 1 hari bursa) |
| Kalender dan kategori | 4 | `day_of_week` (0-4), `month` (1-12), `rsi_zone` (`oversold` / `netral` / `overbought`), `macd_cross` (`bullish` / `bearish`) |

Catatan desain:

- Semua fitur pada hari *t* hanya memakai data sampai hari *t*.
- Fitur kurs **di-lag 1 hari** karena zona waktu IHSG (WIB) dan Yahoo FX berbeda, sehingga aman dari kebocoran waktu.
- Winsorizing (kuantil 1% dan 99%) dilakukan **di dalam pipeline** dan hanya dipelajari dari data latih.

---

## Metodologi

1. **Preprocessing**: normalisasi tanggal, pengecekan duplikat, `Volume = 0` dianggap *missing*, kurs di-*forward fill*, lalu inner join pada tanggal.
2. **EDA**: time series ganda IHSG dan USD/IDR, distribusi target (total dan per tahun), heatmap korelasi, distribusi return dan outlier, scatter return kurs vs IHSG, efek hari dalam seminggu.
3. **Split kronologis**: data uji mulai 2022. Observasi latih yang labelnya jatuh di masa uji dikeluarkan.
4. **Validasi**: `TimeSeriesSplit` 5 lipatan (masing-masing 240 observasi, `gap=1`) agar label *t+1* tidak bocor ke lipatan validasi.
5. **Tuning**: regularisasi, konfigurasi pohon, pembobotan observasi terbaru, spline untuk Logistic Regression, dan ambang klasifikasi.
6. **Evaluasi**: accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, MCC, dan confusion matrix.
7. **Eksperimen tambahan**: teknikal saja vs teknikal + kurs, *feature importance* dan koefisien, kinerja per rezim pasar (sebelum/sesudah 2020), demonstrasi *data leakage* (split acak vs kronologis), klasifikasi 3 kelas (opsional), dan bootstrap blok untuk ketidakpastian selisih akurasi.
8. **Uji maju opsional**: bagian 10 notebook (ubah `RUN_FORWARD_CHECK` menjadi `True`) mengunduh data Yahoo Finance terbaru dan menilai prediksi pada sesi setelah 4 Desember 2026.

---

## Hasil dan keterbatasan

Akurasi pada 1.146 observasi uji kronologis (paket model yang diekspor):

| Model | Akurasi | Pembanding di split yang sama | Ambang keputusan |
| --- | :---: | :---: | :---: |
| Logistic Regression | 50,70% | 50,26% | 0,53 |
| Random Forest | 53,49% | 53,49% | 0,50 |
| Gradient Boosting | 51,75% | 51,92% (Dummy mayoritas) | 0,48 |

Kelas NAIK di data uji berproporsi 51,92%, sehingga tebakan "selalu NAIK" sudah mendapat akurasi 51,92%.

Hal yang perlu diperhatikan saat membaca hasil:

- Selisih terhadap kelas mayoritas kecil dan **belum menjadi bukti** bahwa model benar-benar memprediksi arah pasar. Balanced accuracy, ROC-AUC, dan MCC pada notebook membantu membedakan peningkatan sungguhan dari kecenderungan memprediksi satu kelas.
- Skor Random Forest pada paket rilis dipilih berdasarkan perbandingan historis pada data uji yang sama, sehingga skor tersebut bersifat **retrospektif**.
- Pemeriksaan maju pada 33 observasi baru (20 Oktober sampai 3 Desember 2026) terlalu kecil untuk disimpulkan; satu prediksi saja dapat mengubah hasil.
- Kinerja dapat berubah seiring rezim pasar, likuiditas, atau revisi data sumber.

---

## Menjalankan aplikasi Streamlit

### Prasyarat

- Python 3.12 atau 3.14 (versi yang diuji menurut catatan notebook)
- **`scikit-learn==1.7.2`** (wajib sama dengan versi saat model diekspor; aplikasi akan menolak berjalan jika berbeda)

### Instalasi

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py
```

Ganti `-3.12` dengan `-3.14` jika memakai Python 3.14. Aplikasi terbuka di `http://localhost:8501`.

### Halaman aplikasi

| Halaman | Fungsi |
| --- | --- |
| **Dashboard** | Mengambil data IHSG dan USD/IDR dari Yahoo Finance, menghitung 25 fitur otomatis, lalu menampilkan prediksi ketiga model untuk tanggal observasi yang dipilih. Dilengkapi grafik area/candle dan ringkasan pasar. |
| **Upload CSV** | Prediksi massal dari file CSV berisi 25 kolom fitur. |
| **Input Manual** | Form untuk menguji antarmuka dengan nilai fitur manual. Nilai bawaan **bukan** data pasar aktual. |
| **Tentang Model** | Arsitektur, definisi target, sumber data, tabel evaluasi historis, dan ringkasan fitur. |

### Format CSV

File harus memuat 25 kolom berikut (nama persis sama):

```
ret_1d, ret_5d, ret_10d, close_sma5, close_ema5, close_sma10, close_ema10,
close_sma20, close_ema20, rsi14, macd, macd_signal, bb_pctb, stoch_k,
atr14_pct, vol10, volume_chg, fx_ret_1d, fx_ret_5d, fx_close_sma10, fx_vol10,
day_of_week, month, rsi_zone, macd_cross
```

Nilai kategori yang diterima:

- `day_of_week`: `0` sampai `4` (Senin-Jumat)
- `month`: `1` sampai `12`
- `rsi_zone`: `netral`, `overbought`, `oversold`
- `macd_cross`: `bearish`, `bullish`

Fitur harus dihitung dengan rumus dan periode yang sama seperti saat pelatihan (lihat `build_features()` di `app.py`).

### Catatan data otomatis

- Dashboard memakai jendela 300 hari kalender agar EMA dan RSI stabil.
- Bar hari ini **tidak dipakai** jika bursa belum tutup (sebelum 16.15 WIB); aplikasi memakai hari bursa sebelumnya.
- Jika Yahoo Finance gagal atau kosong, coba **Muat ulang data** beberapa saat kemudian.

---

## Menjalankan notebook

Selain dependensi aplikasi, notebook memakai `matplotlib`, `seaborn`, dan Jupyter:

```bash
pip install -r requirements.txt
pip install matplotlib seaborn jupyter
jupyter notebook ihsg_prediction.ipynb
```

- Pakai `scikit-learn==1.7.2`; sel ekspor akan menghentikan eksekusi jika versinya berbeda.
- Koneksi internet diperlukan pada run pertama untuk mengunduh dataset (disimpan ke `data/`).
- **Run All** akan menimpa `best_model.joblib`. Setelah itu, pastikan `app.py` dan `best_model.joblib` berasal dari versi yang sama.

---

## Catatan teknis penting

- `best_model.joblib` berisi *dictionary* (`schema_version`, `feature_columns`, `models`, `metrics`, `evaluation`) dengan tiga pipeline scikit-learn.
- Model memakai transformer kustom **`Winsorizer`**. Kelasnya didefinisikan ulang di `app.py` dan harus **identik** dengan yang ada di notebook. Begitu juga fungsi `rsi()` dan `build_features()`. Jangan diubah secara terpisah.
- Jangan menaruh folder virtual environment (`.venv*`) di repositori. Tambahkan ke `.gitignore`:

  ```gitignore
  .venv*/
  __pycache__/
  data/
  ```

---

## Anggota kelompok

| Nama |
| --- | --- |
| Nevan Garreth Adrianson |
| Glensky Kon |
| Ezekiel Farrel Tripriyogo |

## Lisensi dan penafian

Dibuat untuk keperluan akademik. Data berasal dari Yahoo Finance melalui dataset Hugging Face yang disebutkan di atas; ikuti ketentuan penggunaan masing-masing sumber. Keluaran model **bukan** rekomendasi jual/beli.
