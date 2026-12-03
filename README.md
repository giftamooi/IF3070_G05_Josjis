# IF3070_G05_Josjis

Repositori ini berisi Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial oleh Kelompok 05 (Josjis). Tugas ini menerapkan _supervised learning_ pada dua kasus, yaitu klasifikasi situs _phishing_ dan regresi rating pemain sepak bola. Setiap algoritma diimplementasikan dari awal (_from scratch_) dengan NumPy, lalu dibandingkan dengan scikit-learn dan digunakan untuk _submission_ Kaggle.

## Algoritma

1. **Decision Tree Learning** varian CART untuk klasifikasi _phishing_.
2. **Logistic Regression** dengan regularisasi L1, L2, dan Elastic Net untuk klasifikasi _phishing_.
3. **Naive Bayes** varian Gaussian untuk klasifikasi _phishing_.
4. **Linear Regression** dengan _gradient descent_ serta regularisasi L1 dan L2 untuk regresi rating pemain.

## Struktur Repositori

| Folder              | Isi                                                     |
| ------------------- | ------------------------------------------------------- |
| `data`              | Dataset kedua kasus                                     |
| `src/models`        | Implementasi algoritma                                  |
| `src/preprocessing` | Pengolahan data kedua kasus                             |
| `src/notebooks`     | _Notebook_ utama dan _notebook_ eksplorasi              |
| `output`            | Model tersimpan, grafik, dan berkas _submission_ Kaggle |
| `docs`              | Laporan                                                 |

## Cara Menjalankan

1. Pastikan Python 3.11 atau lebih baru sudah terpasang.
2. Pasang pustaka yang dibutuhkan.

   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan JupyterLab dari folder utama repositori.

   ```bash
   jupyter lab
   ```

4. Buka `src/notebooks/Notebook_Template_Tugas_Besar_2_IF3070_Dasar_Inteligensi_Artifisial_2026_2027.ipynb`, lalu jalankan seluruh sel secara berurutan.
5. Hasil akan tersimpan di folder `output`.

## Pembagian Tugas

| Nama                             | NIM      | Tugas                                             |
| -------------------------------- | -------- | ------------------------------------------------- |
| Wa Ode Amerta Lambelu Jamaluddin | 18224034 | Decision Tree Learning                            |
| Melvin Irsyad Kuncoro            | 18224048 | Pengolahan data _phishing_ dan Kaggle klasifikasi |
| Emir Muhammad Firassiyan         | 18224066 | Linear Regression dan Kaggle regresi              |
| Endda Tsa Azzahra Syaifur        | 18224094 | Logistic Regression                               |
| Gifta Mooira Prasharnissa        | 18224106 | Naive Bayes                                       |
