1. # ⚡ Smart Home Energy Management System (HEMS) — Hybrid PSO-GWO

   Aplikasi optimasi penjadwalan beban listrik rumah tangga berbasis komputasi biologi (*bio-inspired computation*) untuk **menekan tagihan listrik pada skema tarif *Time-of-Use* (ToU)** dan **mencegah pemutusan daya (*tripping*) pada MCB PLN**.

   Proyek ini membandingkan secara langsung performa tiga algoritma metaheuristik—**Particle Swarm Optimization (PSO)**, **Grey Wolf Optimizer (GWO)**, dan metode usulan **Hybrid PSO-GWO**—pada 5 profil rumah tangga Indonesia (golongan daya 900 VA hingga 7.700 VA dengan integrasi *Wallbox AC Charger* mobil listrik BYD Atto 1 berdaya 6,6 kW) selama periode observasi **17 hari** (1–17 Desember 2026).

   ## 🎯 Kegunaan Proyek

   1. **Menghemat Tagihan Listrik Harian & Bulanan:** Menggeser jadwal operasional perangkat elektronik fleksibel (*shiftable loads*) keluar dari jam beban puncak (*peak hours* pukul 17.00–21.59) yang bertarif 1,5× lebih mahal.

   2. **Mencegah MCB Trip (*Overload Protection*):** Memastikan akumulasi daya seluruh perangkat yang menyala bersamaan pada setiap jam (00.00–23.00) tidak melebihi batas kapasitas MCB terpasang.

   3. **Mendukung Integrasi Kendaraan Listrik (EV):** Menjadwalkan pengisian daya mobil listrik rumah tangga berdaya besar (6,6 kW) secara aman tanpa bertabrakan dengan peralatan rumah tangga lain.

   4. **Sarana Evaluasi & Riset Komputasi Biologi:** Membandingkan kecepatan konvergensi, biaya optimal, dan stabilitas statistik multi-run antara PSO, GWO, dan Hybrid PSO-GWO.

## ✨ Fitur & Fungsi Utama

* **Arsitektur Modular (*Separation of Concerns*):** Memisahkan *core optimization engine* (`hems_engine.py`) dari antarmuka web (`app_hems.py`).

* **Tab 1 — Simulasi Harian (Detail):**

  * *Shortcut Cepat* 1 klik untuk memilih algoritma (**Semua 3 Algoritma**, **Hybrid PSO-GWO**, **PSO**, atau **GWO**).

  * Tabel editor perangkat interaktif (ubah daya Watt, durasi, status aktif, atau jam mulai secara *real-time*).

  * Kesimpulan otomatis berbahasa natural, grafik kurva konvergensi, grafik profil beban 24 jam (dengan zona *Peak Hours* & garis batas MCB), serta tabel rekomendasi jadwal.

* **Tab 2 — Batch Run (5 Rumah × 17 Hari):**

  * Pengujian serentak 85 skenario (5 rumah × 17 hari) lengkap dengan *progress bar*, ringkasan agregat penghematan, grafik batang perbandingan, dan ekspor hasil ke `.CSV`.

* **Tab 3 — Manual Parameter Tuning:**

  * Pengujian 14 kombinasi parameter ($w, c_1, c_2$, populasi $N$, dan iterasi $T_{\max}$) beserta metrik stabilitas (*Std. Deviasi*), konvergensi, dan waktu komputasi.

* **Preset Kecepatan & Tema UI:** Mendukung *Dark/Light Mode* serta preset *Demo Cepat (5 Runs)*, *Standar (10 Runs)*, dan *Final Paper (30 Runs)*.

* **Ekspor Otomatis Siap Laporan:** Menyimpan grafik 300 DPI berlatar putih bersih dan dilengkapi skrip `generate_paper_docx.py` untuk membangun dokumen laporan Word (`.docx`) berformat SINTA lengkap dengan rumus matematika natif (OMML).

## 🏠 Profil Dataset (5 Rumah × 17 Hari)

Dataset (`dataset_hems_5_rumah_des2026.csv`) mengacu pada golongan daya dan tarif PLN Desember 2026:

| ID | Profil Hunian | Golongan PLN | Batas MCB | Tarif Normal (Rp/kWh) | Tarif Peak (Rp/kWh) | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **R1** | Minimalis | R-1/TR 900 VA (RTM) | 0,9 kW | 1.352,00 | 2.028,00 | 
| **R2** | Keluarga Muda | R-1/TR 1.300 VA | 1,3 kW | 1.444,70 | 2.167,05 | 
| **R3** | Menengah | R-1/TR 2.200 VA | 2,2 kW | 1.444,70 | 2.167,05 | 
| **R4** | Modern + EV BYD Atto 1 | R-3/TR 7.700 VA | 7,7 kW | 1.699,53 | 2.549,30 | 
| **R5** | Keluarga Besar WFH | R-2/TR 3.500 VA | 3,5 kW | 1.699,53 | 2.549,30 | 

## 📁 Struktur Folder Proyek

```
HEMS_PSOGWO/
├── app_hems.py                          # Frontend: Dasbor Web Interaktif (Streamlit)
├── hems_engine.py                       # Backend: Model Matematis & Algoritma PSO, GWO, Hybrid PSO-GWO
├── dataset_hems_5_rumah_des2026.csv     # Dataset 5 Profil Rumah x 17 Hari (952 baris)
├── generate_paper_docx.py               # Generator Paper Jurnal SINTA (.docx + OMML + Auto-Insert Gambar)
├── requirements.txt                     # Daftar dependensi Python
├── .gitignore                           # Filter file cache/sementara untuk Git
└── README.md                            # Dokumentasi proyek

```

## ⚙️ Persyaratan & Instalasi

Pastikan **Python 3.9+** sudah terpasang di komputer kamu.

1. **Clone repositori ini:**

   ```
   git clone https://github.com/USERNAME_KAMU/HEMS-Hybrid-PSO-GWO.git
   cd HEMS-Hybrid-PSO-GWO
   
   ```

2. **Install seluruh library yang dibutuhkan:**

   ```
   pip install -r requirements.txt
   
   ```

   *(Library utama: `streamlit`, `numpy`, `pandas`, `matplotlib`, `python-docx`).*

## 🚀 Cara Menjalankan Proyek

### 1. Menjalankan Aplikasi Web HEMS Studio

Jalankan perintah berikut di terminal pada folder proyek:

```
streamlit run app_hems.py

```

Browser akan otomatis terbuka di `http://localhost:8501`.

**Alur penggunaan cepat:**

1. Pilih **Profil Rumah (R1–R5)** dan **Hari Observasi** di sidebar kiri.

2. Pilih algoritma lewat tombol **Shortcut Cepat** di halaman utama (atau dari sidebar).

3. Pilih mode kecepatan (*Demo Cepat* untuk presentasi atau *Final Paper 30 Runs* untuk data lengkap).

4. Klik **🚀 Jalankan Optimasi** untuk melihat penghematan biaya, grafik 24 jam, dan rekomendasi jadwal.

### 2. Men-generate Paper Laporan Format Word (`.docx`)

Setelah menjalankan simulasi (sehingga file `Gambar1_...png`, `Gambar2_...png`, dan `Gambar3_...png` tersimpan di folder proyek), jalankan:

```
python generate_paper_docx.py

```

File **`Paper_SINTA_HEMS_PSOGWO_Final.docx`** akan otomatis terbuat di folder yang sama.

## 📊 Ringkasan Hasil Utama (17 Hari — 5 Rumah)

* **Keamanan MCB:** Seluruh **35 kejadian MCB *trip*** pada pola konsumsi *baseline* berhasil dieliminasi (**100% aman**).

* **Penghematan Gabungan:** Total biaya listrik 5 rumah selama 17 hari turun dari **Rp 3.405.491** menjadi **Rp 2.813.566** (hemat **Rp 591.925** atau **17,38%**).

* **Penghematan Tertinggi:** **22,85%** pada **Rumah 4 (7.700 VA + BYD Atto 1)**.

* **Performa Algoritma:** Pada beban berat (R4 Hari 1, $N=30, T_{\max}=100$), **Hybrid PSO-GWO** mencapai *Std. Deviasi* **0,00** dengan rata-rata konvergensi tercepat pada **iterasi ke-2,4** (unggul atas GWO di iterasi ke-5,2 dan PSO yang masih berfluktuasi pada populasi kecil).

## 👤 Penulis

**Boy Deviano**

Program Studi S1 Informatika, Universitas Pradita

Email: `boy.deviano@student.pradita.ac.id`