# Review Paper dan GitHub: Klasifikasi Teks Media Sosial dengan Benchmark TweetEval

**Nama:** Herza Maulana Yudi  
**NPM:** 1052600022  
**Mata kuliah:** Implementasi AI – Pertemuan 11

---

## 1. Permasalahan

Teks yang ditulis pengguna di media sosial seperti Twitter (X) umumnya singkat, tidak baku, serta banyak memakai singkatan, bahasa gaul, emoji, penyebutan akun (`@username`), dan tautan (`http`). Karakteristik bahasa percakapan seperti ini membuat model pemrosesan bahasa alami (NLP) yang dilatih pada teks berita atau dokumen formal sering keliru menangkap konteks kalimat. Selain itu, penelitian klasifikasi teks media sosial sebelumnya menggunakan dataset dan aturan evaluasi yang berbeda-beda, sehingga performa antar-model sulit dibandingkan secara objektif.

**Jenis data:** teks

## 2. Referensi

| | |
|---|---|
| **Judul paper** | TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification |
| **Penulis & tahun** | Francesco Barbieri, Jose Camacho-Collados, Leonardo Neves, Luis Espinosa-Anke (2020) |
| **Jurnal / konferensi** | Findings of the Association for Computational Linguistics: EMNLP 2020, hlm. 1644–1650 |
| **DOI / link paper** | https://doi.org/10.18653/v1/2020.findings-emnlp.148 |
| **Repositori GitHub** | https://github.com/cardiffnlp/tweeteval |

## 3. Metode

Paper ini menggunakan pendekatan **Deep Learning berbasis arsitektur Transformer**, yaitu **RoBERTa** yang dilatih khusus pada korpus cuitan Twitter (`cardiffnlp/twitter-roberta-base` beserta varian *fine-tuned* `cardiffnlp/twitter-roberta-base-{task}`), lalu membandingkannya dengan model pembanding (*baseline*) seperti **SVM**, **FastText**, dan **BiLSTM**. Pada implementasi di notebook tutorialnya, representasi teks diekstraksi memakai `AutoTokenizer` dan `AutoModel` (PyTorch) untuk mengukur kemiripan antar-cuitan (*cosine similarity*), ekstraksi vektor fitur (*feature extraction*), *masked language modeling*, serta klasifikasi teks multi-kelas menggunakan `AutoModelForSequenceClassification` dan fungsi `softmax`.

## 4. Alur Proses

1. **Data:** Menggabungkan 7 dataset publik klasifikasi cuitan ke dalam satu format benchmark terpadu, meliputi deteksi emosi (*emotion*), prediksi emoji (*emoji*), deteksi ironi (*irony*), ujaran kebencian (*hate*), bahasa kasar (*offensive*), analisis sentimen (*sentiment*), dan deteksi keberpihakan (*stance* pada 5 topik).
2. **Pra-pemrosesan:** Teks cuitan dibersihkan melalui fungsi `preprocess(text)` dengan mengganti setiap penyebutan akun berawalan `@` menjadi token `@user` dan tautan berawalan `http` menjadi `http` untuk menjaga privasi sekaligus mengurangi *noise*, kemudian diubah menjadi token numerik menggunakan `AutoTokenizer`.
3. **Pemodelan:** Model bahasa `twitter-roberta-base` dilakukan *fine-tuning* secara terpisah pada masing-masing dari 7 tugas klasifikasi (`cardiffnlp/twitter-roberta-base-{task}`), lalu hasilnya dibandingkan dengan model *baseline* klasik maupun neural.
4. **Evaluasi:** Performa model pada benchmark diukur menggunakan metrik **Macro-averaged F1-score** agar penilaian tetap seimbang di seluruh kelas meskipun jumlah data tiap label tidak merata, sedangkan pada tahap pengujian di notebook skor keluaran model dikonversi menjadi probabilitas memakai `softmax` dan dipetakan ke nama kelas melalui file `mapping.txt`.

## 5. Kelebihan

- Menyatukan 7 tugas klasifikasi teks media sosial ke dalam satu standar benchmark yang seragam sehingga perbandingan antar-model menjadi adil dan terukur.
- Model yang dilatih khusus pada domain media sosial (`RoBERTa-Twitter`) terbukti lebih akurat memahami bahasa gaul dan emoji dibandingkan model teks formal maupun metode klasik.
- Bobot model *pretrained* (`cardiffnlp/twitter-roberta-base-...`) dan pemetaan labelnya tersedia terbuka di Hugging Face serta GitHub sehingga bisa langsung dijalankan di Google Colab tanpa perlu melatih ulang dari awal.

## 6. Keterbatasan

- Seluruh dataset di dalam benchmark TweetEval dan model *pretrained*-nya masih terbatas pada cuitan berbahasa Inggris.
- Model hanya menilai satu cuitan secara berdiri sendiri tanpa mempertimbangkan konteks balasan (*thread*) maupun gambar atau video yang dilampirkan.
- Kosakata, singkatan, dan tren bahasa di media sosial berubah dengan cepat sehingga model tetap membutuhkan pembaruan data latih secara berkala.

## 7. Insight

Kesesuaian domain antara data pra-latih (*pre-training*) dan data target sangat menentukan akurasi model pemrosesan bahasa alami. Untuk rencana *mini project* berikutnya, memanfaatkan model bahasa *pretrained* yang sudah terbiasa dengan gaya bahasa percakapan sehari-hari atau media sosial—serta melakukan normalisasi token sederhana seperti `@user` dan `http`—akan memberikan performa yang jauh lebih baik dan hemat komputasi daripada melatih model dari nol.

## 8. Uji Coba di Google Colab

**Notebook yang dicoba:** `TweetEval_Tutorial.ipynb` dari repositori `cardiffnlp/tweeteval` di Google Colab (runtime T4 GPU).

Saat menjalankan notebook di Google Colab (Python 3.13) menggunakan runtime T4 GPU, sel *Computing Tweet Similarity*, *Feature Extraction*, dan *Use TweetEval Classifiers* sempat berhenti dengan pesan `ImportError: cannot import name 'TFAutoModel'` serta `ImportError: cannot import name 'TFAutoModelForSequenceClassification' from 'transformers'`. Kendala ini muncul karena kode tutorial dibuat dengan library `transformers` versi lama yang masih memanggil kelas TensorFlow, sedangkan versi terbaru di Colab sudah menghapusnya dan seluruh kode aktif di notebook sebenarnya memakai PyTorch (`AutoModel`). Setelah bagian impor `TFAutoModel` dan `TFAutoModelForSequenceClassification` tersebut dihapus, semua sel berhasil dijalankan ulang hingga menampilkan peringkat kemiripan teks (*Most similar to: The book was awesome*) dan hasil klasifikasi cuitan.

<img width="1447" height="687" alt="image" src="https://github.com/user-attachments/assets/5a76b0a9-204f-4c9f-ad7f-96fe61c63378" />

## 9. Sumber

1. Barbieri, F., Camacho-Collados, J., Neves, L., & Espinosa-Anke, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. *Findings of the Association for Computational Linguistics: EMNLP 2020*, 1644–1650. https://doi.org/10.18653/v1/2020.findings-emnlp.148
2. Repositori TweetEval: https://github.com/cardiffnlp/tweeteval
