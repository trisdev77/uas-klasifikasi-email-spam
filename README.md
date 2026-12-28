# Klasifikasi Email Spam dan Non-Spam

## Deskripsi Proyek
Proyek UAS Pembelajaran Mesin untuk mengklasifikasikan email Spam dan Non-Spam menggunakan algoritma Logistic Regression.

## Identitas
- Nama: Ni Nyoman Trisnayanti
- NIM: 2413231019
- Program Studi: S1 Informatika

## Dataset
- Nama: Spam Mails Dataset
- Sumber: Kaggle
- Link: https://www.kaggle.com/datasets/venky73/spam-mails-dataset
- Jumlah data setelah preprocessing: 4.993
- Kelas: Ham (Non-Spam) dan Spam

## Preprocessing
- Menghapus data kosong.
- Mengubah teks menjadi huruf kecil.
- Menghapus data duplikat.
- Membagi data menjadi 80% training dan 20% testing.
- Menggunakan TF-IDF dengan maksimal 5.000 fitur dan unigram-bigram.

## Algoritma
Logistic Regression dengan max_iter=1000 dan random_state=42.

## Hasil Evaluasi
- Accuracy: 97,50%
- Precision Non-Spam: 0,99
- Recall Non-Spam: 0,97
- F1-Score Non-Spam: 0,98
- Precision Spam: 0,94
- Recall Spam: 0,98
- F1-Score Spam: 0,96

## Confusion Matrix
| | Prediksi Non-Spam | Prediksi Spam |
|---|---:|---:|
| Aktual Non-Spam | 688 | 18 |
| Aktual Spam | 7 | 286 |

## File Proyek
- `train_email_spam.py`: Program preprocessing, training, dan evaluasi.
- `model_email_spam_logreg.joblib`: Model hasil training beserta TF-IDF.
- `requirements.txt`: Daftar library Python.

## Cara Menjalankan
Install library:

```bash
pip install -r requirements.txt
