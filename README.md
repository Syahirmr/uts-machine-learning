Siap brok, ini **README.md full versi final**. Tinggal copy paste ke `README.md`.

````markdown
# Klasifikasi Buah Orange dan Grapefruit Menggunakan Machine Learning

## Deskripsi Project

Project ini dibuat untuk memenuhi tugas Ujian Tengah Semester mata kuliah Machine Learning / Pembelajaran Mesin.

Tujuan dari project ini adalah membuat model klasifikasi untuk menentukan apakah buah termasuk ke dalam class **Orange** atau **Grapefruit** berdasarkan dataset **Oranges vs Grapefruit**.

Dataset yang digunakan berasal dari Kaggle:

https://www.kaggle.com/datasets/joshmcadams/oranges-vs-grapefruit

---

## Algoritma yang Digunakan

Pada project ini digunakan tiga algoritma machine learning untuk dibandingkan performanya, yaitu:

1. Decision Tree
2. Naive Bayes
3. Support Vector Machine

---

## Struktur Folder

```text
uts-machine-learning/
│
├── dataset/
│   └── citrus.csv
│
├── images/
│   ├── distribusi-class.png
│   ├── scatter-diameter-weight.png
│   ├── correlation-matrix.png
│   ├── confusion-matrix-best-model.png
│   └── perbandingan-model.png
│
├── notebook/
│   └── klasifikasi_jeruk_grapefruit.ipynb
│
├── README.md
│
└── requirements.txt
````

---

## Tahapan CRISP-DM

Project ini menggunakan tahapan CRISP-DM yang disederhanakan menjadi empat tahap, yaitu:

1. Data Understanding
2. Data Preparation
3. Modeling
4. Evaluation

---

## 1. Data Understanding

Pada tahap ini dilakukan proses pemahaman terhadap dataset yang digunakan.

Langkah-langkah yang dilakukan pada tahap ini adalah:

* Membaca dataset
* Melihat ukuran dataset
* Melihat informasi kolom dan tipe data
* Melihat statistik data numerik
* Mengecek missing value
* Mengecek data duplikat
* Melihat distribusi class
* Melihat korelasi antar fitur
* Melakukan visualisasi data

Dataset memiliki kolom target yaitu `name`, yang berisi dua class:

* Orange
* Grapefruit

### 1.1 Distribusi Class

Visualisasi distribusi class digunakan untuk melihat jumlah data pada masing-masing class.

![Distribusi Class](images/distribusi-class.png)

### 1.2 Scatter Plot Diameter dan Weight

Scatter plot digunakan untuk melihat pola persebaran data berdasarkan fitur `diameter` dan `weight`.

![Scatter Diameter Weight](images/scatter-diameter-weight.png)

### 1.3 Correlation Matrix

Correlation matrix digunakan untuk melihat hubungan antar fitur numerik dalam dataset.

![Correlation Matrix](images/correlation-matrix.png)

---

## 2. Data Preparation

Pada tahap ini data dipersiapkan sebelum digunakan untuk proses training model.

Langkah-langkah yang dilakukan pada tahap ini adalah:

* Memisahkan fitur dan target
* Melakukan encoding pada label target
* Membagi dataset menjadi data training dan data testing
* Melakukan standardisasi fitur

Pembagian data yang digunakan adalah:

* 80% data training
* 20% data testing

Standardisasi fitur dilakukan terutama untuk model **Support Vector Machine**, karena SVM sensitif terhadap perbedaan skala data.

---

## 3. Modeling

Pada tahap ini dilakukan pembuatan model klasifikasi menggunakan tiga algoritma machine learning.

### 3.1 Decision Tree

Decision Tree merupakan algoritma klasifikasi yang bekerja dengan membentuk struktur pohon keputusan berdasarkan fitur yang terdapat pada dataset.

Tahapan modeling Decision Tree:

```python
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)
```

### 3.2 Naive Bayes

Naive Bayes merupakan algoritma klasifikasi berbasis probabilitas. Pada project ini digunakan **Gaussian Naive Bayes** karena fitur pada dataset berbentuk numerik.

Tahapan modeling Naive Bayes:

```python
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_test)
```

### 3.3 Support Vector Machine

Support Vector Machine merupakan algoritma klasifikasi yang bekerja dengan mencari hyperplane terbaik untuk memisahkan class Orange dan Grapefruit.

Tahapan modeling SVM:

```python
svm_model = SVC(kernel='linear', random_state=42)
svm_model.fit(X_train_scaled, y_train)
y_pred_svm = svm_model.predict(X_test_scaled)
```

---

## 4. Evaluation

Pada tahap ini dilakukan evaluasi terhadap ketiga model yang telah dibuat.

Metrik evaluasi yang digunakan adalah:

* Accuracy
* Precision
* Recall
* F1-Score
* Classification Report
* Confusion Matrix

Hasil evaluasi dari ketiga model dibandingkan untuk menentukan model dengan performa terbaik.

### 4.1 Confusion Matrix Model Terbaik

Confusion matrix digunakan untuk melihat jumlah prediksi benar dan salah pada model terbaik.

![Confusion Matrix Best Model](images/confusion-matrix-best-model.png)

### 4.2 Perbandingan Performa Model

Grafik berikut digunakan untuk membandingkan performa Decision Tree, Naive Bayes, dan Support Vector Machine berdasarkan metrik accuracy, precision, recall, dan F1-score.

![Perbandingan Model](images/perbandingan-model.png)

---

## Hasil Evaluasi Model

| Model                  | Accuracy | Precision | Recall | F1-Score |
| ---------------------- | -------: | --------: | -----: | -------: |
| Decision Tree          |   94.75% |    94.26% | 95.30% |   94.78% |
| Naive Bayes            |   92.60% |    93.20% | 91.90% |   92.55% |
| Support Vector Machine |   95.85% |    98.31% | 93.30% |   95.74% |

---

## Kesimpulan

Berdasarkan hasil evaluasi, ketiga model berhasil digunakan untuk melakukan klasifikasi buah Orange dan Grapefruit.

Hasil evaluasi menunjukkan bahwa model **Support Vector Machine** memperoleh nilai accuracy tertinggi sebesar **95.85%**. Selain itu, model SVM juga memiliki precision tertinggi sebesar **98.31%** dan F1-score sebesar **95.74%**.

Dengan demikian, model terbaik pada project ini adalah **Support Vector Machine**, karena memiliki performa paling baik dibandingkan Decision Tree dan Naive Bayes berdasarkan nilai accuracy dan F1-score.

---

## Cara Menjalankan Project

1. Clone repository ini

```bash
git clone link-repository-github
```

2. Masuk ke folder project

```bash
cd uts-machine-learning
```

3. Install library yang dibutuhkan

```bash
pip install -r requirements.txt
```

4. Jalankan notebook

```text
notebook/klasifikasi_jeruk_grapefruit.ipynb
```

---

## Library yang Digunakan

Library yang digunakan dalam project ini adalah:

* pandas
* numpy
* matplotlib
* seaborn
* scikit-learn
* jupyter

---

## Author

Nama: Syahir Mohamad Ramdhan
Mata Kuliah: Machine Learning / Pembelajaran Mesin
Tugas: Ujian Tengah Semester

```