# Klasifikasi Buah Orange dan Grapefruit Menggunakan Machine Learning

## Deskripsi Project

Project ini dibuat untuk memenuhi tugas Ujian Tengah Semester mata kuliah Machine Learning / Pembelajaran Mesin.

Tujuan dari project ini adalah membuat model klasifikasi untuk menentukan apakah buah termasuk ke dalam class **Orange** atau **Grapefruit** berdasarkan dataset **Oranges vs Grapefruit**.

Dataset yang digunakan berasal dari Kaggle:

https://www.kaggle.com/datasets/joshmcadams/oranges-vs-grapefruit

## Algoritma yang Digunakan

Pada project ini digunakan tiga algoritma machine learning untuk dibandingkan performanya, yaitu:

1. Decision Tree
2. Naive Bayes
3. Support Vector Machine

## Struktur Folder

```text
uts-machine-learning/
│
├── dataset/
│   └── citrus.csv
│
├── notebook/
│   └── klasifikasi_jeruk_grapefruit.ipynb
│
├── README.md
│
└── requirements.txt
````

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

### Visualisasi Data

Pada tahap Data Understanding dilakukan beberapa visualisasi untuk memahami pola data, yaitu:

* Distribusi class Orange dan Grapefruit
* Scatter plot persebaran data berdasarkan fitur numerik
* Heatmap correlation matrix

Contoh visualisasi yang digunakan:

```python
sns.countplot(data=df, x='name')
plt.title('Distribusi Class Orange dan Grapefruit')
plt.xlabel('Class')
plt.ylabel('Jumlah Data')
plt.show()
```

```python
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df,
    x='diameter',
    y='weight',
    hue='name'
)

plt.title('Sebaran Data Berdasarkan Diameter dan Weight')
plt.xlabel('Diameter')
plt.ylabel('Weight')
plt.show()
```

```python
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title('Correlation Matrix')
plt.show()
```

Seluruh hasil visualisasi dapat dilihat pada file notebook.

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

### Visualisasi Evaluasi

Pada tahap Evaluation dilakukan visualisasi untuk membantu membaca hasil performa model, yaitu:

* Confusion Matrix untuk setiap model
* Grafik perbandingan accuracy antar model
* Grafik perbandingan accuracy, precision, recall, dan F1-score

Contoh visualisasi confusion matrix:

```python
cm_dt = confusion_matrix(y_test, y_pred_dt)

sns.heatmap(
    cm_dt,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_
)

plt.title('Confusion Matrix - Decision Tree')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
```

Contoh visualisasi perbandingan performa model:

```python
evaluation_melted = evaluation_results.melt(
    id_vars='Model',
    value_vars=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    var_name='Metric',
    value_name='Score'
)

plt.figure(figsize=(10, 6))
sns.barplot(data=evaluation_melted, x='Model', y='Score', hue='Metric')
plt.title('Perbandingan Performa Model')
plt.xlabel('Model')
plt.ylabel('Score')
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(title='Metric')
plt.show()
```

Seluruh grafik evaluasi dapat dilihat pada file notebook.

---

## Hasil Evaluasi Model

| Model                  |  Accuracy | Precision |    Recall |  F1-Score |
| ---------------------- | --------: | --------: | --------: | --------: |
| Decision Tree          | isi hasil | isi hasil | isi hasil | isi hasil |
| Naive Bayes            | isi hasil | isi hasil | isi hasil | isi hasil |
| Support Vector Machine | isi hasil | isi hasil | isi hasil | isi hasil |

---

## Kesimpulan

Berdasarkan hasil evaluasi, ketiga model berhasil digunakan untuk melakukan klasifikasi buah Orange dan Grapefruit.

Model terbaik ditentukan berdasarkan nilai accuracy, precision, recall, dan F1-score tertinggi dari hasil evaluasi yang telah dilakukan.

Dari hasil perbandingan ketiga model, model dengan performa terbaik adalah:

**isi nama model terbaik di sini**

Model tersebut dipilih karena memiliki nilai evaluasi yang paling baik dibandingkan model lainnya.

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

````

Yang nanti lu isi manual cuma bagian ini brok:

```text
1. link-repository-github
2. tabel hasil evaluasi model
3. nama model terbaik di bagian kesimpulan
````

Kalau mau README makin bagus, lu bisa screenshot grafik dari notebook terus simpan ke folder `images/`, tapi **nggak wajib**. Untuk UTS, versi ini udah aman dan rapi.
