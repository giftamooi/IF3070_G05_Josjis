# decision tree learning menggunakan algoritma CART (classificaton & regression tree)

# import stuffs
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from base import BaseModel

# fungsi untuk ngitung gini impurity
def gini(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    p = counts / total
    return 1.0 - np.sum(p ** 2) # sesuai rumus gini impurity

# fungsi untuk ngitung entropy
def entropy(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    p = counts [counts > 0] / total
    return -np.sum(p * np.log2(p)) # sesuai rumus entropy

# dict untuk mapping nama impurity ke fungsi
impurity = {"gini" : gini, "entropy" : entropy}

@dataclass
# menyimpan info split/"pertanyaan" terbaik
class Split:
    feature: int            # indeks fitur/kolom yang dipakai pakai split
    value: float            # patokan nilai split. kalau numerik dibandinginpakai <= value, kalau kategorikal dibandingin pakai == value
    is_categorical: bool 
    nan_left: bool          # penanda arah data kosong. kalau true masuk ke anak kiri, kalau false ke kanan
    gain: float

@dataclass
# menyimpan info node di tree. node bisa jadi leaf (ga ada split) atau internal node (ada split)
class Node:
    counts: np.ndarray              # array yang menyimpan jumlah sampel per kelas di node ini
    split: Optional[Split] = None   # nyimpen objek split yang dipakai untuk membagi node. kalau none, bearti gada splitting
    left: Optional["Node"] = None   # refer ke node anak di kiri
    right: Optional["Node"] = None  # refer ke node anak di kanan

    @property
    # helper buat cek apakah node ini leaf ato bukan. kalau leaf, berarti split = none
    def is_leaf(self):
        return self.split is None

class DecisionTree(BaseModel):
    def __init__(self, criterion="gini", max_depth=None, min_samples_split=2, min_samples_leaf=1, min_gain = 0.0, seed = 42):
        super().__init__(seed = seed)
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.impurity = impurity[criterion]
        self.root = None
        self.classes = None                         # kelas-kelas target yang ada di data
        self.feature_names = None                   # nama-nama kolom yang dipake untuk fit model
        self.is_categorical = None
        self.categorical_mapping = None             # dict yang mapping teks kategori ke angka buat fitur kategorikal

    # melatih model dari awal sampai struktur tree jadi
    def fit(self, X, y):
        X = self.ensure_df(X)
        self.feature_names = list(X.columns)                                        # nyimpen daftar nama kolom fitur untuk dipake lagi di tahap predic
        self.classes, y_idx = np.unique(np.asarray(y), return_inverse=True)         # ngambil label unik di y ke self.classes, sekaligus ngubah y jadi indeks angka
        self.is_categorical = [not pd.api.types.is_numeric_dtype(X[c].dtype) for c in self.feature_names]   # fix data kategorikal
        self.categorical_mapping = {}                                               # untuk kolom kategorikal, kode ngambil nilai unik trs diurutkan (nilai kosong didrop)
        for j, c in enumerate(self.feature_names):
            if self.is_categorical[j]:
                values = sorted(X[c].dropna().unique().tolist())
                self.categorical_mapping[j] = {v: j for j, v in enumerate(values)}
        Xa = self.to_array(X)                                                       # ngubah df X jadi matriks pakai dict categorical_mapping
        self.root = self.build(Xa, y_idx, depth = 0)                                # inisialisasi proses rekursif pembuatan pohon dr root
        self.is_fitted = True                                                       # nandain kalau model sudah dilatih sehingg fungsi predict boleh jalan
        return self

    # ngitung probabilitas masing-masing kelas untuk tiap baris data pada X
    def predict_proba(self, X):
        self.check_fitted()                                     # cek apakah model sudah dilatih
        Xa = self.to_array(self.ensure_df(X))                   # mastiin input dalam bentuk df lalu diubah jdi matriks angka
        proba = np.zeros((Xa.shape[0], len(self.classes)))      # bikin matriks kosong berisi angka 0. barisnya sejumlah sampel data yg ingin diprediksi, kolomnya sejumlah kelas target
        for i in range(Xa.shape[0]):                            
            counts = self.traverse(Xa[i]).counts                # ngarahin baris data turun dari akar pohon ngelewatin cabang sehingg berhenti di leaf
            proba[i] = counts/counts.sum()                        # ibarat kl di contoh soal tu [1, 7] / 8 (1 peluang kelas ya, 7 peluang kelas tidak). ngasilin [0.125, 0.875]
        return proba

    # ngasilin tebakan kelas akhir dari data input X
    def predict(self, X):
        proba = self.predict_proba(X)                   #  ngitung probabilitas tiap baris
        return self.classes[np.argmax(proba, axis=1)]   # return kelas dengan peluang terbesar
        # cara kerjanya np.argmax(proba, axis=1) nyari nomor indeks kolom dengan nilai terbesar di tiap baris. kalo seri otomatis ambil indeks pertama dalam matriks array.
        # self.classes nerjemahin nomor indeks jadi nama kelas yg tersimpan di self.classes

    # fungsi yang building pohon secara rekursif
    def build(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes))                                    # ngitung isi kelas
        node = Node(counts=counts)                                                              # bikkin objek node baru (status awalny adalah leaf)  
        if self.should_stop(y, depth):                                                          # cek syarat berhenti
            return node
        split = self.best_split(X, y, counts)                                                   # nyari splitter terbaik. best_split coba semua fitur dan nilai treshold, lalu milih yg punya gain tertinggi    
        if split is None or split.gain <= self.min_gain:
            return node
        go_left = self.go_left(X[:, split.feature], split)                                      # menghasilkan array True/False untuk tiap baris data. True ke ke kiri, False ke Kanan
        if go_left.sum() < self.min_samples_leaf or (~go_left).sum() < self.min_samples_leaf:   # make sure data yg masuk ke kiri/kanan tidak kurang dari min_sample_leaf = 1. kalau cabang kaga ada isinya maka splitting dicancel dan node jadi daun
            return node
        node.split = split                                                                        
        node.left = self.build(X[go_left], y[go_left], depth + 1)                               # manggil build lagi khusus data yg di kiri, depth nambah
        node.right = self.build(X[~go_left], y[~go_left], depth + 1)                            # same stuff tp di kanan
        return node                                                                             # return node lengkap dgn cabang di bawahnya ke pemanggil di atasnya

    # ngatur kapan harus berhenti splitting
    def should_stop(self, y, depth):
        if np.unique(y).size == 1:                                  # kalau jenis kelas yg ada di node sisa satu, stop
            return True
        if self.max_depth is not None and depth >= self.max_depth:  # kalau max_depth sudah tercapai, stop
            return True
        if y.size < self.min_samples_split:                         # kalau jumlah sample kurang dari 2 (gabisa displit lg), stop
            return True
        return False

    # menghitung satu impurity (sesuai criterion) untuk banyak node sekaligus. c berbentuk jumlah kandidat x jumlah kelas, tiap baris adalah jumlah kelas di satu anak hipotetis
    def impurity_rows(self, c):
        tot = c.sum(axis = 1, keepdims = True)                                                  # ngitung total data di tiap baris kandidat, c adallah matrix array 2d
        p = np.divide(c, tot, out=np.zeros(c.shape, dtype=float), where=tot > 0)                # menghitung proporsi (jumlah kelas c dibagi dengan total barisnya)
        if self.criterion == "gini":                                                            # hitung nilai gini per baris
            return 1.0 - (p ** 2).sum(axis=1)
        return -np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0), axis = 1)    # hitung nilai entropy per baris

    # mencari satu fitur/kolom dan treshold terbaik untuk splitting node
    def best_split(self, X, y, counts):
        n, k = y.size, len(self.classes)    # n = total baris data di node sekarang, k = total kelas target
        parent = self.impurity(counts)      # parent = nilai impurity sebelum splitting
        msl = self.min_samples_leaf
        best = None                         # wadah untuk store objek split terbaik sekarang
        for j in range(X.shape[1]):         # coba setiap fitur/kolom
            col = X[:, j]                   
            nan = np.isnan(col)             # nan = penanda baris mana di kolom tsb yang kosong
            cn = np.bincount(y[nan], minlength=k).astype(float) # hitung jumlah kelas khusus untuk data yang bernilai nan
            v, yy = col[~nan], y[~nan]      # v = valid, ga kosong. yy = pasangan target jawaban (y) khusus baris2 yang valid
            if v.size < 2:                  # kalau data yg valid kurang dari 2, kolom gabisa displit
                continue
            total = np.bincount(yy, minlength=k).astype(float)      # jumlah tiap kelas di tiap baris yg valid
            if self.is_categorical[j]:             
                vals = np.unique(v)
                cl = np.array([np.bincount(yy[v == u], minlength=k) for u in vals], dtype=float)    # tiap baris cl = jumlah tiap kelas di sisi kiri
                thr = vals                                                                          # ambang nilai kategori
            else:
                order = np.argsort(v, kind="stable")                                                # kandidat titik tengah antara dua nilai kontinu
                v, yy = v[order], yy[order]                                                         # urutkna nilai dan labelnya
                onehot = np.zeros((v.size, k)); onehot[np.arange(v.size), yy] = 1.0                 # tiap baris kelasnya ditandai 1
                cl_all = np.cumsum(onehot, axis=0)[:-1]                                             # isi sisi kiri kalau dipotong setelah posisi i
                ok = v[1:] != v[:-1]                                                                # :-1 -> buang potongan setelah data terakhir (kanan kosong)    
                cl = cl_all[ok]                                                                     # potongan sah hanya di antara 2 nilai yang berbeda
                thr = (v[1:][ok] + v[:-1][ok]) / 2                                                  # ambang = titik tengah antara 2 nilai        
            if cl.shape[0] == 0:                                                                    # tidak ada kandidat? lanjut fitur berikutnya
                continue
            cr = total - cl                                                                         # jumlah tiap kelas di sisi kanan
            for nan_left in (True, False):                                                          # coba kirim baris nan ke kiri lalu ke kanan    
                L = cl + cn if nan_left else cl                                                     # sisi kiri (+ nan kalau ikut kiri)    
                R = cr if nan_left else cr + cn                                                     # sisi kanan (+nan kalau ikut kanan)
                nl, nr = L.sum(axis = 1), R.sum(axis=1)                                             # jumlah baris di tiap sisi per kandidat
                w = (nl * self.impurity_rows(L) + nr * self.impurity_rows(R)) / n                   # gabungan impurity = rata2 impurity kiri dan kanan        
                w = np.where((nl >= msl) & (nr >= msl), w, np.inf)                                  # buat kandidat yg melanggar min_samples_leaf    
                i = int(np.argmin(w))                                                               # kandidat dengan impurity gabungan terendah
                gain = parent - w[i]
                if np.isfinite(w[i]) and (best is None or gain > best.gain):
                    best = Split(j, float(thr[i]), self.is_categorical[j], nan_left, float(gain))
        return best

    @staticmethod
    # penentu arah apakah baris data harus belok ke kiri atau kanan
    def go_left(col, split):
        nan = np.isnan(col)                         # cek elemen mana saja di array col yg nan
        if split.is_categorical:                    # jika fitur kategorikal, cek apakah nilainya persis dengan treshold. kalau iya, data ditaro di kiri
            left = col == split.value
        else:   
            left = col <= split.value               # jika fitur numerik, cek apakh nlainya kecil atau sama dengan treshold, kalau iya, data ditaro di kiri
        return np.where(nan, split.nan_left, left)  # gabungin hasil pengecekan aturan dengan penanganan data nan. kalau data nan, arahnya lgsg ngiut keputusan split.nn_left yang dipelajari saat training

    # menelusuri pohon dari root sampai leaf
    def traverse(self, row):
        node = self.root                                                        # mulai dari root
        while not node.is_leaf:                                                 # selma node bukan leaf, terus jelajah ke bawah
            s = node.split                                                      # baca aturan splitting di node tersebut
            go_left = self.go_left(row[s.feature:s.feature + 1], s)[0]          # ambil nilai fitur baris ini sebagai array 1 elemen supaya bisa dipakai go_left, lalu ambil hasilnya (true=ke kiri, false=ke kanan)
            node = node.left if go_left else node.right                         # pindah ke node anak kiri kalau true, kalau false ke kanan   
        return node

    @staticmethod
    # untuk menyeragamkan format input (dataframe)
    def ensure_df(X):
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(np.asarray(X))

    #
    def to_array(self, X):
        cols = []                                                           # list kosong untuk nmpung kolom yang sudah diubah jadi matriks array
        for i, name in enumerate(self.feature_names):                       # melakukn looping based on urutan nama kolom yang sudah disimpan saat fit()
            col = X[name]                                                   # mengambil satu kolom df
            if self.is_categorical[i]:                                      
                col = col.astype(object).map(self.categorical_mapping[i])   # kalau kolom i  kategorikal, fungsi map bakal nuker teks tsb jadi kode angka sesuai dict categorical_mapping
            cols.append(col.to_numpy(dtype=float))                          # ubah kolom jadi arra 1 dimensi
        return np.column_stack(cols)                                        # gabungkan semua array kolom 1 dimensi di cols berdampingan (kiri kanan) menjadi satu matriks 2 dimensi

    # def VisualizeTree(X):
    #     print("hello world")

    # referensi
    # https://www.kaggle.com/code/egazakharenko/decision-tree-cart-from-scratch-full-tutorial
    # https://github.com/egaoharu-kensei/ML-algorithms-from-scratch.-Course-for-beginners/blob/main/Notebooks%20%5Beng%5D/ML-algorithms%20from%20scratch/07%29%20Decision%20Tree%20%28CART%29.ipynb