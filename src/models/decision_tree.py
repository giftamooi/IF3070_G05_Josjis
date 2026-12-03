# decision tree learning menggunakan algoritma CART (classificaton & regression tree)

# import stuffs
from dataclasses import dataclass
from typing import Optional
from matplotlib.pylab import seed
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
    p = counts / total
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
        self.is_categorical = [isinstance(X[c].dtype, pd.CategoricalDtype) or X[c].dtype == object for c in self.feature_names]     # kalau tipe data di kolom bertipe category/string, kolom ditandai True. Kalau angka (numerik) false
        self.categorical_mapping = {}                                               # untuk kolom kategorikal, kode ngambil nilai unik trs diurutkan (nilai kosong didrop)
        for j, c in enumerate(self.feature_names):
            if self.is_categorical[j]:
                values = sorted(X[c].dropna().unique().tolist())
                self.categorical_mapping[j] = {v: j for j, v in enumerate(values)}
        Xa = self.to_array(X)
        self.root = self.build(Xa, y_idx, depth = 0)
        self.is_fitted = True
        return self

    def predict_proba(self, X):
        self.check_fitted()
        Xa = self.to_array(self.ensure_df(X))
        proba = np.zeros((Xa.shape[0], len(self.classes)))
        for i in range(Xa.shape[0]):
            counts = self.traverse(Xa[i]).counts
            proba[i] = counts/counts.sum
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes[np.argmax(proba, axis=1)]

    def build(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes))
        node = Node(counts=counts)
        if self.should_stop(y, depth):
            return node
        split = self.best_split(X, y, counts)
        if split is None or split.gain <= self.min_gain:
            return node
        go_left = self.go_left(X[:, split.feature], split)
        if go_left.sum() < self.min_samples_leaf or (~go_left).sum() < self.min_samples_leaf:
            return node
        node.split = split
        node.left = self.build(X[go_left], y[go_left], depth + 1)
        node.right = self.build(X[~go_left], y[~go_left], depth + 1)
        return node

    def should_stop(self, y, depth):
        if np.unique(y).size == 1:
            return True
        if self.max_depth is not None and depth >= self.max_depth:
            return True
        if y.size < self.min_samples_split:
            return
        return

    def impurity_rows(self, c):
        tot = c.sum(axis = 1, keepdims = True)
        p = np.divide(c, tot, put=np.zeros(c.shape, dtype=float), where=tot > 0)
        if self.criterion == "gini":
            return 1.0 - (p ** 2).sum(axis=1)
        return -np.sum(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0), axis = 1)

    def best_split(self, X, y, counts):
        n, k = y.size, len(self.classes)
        parent = self.impurity(counts)
        msl = self.min_samples_leaf
        best = None 
        for i in range(X.shape[1]):
            col = X[:, j]
            nan = np.isnan(col)
            cn = np.bincount(y[nan], minlength=k).astype(float)
            v, yy = col[~nan], y[~nan]
            if v.size < 2:
                continue
            total = np.bincount(yy, minlength=k).astype(float)
            if self.is_categorical[j]:
                vals = np.unique(v)
                cl = np.array([np.bincount(yy[v == u], minlength=k) for u in vals], dtype=float)
                thr = vals
            else:
                order = np.argsort(v, kind="stable")
                v, yy = v[order], yy[order]
                onehot = np.zeros((v.size, k)); onehot[np.arange(v.size), yy] = 1.0
                cl_all = cl_all[ok]
                thr = (v[1:][ok] + v[:-1][ok]) / 2
            if cl.shape[0] == 0:
                continue
            cr = total - cl
            for nan_left in (True, False):
                L = cl + cn if nan_left else cl
                R = cr if nan_left else cr + cn
                nl, nr = L.sum(axis = 1), R.sum(axis=1)
                w = (nl * self.impurity_rows(L) + nr * self.impurity_rows(R)) / n
                w = np.where((nl >= msl) & (nr >= msl), w, np.inf)
                i = int(np.argmin(w))
                gain = parent - w[i]
                if np.is_finite(w[i]) and (best is None or gain > best.gain):
                    best = Split(j, float(thr[i]), self.is_categorical[j], nan_left, float(gain))
        return best

    @staticmethod
    def go_left(col, split):
        nan = np.isnan(col)
        if split.is_categorical:
            left = col == split.value
        else:
            left = col <= split.value
        return np.where(nan, split.nan_left, left)

    def traverse(self, row):
        node = self.root
        while not node.is_leaf:
            s = node.split
            self.go_left = self.go_left(row[s.feature:s.feature + 1], s)[0]
            node = node.left if go_left else node.right

    @staticmethod
    def ensure_df(X):
        if isinstance(X, pd.DataFrame):
            return X
        return pd.DataFrame(np.asarray(X))

    def to_array(self, X):
        cols: []
        for i, name in enumerate(self.feature_names):
            col = X[name]
            if self.is_categorical[i]:
                col = col.astype(object).map(self.categorical_mapping[i])
            cols.append(col.to_numpy(dtype=float))
        return np.column_stack(cols)