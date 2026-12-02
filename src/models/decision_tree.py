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
    return 1.0 - np.sum(p ** 2)

# fungsi untuk ngitung entropy
def entropy(counts):
    total = sum(counts)
    if total == 0:
        return 0.0
    p = counts / total
    return -np.sum(p * np.log2(p))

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
    split: Optional[Split] = None   # nyimpan objek split yang dipakai untuk membagi node. kalau none, bearti gada splitting
    left: Optional["Node"] = None   # refer ke node anak di kiri
    right: Optional["Node"] = None  # refer ke node anak di kanan

    @property
    # helper buat cek apakah node ini leaf ato bukan. kalau leaf, berarti split = none
    def is_leaf(self):
        return self.split is None