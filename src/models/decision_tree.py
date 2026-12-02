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

