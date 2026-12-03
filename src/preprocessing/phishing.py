# phishing preprocessor

import numpy as np
import pandas as pd

def mutual_information(x, y, n_bins=10, max_disctrete=30):
    if x.nunique() > max_disctrete:
        x = pd.qcut(x, q=n_bins, duplicates="drop")
    p_xy = pd.crosstab(x, y, normalize="all").to_numpy()
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mask = p_xy > 0
    return (p_xy[mask] * np.log(p_xy[mask] / (p_x @ p_y)[mask])).sum()

class PhishingPreprocessor:
    def __init__(self, target_col="target", id_col="id", n_features=None, n_components=None):
        self.target_col = target_col
        self.id_col = id_col
        self.sentinel_cols = ["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web", "peringkat_halaman"]
        self.flag_cols = ["usia_domain"]
        self.is_fitted = False
        self.n_features = n_features
        self.n_components = n_components

    def _clean(self, df):
        new = df.drop(columns=[self.id_col, self.target_col], errors="ignore").copy()
        for c in self.sentinel_cols:
            if c in new.columns:
                new[c] = new[c].replace(-1, np.nan)
            
        for c in self.flag_cols:
            if c in new.columns:
                new[f"{c}_tidak_diketahui"] = new[c].isna().astype(int)

        return new

    def fit(self, df):
        cleaned = self._clean(df)

        self.binary_cols = [c for c in cleaned.columns if set(cleaned[c].dropna().unique()) <= {0, 1}]
        self.numeric_cols = [c for c in cleaned.columns if c not in self.binary_cols] 

        self.fill_values_= cleaned[self.numeric_cols].median()
        self.fill_values_ = pd.concat([self.fill_values_, cleaned[self.binary_cols].mode().iloc[0]])

        imputed = self._impute(cleaned)
        skew = imputed[self.numeric_cols].skew()
        self.log_cols = [c for c in self.numeric_cols if skew[c] > 1 and imputed[c].min() >= 0]

        logged = self._log(imputed)

        self.mean = logged.mean()
        self.std = logged.std(ddof=0).replace(0, 1)

        y = df[self.target_col]
        corr = logged.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        pair = upper.stack()
        pair = pair[pair > 0.95]

        corr_target = logged.corrwith(y).abs()
        self.redundant_cols = []
        for (a, b), r in pair.items():
            weaker = a if corr_target[a] < corr_target[b] else b
            if weaker not in self.redundant_cols:
                self.redundant_cols.append(weaker)

        self.feature_cols = [c for c in logged.columns if c not in self.redundant_cols]
        self.mi_scores = pd.Series({c: mutual_information(logged[c], y) for c in self.feature_cols})
        self.mi_scores = self.mi_scores.sort_values(ascending=False)
        
        if self.n_features is not None:
            self.feature_cols = self.mi_scores.index[:self.n_features].tolist()

        self.components = None
        if self.n_components is not None:
            N = self._scale(logged)[self.feature_cols].to_numpy(dtype=float)
            self.pca_mean = N.mean(axis = 0)
            _, M, Vt = np.linalg.svd(N - self.pca_mean, full_matrices = False)

            self.explained_variance_ratio = M ** 2 / (M ** 2).sum()

            if isinstance(self.n_components, float):
                cumulative = np.cumsum(self.explained_variance_ratio)
                l = int(np.searchsorted(cumulative, self.n_components) + 1)

            else:
                l = int(self.n_components)

            self.components = Vt[:l]
        
        self.is_fitted = True
        return self

    def _impute(self, new):
        new = new.fillna(self.fill_values_)
        return new

    def _log(self, new):
        newer = new.copy()
        newer[self.log_cols] = np.log1p(newer[self.log_cols].clip(lower=0))
        return newer

    def _scale(self, new):
        return (new - self.mean) / self.std

    def transform(self, df):
        if not self.is_fitted:
            raise RuntimeError("Panggil fit() gang baru transform()")
        data = self._clean(df)
        data = self._impute(data)
        data = self._log(data)
        data = self._scale(data)
        data = data[self.feature_cols].to_numpy(dtype=float)
        if self.components is not None:
            data = (data - self.pca_mean) @ self.components.T
        return data

    def transform_tree(self, df):
        if not self.is_fitted:
            raise RuntimeError("Panggil fit() gang baru transform_tree()")
        data = self._clean(df)[self.feature_cols].copy()
        for c in self.binary_cols:
            if c in data.columns:
                data[c] = data[c].astype("category")
        return data

    def get_feature_names(self):
        if self.components is not None:
            return [f"PC{i+1}" for i in range(len(self.components))]
        return list(self.feature_cols)

# referensi yang digunakan
# mutual information = https://en.wikipedia.org/wiki/Mutual_information
# pca = https://en.wikipedia.org/wiki/Principal_component_analysis