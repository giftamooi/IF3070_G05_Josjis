# phishing preprocessor

import numpy as np
import pandas as pd

class PhishingPreprocessor:
    def __init__(self, target_col="target", id_col="id"):
        self.target_col = target_col
        self.id_col = id_col
        self.sentinel_cols = ["usia_domain", "durasi_registrasi_domain", "lalu_lintas_web", "peringkat_halaman"]
        self.flag_cols = ["usia_domain"]
        self.is_fitted = False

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
        self.is_fitted = True
        return self

    def _impute(self, new):
        new = new.fillna(self.fill_values_)
        return new

    def _log(self, new):
        newer = new.copy()
        newer[self.log_cols] = np.log1p(newer[self.log_cols])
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
        data = data[self.feature_cols]
        return data.to_numpy(dtype=float)

    def transform_tree(self, df):
        if not self.is_fitted:
            raise RuntimeError("Panggil fit() gang baru transform_tree()")
        data = self._clean(df)[self.feature_cols].copy()
        for c in self.binary_cols:
            if c in data.columns:
                data[c] = data[c].astype("category")
        return data

    def get_feature_names(self):
        return list(self.feature_cols)