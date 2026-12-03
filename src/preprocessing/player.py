from numbers import Integral

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


class PlayerPreprocessor(BaseEstimator, TransformerMixin):
    CATEGORICAL_COLS = [
        "posisi_utama",
        "kaki_dominan",
        "tipe_badan"
    ]

    FINANCIAL_COLS = [
        "nilai_pasar",
        "gaji",
        "klausul_pelepasan"
    ]

    SKILL_COLS = (
        "umpan_silang",
        "penyelesaian",
        "akurasi_sundulan",
        "umpan_pendek",
        "tendangan_voli",
        "skill_dribel",
        "lengkung_bola",
        "akurasi_tendangan_bebas",
        "umpan_panjang",
        "kontrol_bola",
        "akselerasi",
        "kecepatan_sprint",
        "kelincahan",
        "reaksi",
        "keseimbangan",
        "kekuatan_tembakan",
        "lompatan",
        "stamina",
        "kekuatan",
        "tembakan_jarak_jauh",
        "agresivitas",
        "intersepsi",
        "posisi_mental",
        "visi",
        "penalti",
        "ketenangan",
        "kesadaran_menjaga",
        "tekel_berdiri",
        "tekel_meluncur",
        "kiper_menyelam",
        "kiper_menangkap",
        "kiper_menendang",
        "kiper_posisi",
        "kiper_refleks",
    )

    WIDE_POSITIONS = {
        "Bek Kiri": "Bek Sayap",
        "Bek Kanan": "Bek Sayap",
        "Gelandang Kiri": "Gelandang Sayap",
        "Gelandang Kanan": "Gelandang Sayap",
        "Penyerang Sayap Kiri": "Penyerang Sayap",
        "Penyerang Sayap Kanan": "Penyerang Sayap",
    }

    use_position_interactions = False
    numeric_top_k = None
    refine_position_features = False
    unknown_neighbors = 0

    def __init__(
        self,
        use_log=True,
        use_position_interactions=False,
        numeric_top_k=None,
        refine_position_features=False,
        unknown_neighbors=0,
    ):
        self.use_log = use_log
        self.use_position_interactions = use_position_interactions
        self.numeric_top_k = numeric_top_k
        self.refine_position_features = refine_position_features
        self.unknown_neighbors = unknown_neighbors

    def fit(self, X, y=None):
        raw_columns = list(X.columns)
        self.selected_features_ = raw_columns.copy()
        self.feature_scores_ = None

        if self.numeric_top_k is not None:
            if not isinstance(self.numeric_top_k, Integral) or self.numeric_top_k < 1:
                raise ValueError("numeric_top_k harus bilangan bulat positif")

            if y is None:
                raise ValueError("y tidak boleh None")

            # pakai pearson
            candidates = [
                col for col in X.select_dtypes(include="number").columns
                if col not in self.FINANCIAL_COLS and not col.startswith("kiper_")
            ]

            target = pd.Series(
                np.asarray(y, dtype=float).reshape(-1),
                index=X.index
            )
            self.feature_scores_ = (
                X[candidates].corrwith(target).abs().dropna()
                .sort_values(ascending=False, kind="stable")
            )

            top_features = self.feature_scores_.head(self.numeric_top_k).index
            self.selected_features_ = [
                col for col in raw_columns if col not in candidates or col in top_features
            ]

        if self.use_position_interactions:
            positions = self._interaction_positions(X)
            self.positions_ = np.unique(positions)
            X = self._add_features(X)

        extra_features = [col for col in X if col not in raw_columns]
        special_columns = self.CATEGORICAL_COLS + self.FINANCIAL_COLS

        numerical_cols = [
            col for col in self.selected_features_ + extra_features if col not in special_columns
        ]

        # median utk numerik kosong, trs standardisasi
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        financial_steps = [("imputer", SimpleImputer(strategy="median"))]

        if self.use_log:
            # log utk mengecilkan skala finansial
            # https://library.virginia.edu/data/articles/interpreting-log-transformations-in-a-linear-model
            financial_steps.append(("log", FunctionTransformer(np.log1p)))

        financial_steps.append(("scaler", StandardScaler()))
        financial_pipeline = Pipeline(financial_steps)

        # one-hot encoder 
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])

        # gabung pipeline
        self.preprocessor_ = ColumnTransformer([
            ("numeric", numeric_pipeline, numerical_cols),
            ("financial", financial_pipeline, self.FINANCIAL_COLS),
            ("categorical", categorical_pipeline, self.CATEGORICAL_COLS),
        ])

        self.preprocessor_.fit(X, y)

        if self.use_position_interactions and self.unknown_neighbors:
            if not isinstance(self.unknown_neighbors, Integral) or self.unknown_neighbors < 1:
                raise ValueError("unknown_neighbors harus bulat positif")

            numeric_names = self.preprocessor_.named_transformers_["numeric"].get_feature_names_out()
            self.profile_columns_ = [
                i for i,
                col in enumerate(numeric_names) if col in self.SKILL_COLS
            ]

            known = positions != "Unknown"
            prepared = self.preprocessor_.transform(X)
            self.known_profiles_ = prepared[known][:, self.profile_columns_]
            self.known_profile_positions_ = positions[known]

        return self

    def transform(self, X):
        if not self.use_position_interactions:
            return self.preprocessor_.transform(X)

        features = self.preprocessor_.transform(self._add_features(X))
        positions = self._interaction_positions(X)
        unknown = positions == "Unknown"
        neighbors = None

        if self.unknown_neighbors and unknown.any():
            neighbors = self._nearby_positions(features[unknown])

        # 
        rows, columns = features.shape
        result = np.empty((rows, columns * (len(self.positions_) + 1)))
        result[:, :columns] = features

        for index, position in enumerate(self.positions_, 1):
            indicator = (positions == position).astype(float)
            if neighbors is not None and position != "Unknown":
                indicator[unknown] = (neighbors == position).mean(axis=1)

            block = result[:, index * columns:(index + 1) * columns]
            np.multiply(features, indicator[:, None], out=block)

            if self.refine_position_features and position == "Unknown":
                block *= 0.5

        return result

    def _nearby_positions(self, features):
        # compare jarak euclidean pada atribut yang sudah distandardisasi
        if not self.profile_columns_ or not len(self.known_profiles_):
            return None

        profiles = features[:, self.profile_columns_]
        known = self.known_profiles_
        
        # euclidean distance untuk mencari x pemain dengan profil kemampuan paling mirip
        distances = (profiles ** 2).sum(axis=1, keepdims=True) + (known ** 2).sum(axis=1)
        distances -= 2 * (profiles @ known.T)

        k = min(self.unknown_neighbors, len(known))
        indices = np.argpartition(distances, k - 1, axis=1)[:, :k]

        return self.known_profile_positions_[indices]

    def _interaction_positions(self, X):
        positions = X["posisi_utama"].fillna("Unknown")

        # gabungkan posisi yang mirip
        if self.refine_position_features:
            positions = positions.replace(self.WIDE_POSITIONS)

        return positions.to_numpy()

    def _add_features(self, X):
        X = X.copy()

        for col in self.FINANCIAL_COLS:
            X[f"{col}_missing"] = X[col].isna().astype(float)
            X[f"{col}_zero"] = X[col].eq(0).astype(float)

        missing_cols = (
            "posisi_utama",
            "tipe_badan",
            "akselerasi",
            "kiper_refleks",
            "kiper_posisi",
        )

        for col in missing_cols:
            X[f"{col}_missing"] = X[col].isna().astype(float)

        if self.refine_position_features:
            # imputasi atribut kosong diisi dari atribut terkait
            keeper_average = X[[
                "kiper_menyelam",
                "kiper_menangkap",
                "kiper_menendang"
            ]].mean(axis=1)

            for col in ("kiper_posisi", "kiper_refleks"):
                X[col] = X[col].fillna(keeper_average)

            X["akselerasi"] = X["akselerasi"].fillna(X["kecepatan_sprint"])

        # https://medium.com/data-science/piecewise-linear-regression-model-what-is-it-and-when-can-we-use-it-93286cfee452
        for age in (20, 24, 28, 32):
            X[f"usia_di_atas_{age}"] = (X["usia"] - age).clip(lower=0)

        # cumulative encoding karena data ordinal
        for level in (2, 3, 4, 5):
            X[f"reputasi_{level}"] = X["reputasi_internasional"].ge(level).astype(float)

        # seberapa besar klausul pelepasan seorang pemain dibandingkan nilai pasar
        X["rasio_klausul_nilai"] = (
            np.log1p(X["klausul_pelepasan"]) - np.log1p(X["nilai_pasar"])
        )

        return X
