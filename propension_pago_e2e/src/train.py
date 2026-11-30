from datetime import datetime
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from src.features import agregar_features_basicas


def entrenar_y_guardar_modelo(
    df_hist: pd.DataFrame,
    num_cols_fe: list,
    cat_cols: list,
    cols_modelo_fe: list,
    target_col: str = "var_rpta_alt",
    umbral_optimo: float = 0.360,
    artifacts_dir: Path = Path("propension_pago_e2e/artifacts/models"),
) -> Path:
    df_prep = df_hist.dropna(subset=[target_col]).copy()

    for c in cat_cols:
        if c in df_prep.columns:
            df_prep[c] = df_prep[c].fillna("SIN_DATO").astype(str)
        else:
            df_prep[c] = "SIN_DATO"

    df_fe = agregar_features_basicas(df_prep)

    for c in num_cols_fe:
        if c in df_fe.columns:
            df_fe[c] = pd.to_numeric(df_fe[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            df_fe[c] = np.nan

    y = df_fe[target_col].astype(int).values

    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols_fe),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="constant", fill_value="SIN_DATO")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ]
    )

    modelo = Pipeline([
        ("pre", pre),
        ("clf", HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_depth=8,
            min_samples_leaf=50,
            random_state=42,
        )),
    ])

    modelo.fit(df_fe[cols_modelo_fe], y)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ruta_modelo = artifacts_dir / "modelo_mas_profundo_v1.joblib"
    ruta_meta = artifacts_dir / "modelo_mas_profundo_v1_meta.json"

    joblib.dump(modelo, ruta_modelo)

    metadata = {
        "model_name": "mas_profundo",
        "version": "v1",
        "trained_at": datetime.now().isoformat(),
        "n_rows": int(len(df_fe)),
        "n_features": int(len(cols_modelo_fe)),
        "threshold": float(umbral_optimo),
        "num_cols_fe": list(num_cols_fe),
        "cat_cols": list(cat_cols),
        "cols_modelo_fe": list(cols_modelo_fe),
        "hyperparams": {
            "max_iter": 180,
            "learning_rate": 0.05,
            "max_depth": 8,
            "min_samples_leaf": 50,
            "random_state": 42,
        },
    }
    ruta_meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modelo guardado en: {ruta_modelo}")
    print(f"Metadatos guardados en: {ruta_meta}")
    return ruta_modelo
