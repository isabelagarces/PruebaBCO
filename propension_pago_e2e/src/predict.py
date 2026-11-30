import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.features import agregar_features_basicas
from src.validate import validar_submission


def puntuar_base(
    df_cruzado_t1: pd.DataFrame,
    ruta_modelo: Path = Path("propension_pago_e2e/artifacts/models/modelo_mas_profundo_v1.joblib"),
    ruta_meta: Path = Path("propension_pago_e2e/artifacts/models/modelo_mas_profundo_v1_meta.json"),
    sample_client_frac: float | None = 0.30,
    random_state: int = 42,
    ruta_salida_csv: Path | None = Path("propension_pago_e2e/outputs/submission_oot_202401_30pct.csv"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    modelo = joblib.load(ruta_modelo)
    meta = json.loads(ruta_meta.read_text(encoding="utf-8"))

    num_cols_fe = meta["num_cols_fe"]
    cat_cols = meta["cat_cols"]
    cols_modelo_fe = meta["cols_modelo_fe"]
    umbral = float(meta["threshold"])

    df_work = df_cruzado_t1.copy()

    if sample_client_frac is not None:
        rng = np.random.RandomState(random_state)
        nits = df_work["nit_enmascarado"].dropna().astype(str).str.strip().unique()
        n_sel = int(np.floor(sample_client_frac * len(nits)))
        nits_sel = set(rng.choice(nits, size=n_sel, replace=False))
        df_work = df_work[df_work["nit_enmascarado"].astype(str).str.strip().isin(nits_sel)].copy()

    for c in cat_cols:
        if c in df_work.columns:
            df_work[c] = df_work[c].fillna("SIN_DATO").astype(str)
        else:
            df_work[c] = "SIN_DATO"

    df_fe = agregar_features_basicas(df_work)

    for c in num_cols_fe:
        if c in df_fe.columns:
            df_fe[c] = pd.to_numeric(df_fe[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            df_fe[c] = np.nan

    probs = modelo.predict_proba(df_fe[cols_modelo_fe])[:, 1]
    preds = (probs >= umbral).astype(int)

    df_fe["ID"] = (
        df_fe["nit_enmascarado"].astype(str).str.strip()
        + "#"
        + df_fe["num_oblig_orig_enmascarado"].astype(str).str.strip()
        + "#"
        + df_fe["num_oblig_enmascarado"].astype(str).str.strip()
    )
    df_fe["prob_propension_pred"] = probs
    df_fe["var_rpta_alt"] = preds

    df_negocio = df_fe[["ID", "nit_enmascarado", "num_oblig_orig_enmascarado", "num_oblig_enmascarado", "prob_propension_pred", "var_rpta_alt"]].copy()
    df_sub = df_fe[["ID", "var_rpta_alt"]].copy()

    validar_submission(df_sub)

    if ruta_salida_csv is not None:
        ruta_salida_csv.parent.mkdir(parents=True, exist_ok=True)
        df_sub.to_csv(ruta_salida_csv, index=False)
        print(f"Sumision validada y exportada en: {ruta_salida_csv}")

    print(f"Registros puntuados: {len(df_sub):,} | Tasa var_rpta_alt=1: {df_sub['var_rpta_alt'].mean():.4%}")
    return df_sub, df_negocio
