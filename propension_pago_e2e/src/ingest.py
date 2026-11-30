import numpy as np
import pandas as pd
from src.dates import a_yyyymm, mes_anterior_yyyymm

LLAVES_OBLIG = ["nit_enmascarado", "num_oblig_orig_enmascarado", "num_oblig_enmascarado"]


def construir_dataset_t_menos_1(
    df_base: pd.DataFrame,
    prob: pd.DataFrame,
    pagos: pd.DataFrame,
    cli: pd.DataFrame,
    col_fecha_base: str = "fecha_var_rpta_alt",
) -> pd.DataFrame:
    out = df_base.copy()
    out["_fila_orig"] = np.arange(len(out))
    out["ym_rpta"] = a_yyyymm(out[col_fecha_base]).astype("Int64")
    out["ym_prev"] = out["ym_rpta"].apply(
        lambda x: mes_anterior_yyyymm(int(x)) if pd.notna(x) else pd.NA
    ).astype("Int64")

    for k in LLAVES_OBLIG:
        out[k] = out[k].astype(str).str.strip()

    prob_prep = prob.copy()
    col_ym_prob = next((c for c in ["ym", "periodo", "fecha_corte"] if c in prob_prep.columns), None)
    prob_prep["ym_prob"] = a_yyyymm(prob_prep[col_ym_prob]).astype("Int64")
    llaves_prob = [c for c in LLAVES_OBLIG if c in prob_prep.columns]
    for k in llaves_prob:
        prob_prep[k] = prob_prep[k].astype(str).str.strip()

    cols_prob_extra = [
        c for c in prob_prep.columns
        if c not in llaves_prob and c not in {col_ym_prob, "ym_prob"} and c not in out.columns
    ]
    prob_clean = (
        prob_prep.dropna(subset=llaves_prob + ["ym_prob"])
        .sort_values("ym_prob")
        .drop_duplicates(subset=llaves_prob + ["ym_prob"], keep="last")
    )
    out = out.merge(
        prob_clean[llaves_prob + ["ym_prob"] + cols_prob_extra],
        left_on=llaves_prob + ["ym_prev"],
        right_on=llaves_prob + ["ym_prob"],
        how="left",
    ).drop(columns=["ym_prob"], errors="ignore")

    pagos_prep = pagos.copy()
    col_fecha_pagos = next((c for c in ["fecha_corte", "ym", "periodo"] if c in pagos_prep.columns), None)
    pagos_prep["ym_corte"] = a_yyyymm(pagos_prep[col_fecha_pagos]).astype("Int64")
    llaves_pagos = [c for c in ["nit_enmascarado", "num_oblig_enmascarado"] if c in pagos_prep.columns]
    for k in llaves_pagos:
        pagos_prep[k] = pagos_prep[k].astype(str).str.strip()

    cols_pagos_extra = [
        c for c in pagos_prep.columns
        if c not in llaves_pagos + [col_fecha_pagos, "ym_corte"] and c not in out.columns
    ]
    sort_pagos = [c for c in [col_fecha_pagos, "ym_corte"] if c in pagos_prep.columns]
    pagos_clean = (
        pagos_prep.dropna(subset=llaves_pagos + ["ym_corte"])
        .sort_values(sort_pagos)
        .drop_duplicates(subset=llaves_pagos + ["ym_corte"], keep="last")
    )
    out = out.merge(
        pagos_clean[llaves_pagos + ["ym_corte"] + cols_pagos_extra],
        left_on=llaves_pagos + ["ym_prev"],
        right_on=llaves_pagos + ["ym_corte"],
        how="left",
    ).drop(columns=["ym_corte"], errors="ignore")

    cli_prep = cli.copy()
    if "nit_enmascarado" in cli_prep.columns:
        cli_prep["nit_enmascarado"] = cli_prep["nit_enmascarado"].astype(str).str.strip()
    col_ym_cli = next((c for c in ["ym", "periodo", "fecha_corte"] if c in cli_prep.columns), None)

    if col_ym_cli is not None and "nit_enmascarado" in cli_prep.columns:
        cli_prep["ym_cli"] = a_yyyymm(cli_prep[col_ym_cli])
        cli_prep = cli_prep.dropna(subset=["nit_enmascarado", "ym_cli"]).copy()
        cli_prep["ym_cli_int"] = cli_prep["ym_cli"].astype(np.int64)
        cli_prep = cli_prep.sort_values(["ym_cli_int", "nit_enmascarado"]).reset_index(drop=True)

        pares = (
            out[["nit_enmascarado", "ym_prev"]]
            .dropna(subset=["nit_enmascarado", "ym_prev"])
            .drop_duplicates()
            .copy()
        )
        pares["ym_prev_int"] = pares["ym_prev"].astype(np.int64)
        pares = pares.sort_values(["ym_prev_int", "nit_enmascarado"]).reset_index(drop=True)

        asof_cli = pd.merge_asof(
            pares,
            cli_prep,
            left_on="ym_prev_int",
            right_on="ym_cli_int",
            by="nit_enmascarado",
            direction="backward",
        )
        cols_cli_extra = [
            c for c in cli_prep.columns
            if c not in {"nit_enmascarado", "ym_cli", "ym_cli_int", col_ym_cli} and c not in out.columns
        ]
        asof_limpio = asof_cli[["nit_enmascarado", "ym_prev"] + cols_cli_extra].drop_duplicates(
            subset=["nit_enmascarado", "ym_prev"]
        )
        out = out.merge(asof_limpio, on=["nit_enmascarado", "ym_prev"], how="left")
    else:
        cols_cli_extra = [c for c in cli_prep.columns if c != "nit_enmascarado" and c not in out.columns]
        cli_dedup = cli_prep[["nit_enmascarado"] + cols_cli_extra].drop_duplicates(subset=["nit_enmascarado"])
        out = out.merge(cli_dedup, on="nit_enmascarado", how="left")

    out = out.sort_values("_fila_orig").drop(columns=["_fila_orig"]).reset_index(drop=True)
    assert len(out) == len(df_base), "Error de integridad: cambio el numero de filas."
    return out
