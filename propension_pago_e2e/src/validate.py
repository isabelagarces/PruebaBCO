import pandas as pd


def validar_submission(df_sub: pd.DataFrame) -> None:
    cols_req = ["ID", "var_rpta_alt"]
    if list(df_sub.columns) != cols_req:
        raise ValueError(f"Columnas invalidas: {list(df_sub.columns)}. Esperadas: {cols_req}")
    if len(df_sub) == 0:
        raise ValueError("El archivo de sumision esta vacio.")
    if df_sub["ID"].isna().any() or (df_sub["ID"].astype(str).str.strip() == "").any():
        raise ValueError("Existen IDs nulos o vacios en la sumision.")
    if not df_sub["var_rpta_alt"].isin([0, 1]).all():
        raise ValueError("var_rpta_alt debe contener unicamente valores 0 o 1.")
