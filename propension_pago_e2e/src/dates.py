import numpy as np
import pandas as pd


def mes_anterior_yyyymm(yyyymm: int) -> int:
    anio, mes = divmod(int(yyyymm), 100)
    if mes == 1:
        return (anio - 1) * 100 + 12
    return anio * 100 + (mes - 1)


def a_yyyymm(serie: pd.Series) -> pd.Series:
    nums = pd.to_numeric(serie, errors="coerce")
    return nums.apply(
        lambda x: np.nan
        if pd.isna(x)
        else (int(x) // 100 if int(x) >= 10_000_000 else int(x))
    )
