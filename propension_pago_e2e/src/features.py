import pandas as pd


def agregar_features_basicas(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-6

    if {"pago_total", "valor_cuota_mes"}.issubset(out.columns):
        out["ratio_pago_cuota_prev"] = out["pago_total"] / (out["valor_cuota_mes"].abs() + eps)
        out["dif_pago_cuota_prev"] = out["pago_total"] - out["valor_cuota_mes"]

    if {"valor_cuota_mes", "total_ing"}.issubset(out.columns):
        out["carga_cuota_ingreso"] = out["valor_cuota_mes"].abs() / (out["total_ing"].abs() + eps)

    if {"tot_pasivos", "total_ing"}.issubset(out.columns):
        out["deuda_sobre_ingreso"] = out["tot_pasivos"].abs() / (out["total_ing"].abs() + eps)

    if {"egresos_mes", "total_ing"}.issubset(out.columns):
        out["egresos_sobre_ingreso"] = out["egresos_mes"].abs() / (out["total_ing"].abs() + eps)

    probs_disp = [
        c for c in ["prob_propension", "prob_alrt_temprana", "prob_auto_cura"] if c in out.columns
    ]
    if len(probs_disp) >= 2:
        out["prob_promedio_prev"] = out[probs_disp].mean(axis=1)
        out["prob_max_prev"] = out[probs_disp].max(axis=1)

    return out
