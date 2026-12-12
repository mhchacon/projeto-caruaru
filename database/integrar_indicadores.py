"""
Script de integracao dos indicadores operacionais de Caruaru (2022 a 2026)
a base historica sem excluir registros anteriores (1995 a 2024).
"""

import os
import numpy as np
import pandas as pd


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    caminho_xlsx = os.path.join(base_dir, "Indicadores-Caruaru (1).xlsx")
    caminho_ds = os.path.join(base_dir, "database", "Caruaru_Dataset_Atualizado.csv")
    caminho_mensal = os.path.join(base_dir, "database", "Indicadores_Caruaru_Mensal_2022_2026.csv")
    caminho_anual = os.path.join(base_dir, "database", "Indicadores_Caruaru_Anual_2022_2026.csv")

    df_xl = pd.read_excel(caminho_xlsx)
    df_m = df_xl[df_xl["AM Referência"].astype(str).str.isdigit()].copy()
    df_m["AM_Referencia"] = df_m["AM Referência"].astype(str).str.strip()
    df_m["Ano"] = df_m["AM_Referencia"].str[:4].astype(int)
    df_m["Mes"] = df_m["AM_Referencia"].str[4:6].astype(int)

    col_map_mensal = {
        "Município": "Municipio",
        "Volume Consumido": "Vol_Consumido_m3",
        "Volume Consumido Medido": "Vol_Consumido_Medido_m3",
        "Volume Consumido Não Medido": "Vol_Consumido_Nao_Medido_m3",
        "Volume Consumo Próprio": "Vol_Consumo_Proprio_m3",
        "Volume Consumo Hidrante": "Vol_Consumo_Hidrante_m3",
        "Volume Estouro de Consumo": "Vol_Estouro_Consumo_m3",
        "Ligações Ligado": "Lig_Ligado",
        "Ligações Cortadas Água": "Lig_Cortadas_Agua",
        "Ligações Suprimidas Água": "Lig_Suprimidas_Agua",
        "Ligações Potenciais Água": "Lig_Potenciais_Agua",
        "Ligações Factíveis Água": "Lig_Factiveis_Agua",
        "Ligações Medidas Água": "Lig_Medidas_Agua",
        "Ligações Não Medidas Água": "Lig_Nao_Medidas_Agua",
        "Cons. médio percapita": "Cons_Medio_Percapita",
        "Tarifa Média": "Tarifa_Media",
    }
    df_m = df_m.rename(columns=col_map_mensal)

    num_cols = [
        "Vol_Consumido_m3", "Vol_Consumido_Medido_m3", "Vol_Consumido_Nao_Medido_m3",
        "Vol_Consumo_Proprio_m3", "Vol_Consumo_Hidrante_m3", "Vol_Estouro_Consumo_m3",
        "Lig_Ligado", "Lig_Cortadas_Agua", "Lig_Suprimidas_Agua",
        "Lig_Potenciais_Agua", "Lig_Factiveis_Agua", "Lig_Medidas_Agua",
        "Lig_Nao_Medidas_Agua", "Cons_Medio_Percapita", "Tarifa_Media",
    ]
    for col in num_cols:
        df_m[col] = pd.to_numeric(df_m[col], errors="coerce")

    df_m = df_m.sort_values(["Ano", "Mes"]).reset_index(drop=True)
    df_m["Idx_Micromedicao_pct"] = np.round(
        100.0 * df_m["Vol_Consumido_Medido_m3"] / df_m["Vol_Consumido_m3"], 4
    )
    df_m["Taxa_Corte_pct"] = np.round(
        100.0 * df_m["Lig_Cortadas_Agua"] / (df_m["Lig_Ligado"] + df_m["Lig_Cortadas_Agua"]), 4
    )

    cols_mensal_out = [
        "Municipio", "AM_Referencia", "Ano", "Mes",
        "Vol_Consumido_m3", "Vol_Consumido_Medido_m3", "Vol_Consumido_Nao_Medido_m3",
        "Vol_Consumo_Proprio_m3", "Vol_Consumo_Hidrante_m3", "Vol_Estouro_Consumo_m3",
        "Lig_Ligado", "Lig_Cortadas_Agua", "Lig_Suprimidas_Agua",
        "Lig_Potenciais_Agua", "Lig_Factiveis_Agua", "Lig_Medidas_Agua", "Lig_Nao_Medidas_Agua",
        "Cons_Medio_Percapita", "Idx_Micromedicao_pct", "Taxa_Corte_pct",
    ]
    df_m[cols_mensal_out].to_csv(caminho_mensal, index=False, encoding="utf-8-sig")

    # Fatores empiricos de anualizacao sazonal (proporcao Jan-Ago vs Jan-Dez em 2023-2025)
    vol_cols_m3 = [
        "Vol_Consumido_m3", "Vol_Consumido_Medido_m3", "Vol_Consumido_Nao_Medido_m3",
        "Vol_Consumo_Proprio_m3", "Vol_Consumo_Hidrante_m3", "Vol_Estouro_Consumo_m3",
    ]
    fatores_anuais = {}
    for vc in vol_cols_m3:
        piv = df_m.pivot(index="Mes", columns="Ano", values=vc)
        fatores_anuais[vc] = float(
            np.mean([piv.loc[1:12, y].sum() / piv.loc[1:8, y].sum() for y in [2023, 2024, 2025]])
        )

    agg = df_m.groupby("Ano").agg(
        Meses_Ref_Indicadores=("Mes", "count"),
        Vol_Consumido_Obs_m3=("Vol_Consumido_m3", "sum"),
        Vol_Consumido_Medido_Obs_m3=("Vol_Consumido_Medido_m3", "sum"),
        Vol_Consumido_Nao_Medido_Obs_m3=("Vol_Consumido_Nao_Medido_m3", "sum"),
        Vol_Consumo_Proprio_Obs_m3=("Vol_Consumo_Proprio_m3", "sum"),
        Vol_Consumo_Hidrante_Obs_m3=("Vol_Consumo_Hidrante_m3", "sum"),
        Vol_Estouro_Consumo_Obs_m3=("Vol_Estouro_Consumo_m3", "sum"),
        Lig_Ligado_Media=("Lig_Ligado", "mean"),
        Lig_Cortadas_Media=("Lig_Cortadas_Agua", "mean"),
        Lig_Suprimidas_Media=("Lig_Suprimidas_Agua", "mean"),
        Lig_Potenciais_Media=("Lig_Potenciais_Agua", "mean"),
        Lig_Factiveis_Media=("Lig_Factiveis_Agua", "mean"),
        Lig_Medidas_Agua=("Lig_Medidas_Agua", "last"),
        Lig_Nao_Medidas_Agua=("Lig_Nao_Medidas_Agua", "last"),
    ).reset_index()

    mapa_obs_to_op = {
        "Vol_Consumido_Obs_m3": ("Vol_Consumido_Op", "Vol_Consumido_m3"),
        "Vol_Consumido_Medido_Obs_m3": ("Vol_Consumido_Medido_Op", "Vol_Consumido_Medido_m3"),
        "Vol_Consumido_Nao_Medido_Obs_m3": ("Vol_Consumido_Nao_Medido_Op", "Vol_Consumido_Nao_Medido_m3"),
        "Vol_Consumo_Proprio_Obs_m3": ("Vol_Consumo_Proprio_Op", "Vol_Consumo_Proprio_m3"),
        "Vol_Consumo_Hidrante_Obs_m3": ("Vol_Consumo_Hidrante_Op", "Vol_Consumo_Hidrante_m3"),
        "Vol_Estouro_Consumo_Obs_m3": ("Vol_Estouro_Consumo_Op", "Vol_Estouro_Consumo_m3"),
    }

    for obs_col, (op_col, base_vc) in mapa_obs_to_op.items():
        fator = fatores_anuais[base_vc]
        agg[op_col] = np.round(
            np.where(
                agg["Meses_Ref_Indicadores"] < 12,
                agg[obs_col] * fator / 1000.0,
                agg[obs_col] / 1000.0,
            ),
            2,
        )

    agg["Fator_Anualizacao_Sazonal"] = np.where(
        agg["Meses_Ref_Indicadores"] < 12,
        round(fatores_anuais["Vol_Consumido_m3"], 6),
        1.0,
    )
    agg["Idx_Micromedicao_Op"] = np.round(
        100.0 * agg["Vol_Consumido_Medido_Op"] / agg["Vol_Consumido_Op"], 2
    )
    agg["Taxa_Corte_Agua_pct"] = np.round(
        100.0 * agg["Lig_Cortadas_Media"] / (agg["Lig_Ligado_Media"] + agg["Lig_Cortadas_Media"]), 2
    )
    for col in ["Lig_Ligado_Media", "Lig_Cortadas_Media", "Lig_Suprimidas_Media",
                "Lig_Potenciais_Media", "Lig_Factiveis_Media"]:
        agg[col] = np.round(agg[col], 2)

    agg.to_csv(caminho_anual, index=False, encoding="utf-8-sig")

    # Preservar Integralmente a base 1995-2024 e anexar 2025-2026 e novas colunas
    ds_orig = pd.read_csv(caminho_ds).sort_values("Ano").reset_index(drop=True)
    cols_base = [
        "Ano", "Pop_Total", "Pop_Urbana", "Pop_Rural", "Consumo_per_capita",
        "PIB_per_capita", "Tarifa_residencial", "Area_urbanizada", "Vol_produzido", "Vol_micromedido",
    ]
    ds_orig = ds_orig[cols_base]

    novos_anos = pd.DataFrame({"Ano": [2025, 2026]})
    ds_upd = pd.concat([ds_orig, novos_anos[~novos_anos["Ano"].isin(ds_orig["Ano"])]], ignore_index=True)
    ds_upd = ds_upd.sort_values("Ano").reset_index(drop=True)

    cols_novas = [
        "Vol_Consumido_Op", "Vol_Consumido_Medido_Op", "Vol_Consumido_Nao_Medido_Op",
        "Vol_Consumo_Proprio_Op", "Vol_Consumo_Hidrante_Op", "Vol_Estouro_Consumo_Op",
        "Lig_Ligado_Media", "Lig_Cortadas_Media", "Lig_Suprimidas_Media",
        "Lig_Potenciais_Media", "Lig_Factiveis_Media", "Lig_Medidas_Agua",
        "Lig_Nao_Medidas_Agua", "Idx_Micromedicao_Op", "Taxa_Corte_Agua_pct",
        "Meses_Ref_Indicadores",
    ]
    ds_upd = ds_upd.merge(agg[["Ano"] + cols_novas], on="Ano", how="left")

    mask_micro = ds_upd["Vol_micromedido"].isna() & ds_upd["Vol_Consumido_Medido_Op"].notna()
    ds_upd.loc[mask_micro, "Vol_micromedido"] = ds_upd.loc[mask_micro, "Vol_Consumido_Medido_Op"]

    ds_upd.to_csv(caminho_ds, index=False, encoding="utf-8")
    print(f"Integracao concluida: {len(ds_upd)} anos ({ds_upd['Ano'].min()} a {ds_upd['Ano'].max()})")


if __name__ == "__main__":
    main()
