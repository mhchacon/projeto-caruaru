"""
==============================================================================
ESTUDO DE ABLAÇÃO: IMPACTO DA INCLUSÃO DOS DADOS DO SNIS (Consolidado_Limpo)
NA PRECISÃO DOS MODELOS DE DEMANDA HÍDRICA — CARUARU/PE
==============================================================================
Objetivo  : Avaliar quantitativamente se a incorporação dos dados do SNIS
            (Consolidado_Limpo_Caruaru.csv) melhorou a acurácia preditiva
            dos modelos, comparando duas configurações:

  Config A ("Sem SNIS"): Usa apenas dados do Caruaru_Dataset_Atualizado.csv
     - Features: Pop_Urbana, Pop_Rural, PIB_per_capita, Tarifa_residencial,
                 Area_Urbana_km2
     - Target: Vol_produzido (diretamente do dataset, como proxy de Demanda)

  Config B ("Com SNIS"): Usa Dataset + dados derivados do SNIS
     - Features: PIB_per_capita, Tarifa_residencial, Idx_Micromedicao,
                 Area_Urbana_km2
     - Target: Consumo_pc_m3 (intensidade per capita, rescalonado para Demanda)
     - Perdas: IN049 do SNIS para cálculo da Demanda Total

METODOLOGIA:
  - Validação cruzada Leave-One-Out (LOO-CV) com Pipeline (StandardScaler)
  - 6 modelos: MLR, Ridge, SVR, RFR, GBR, XGBoost
  - 8 métricas de avaliação: MAE, MSE, RMSE, R², MAPE, MedAE, MaxError, EV
  - Teste Estatístico: Wilcoxon signed-rank sobre resíduos absolutos
  - Análise de Importância de Features (Permutation Importance)
  - Gráficos comparativos lado a lado
==============================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error, median_absolute_error,
    max_error, explained_variance_score
)
from sklearn.inspection import permutation_importance

try:
    import xgboost as xgb
    TEM_XGBOOST = True
except ImportError:
    TEM_XGBOOST = False

# Configurar saída UTF-8 no Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# Diretório base
try:
    script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    script_dir = os.getcwd()

pasta_graficos = os.path.join(script_dir, 'graficos')
pasta_csv = os.path.join(script_dir, 'csv')
os.makedirs(pasta_graficos, exist_ok=True)
os.makedirs(pasta_csv, exist_ok=True)

AREA_TOTAL_MUNICIPAL_KM2 = 920.611
AREA_TOTAL_MUNICIPAL_M2 = 920611000.0

# ==============================================================================
# FUNÇÕES AUXILIARES
# ==============================================================================
def parse_csv_snis(caminho):
    """Parsing robusto do CSV do SNIS."""
    for enc in ['utf-8', 'latin-1', 'cp1252']:
        try:
            with open(caminho, 'r', encoding=enc) as f:
                raw_lines = f.readlines()
            break
        except (UnicodeDecodeError, UnicodeError):
            continue

    def parse_line(line):
        fields, in_quote, field = [], False, ""
        for ch in line.strip():
            if ch == '"':
                in_quote = not in_quote
            elif ch == ';' and not in_quote:
                fields.append(field.strip().strip('"').strip())
                field = ""
            else:
                field += ch
        fields.append(field.strip().strip('"').strip())
        return fields

    header = parse_line(raw_lines[0])
    rows = []
    for line in raw_lines[1:]:
        fields = parse_line(line)
        if len(fields) >= len(header):
            fields = fields[:len(header)]
        rows.append(fields)
    return pd.DataFrame(rows, columns=header)


def converter_numero_snis(valor):
    """Converte números formatados pelo SNIS para float padrão."""
    if pd.isna(valor) or str(valor).strip() == '':
        return np.nan
    s = str(valor).strip()
    if ',' in s:
        s = s.replace('.', '').replace(',', '.')
    else:
        s = s.replace('.', '')
    try:
        return float(s)
    except ValueError:
        return np.nan


def calcular_metricas(y_real, y_pred, nome_modelo):
    """Calcula 8 métricas padronizadas."""
    mae = mean_absolute_error(y_real, y_pred)
    mse = mean_squared_error(y_real, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_real, y_pred)
    mape = mean_absolute_percentage_error(y_real, y_pred) * 100
    medae = median_absolute_error(y_real, y_pred)
    max_err = max_error(y_real, y_pred)
    ev = explained_variance_score(y_real, y_pred)
    return {
        'Modelo': nome_modelo,
        'MAE': mae, 'MSE': mse, 'RMSE': rmse,
        'R2': r2, 'MAPE_pct': mape,
        'MedAE': medae, 'MaxError': max_err, 'EV': ev,
    }


def instanciar_modelos():
    """Gera instâncias limpas dos modelos."""
    mods = {
        'MLR': LinearRegression(),
        'Ridge': Ridge(alpha=5.0, random_state=42),
        'SVR': SVR(kernel='rbf', C=50.0, epsilon=1.0, gamma='scale'),
        'RFR': RandomForestRegressor(n_estimators=100, max_depth=3, min_samples_split=2, random_state=42),
        'GBR': GradientBoostingRegressor(n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42),
    }
    if TEM_XGBOOST:
        mods['XGBoost'] = xgb.XGBRegressor(n_estimators=50, max_depth=2, learning_rate=0.05, random_state=42)
    return mods


# ==============================================================================
# 1. CARREGAMENTO DOS DADOS
# ==============================================================================
print("=" * 85)
print("  ESTUDO DE ABLAÇÃO: IMPACTO DOS DADOS SNIS NA PRECISÃO DA MODELAGEM")
print("  Comparação Rigorosa com LOO-CV — Caruaru/PE")
print("=" * 85)

# --- Dataset base ---
candidatos_ds = [
    os.path.join(script_dir, 'database', 'Caruaru_Dataset_Atualizado.csv'),
    os.path.join(script_dir, 'Caruaru_Dataset_Atualizado.csv'),
]
caminho_ds = next((p for p in candidatos_ds if os.path.exists(p)), candidatos_ds[0])
df_dataset = pd.read_csv(caminho_ds).sort_values('Ano').reset_index(drop=True)

# --- SNIS ---
candidatos_snis = [
    os.path.join(script_dir, 'Consolidado_Limpo_Caruaru.csv'),
    os.path.join(script_dir, 'database', 'Consolidado_Limpo_Caruaru.csv'),
]
caminho_snis = next((p for p in candidatos_snis if os.path.exists(p)), candidatos_snis[0])
df_snis_raw = parse_csv_snis(caminho_snis)

mapa_snis = {
    'Ano de Referência': 'Ano',
    'AG010 - Volume de água consumido': 'Vol_Consumido_SNIS',
    'AG012 - Volume de água macromedido': 'Vol_Macromedido_SNIS',
    'IN049_AE - Índice de perdas na distribuição': 'Idx_Perdas',
    'IN044_AE - Índice de micromedição relativo ao consumo': 'Idx_Micromedicao',
    'AG001 - População total atendida com abastecimento de água': 'Pop_Atendida_SNIS',
    'AG004 - Quantidade de ligações ativas de água micromedidas': 'Lig_Micromedidas',
    'AG005 - Extensão da rede de água': 'Extensao_Rede_km',
}
df_snis = df_snis_raw.rename(columns=mapa_snis)
df_snis = df_snis[df_snis['Ano'].apply(lambda x: str(x).strip().isdigit())].copy()
df_snis['Ano'] = df_snis['Ano'].astype(int)
for col in ['Vol_Consumido_SNIS', 'Vol_Macromedido_SNIS', 'Idx_Perdas',
            'Idx_Micromedicao', 'Pop_Atendida_SNIS', 'Lig_Micromedidas', 'Extensao_Rede_km']:
    if col in df_snis.columns:
        df_snis[col] = df_snis[col].apply(converter_numero_snis)

df_snis = df_snis[['Ano', 'Vol_Consumido_SNIS', 'Vol_Macromedido_SNIS',
                    'Idx_Perdas', 'Idx_Micromedicao', 'Pop_Atendida_SNIS',
                    'Lig_Micromedidas', 'Extensao_Rede_km']].dropna(subset=['Idx_Perdas'])
df_snis = df_snis[df_snis['Idx_Perdas'] > 0].sort_values('Ano').reset_index(drop=True)

# --- Merge ---
df_merged = pd.merge(df_dataset, df_snis, on='Ano', how='inner').sort_values('Ano').reset_index(drop=True)
df_merged['Demanda_Hidrica'] = df_merged['Vol_Consumido_SNIS'] / (1.0 - df_merged['Idx_Perdas'] / 100.0)
df_merged['Consumo_pc_m3'] = (df_merged['Vol_Consumido_SNIS'] / df_merged['Pop_Total']) * 1000.0
df_merged['Pop_Rural'] = df_merged['Pop_Total'] - df_merged['Pop_Urbana']
df_merged['Area_Urbana_km2'] = df_merged['Area_urbanizada'] / 1e6
df_merged['Area_Rural_km2'] = AREA_TOTAL_MUNICIPAL_KM2 - df_merged['Area_Urbana_km2']

n_obs = len(df_merged)
anos_hist = df_merged['Ano'].values
print(f"\n  Período de Análise: {anos_hist.min()} a {anos_hist.max()} ({n_obs} anos)")
print(f"  Dados disponíveis após merge: {n_obs} observações\n")


# ==============================================================================
# 2. DEFINIÇÃO DAS DUAS CONFIGURAÇÕES (ABLAÇÃO)
# ==============================================================================
print("=" * 85)
print("  CONFIGURAÇÃO DAS DUAS VERSÕES DO MODELO")
print("=" * 85)

# --- CONFIG A: SEM SNIS (somente Dataset original) ---
# Features: variáveis do Dataset base. Target: Vol_produzido como proxy de demanda.
# NOTA: Sem os dados SNIS, não temos Idx_Perdas nem Idx_Micromedicao.
# Usamos Vol_produzido (do dataset) como proxy direta da Demanda Total.
features_A = ['Pop_Urbana', 'Pop_Rural', 'PIB_per_capita', 'Tarifa_residencial', 'Area_Urbana_km2']

# Garantir que Tarifa_residencial não tem NaN (preencher com mediana)
for col in features_A:
    if col in df_merged.columns and df_merged[col].isna().any():
        df_merged[col] = df_merged[col].fillna(df_merged[col].median())

X_A = df_merged[features_A].values
y_A = df_merged['Vol_produzido'].values  # Target: volume produzido do dataset original

# Verificar se Vol_produzido tem NaN
mask_A = ~np.isnan(y_A)
X_A_clean = X_A[mask_A]
y_A_clean = y_A[mask_A]
anos_A_clean = anos_hist[mask_A]

print(f"\n  CONFIG A (Sem SNIS):")
print(f"    Features: {features_A}")
print(f"    Target: Vol_produzido (proxy de demanda, {mask_A.sum()} obs. válidas)")

# --- CONFIG B: COM SNIS (Dataset + features SNIS + per capita) ---
features_B = ['PIB_per_capita', 'Tarifa_residencial', 'Idx_Micromedicao', 'Area_Urbana_km2']

for col in features_B:
    if col in df_merged.columns and df_merged[col].isna().any():
        df_merged[col] = df_merged[col].fillna(df_merged[col].median())

X_B = df_merged[features_B].values
y_B_pc = df_merged['Consumo_pc_m3'].values  # Target: consumo per capita
pop_total = df_merged['Pop_Total'].values
perdas_pct = df_merged['Idx_Perdas'].values
y_B_demanda_real = df_merged['Demanda_Hidrica'].values  # Demanda real calculada

print(f"\n  CONFIG B (Com SNIS):")
print(f"    Features: {features_B}")
print(f"    Target: Consumo_pc_m3 -> rescalonado para Demanda via Pop e Perdas ({n_obs} obs.)")
print(f"    Variáveis SNIS usadas: Idx_Micromedicao, Idx_Perdas, Vol_Consumido_SNIS")

# --- Para comparação justa, usamos APENAS os anos em comum ---
# Config A usa Vol_produzido; Config B usa Demanda_Hidrica calculada via SNIS.
# Precisamos comparar na mesma escala: ambos predizem "Volume de entrada no sistema".
# Para Config A: y_pred_A é predição de Vol_produzido (1.000 m³/ano).
# Para Config B: y_pred_B é Demanda_Hidrica = Vol_Consumido/(1-Perdas/100).
# O alvo "verdadeiro" para comparação será Demanda_Hidrica (Config B) e Vol_produzido (Config A).
# NOTA: Vol_produzido e Demanda_Hidrica_SNIS são medidas diferentes do mesmo fenômeno.
# Para ablação justa, comparamos cada config contra SEU PRÓPRIO ground truth.


# ==============================================================================
# 3. LOO-CV COMPARATIVO
# ==============================================================================
print("\n" + "=" * 85)
print("  VALIDAÇÃO CRUZADA LOO-CV — CONFIGURAÇÃO A vs B")
print("=" * 85)

loo = LeaveOneOut()

resultados_A = {}
resultados_B = {}
residuos_A = {}
residuos_B = {}

for nome, regressor in instanciar_modelos().items():
    # --- Config A: Predição direta de Vol_produzido ---
    pipe_A = Pipeline([('scaler', StandardScaler()), ('model', regressor)])
    y_pred_A = cross_val_predict(pipe_A, X_A_clean, y_A_clean, cv=LeaveOneOut())
    res_A = calcular_metricas(y_A_clean, y_pred_A, nome)
    resultados_A[nome] = res_A
    residuos_A[nome] = np.abs(y_A_clean - y_pred_A)

    # --- Config B: Predição per capita -> rescalonamento ---
    pipe_B = Pipeline([('scaler', StandardScaler()), ('model', regressor)])
    y_pc_pred = cross_val_predict(pipe_B, X_B, y_B_pc, cv=LeaveOneOut())
    y_dem_pred = (y_pc_pred * pop_total / 1000.0) / (1.0 - perdas_pct / 100.0)
    res_B = calcular_metricas(y_B_demanda_real, y_dem_pred, nome)
    resultados_B[nome] = res_B
    residuos_B[nome] = np.abs(y_B_demanda_real - y_dem_pred)

# Imprimir resultados lado a lado
print(f"\n  {'Modelo':<10} | {'--- CONFIG A (Sem SNIS) ---':^34} | {'--- CONFIG B (Com SNIS) ---':^34} | {'Delta R²':>10} | {'Delta MAPE':>12}")
print(f"  {'':<10} | {'R²':>8} {'MAE':>10} {'RMSE':>10} {'MAPE%':>8} | {'R²':>8} {'MAE':>10} {'RMSE':>10} {'MAPE%':>8} | {'':>10} | {'':>12}")
print("  " + "-" * 115)

nomes = list(resultados_A.keys())
for nome in nomes:
    rA = resultados_A[nome]
    rB = resultados_B[nome]
    delta_r2 = rB['R2'] - rA['R2']
    delta_mape = rA['MAPE_pct'] - rB['MAPE_pct']  # positivo = B melhor
    sinal_r2 = "+" if delta_r2 > 0 else ""
    sinal_mape = "+" if delta_mape > 0 else ""
    print(f"  {nome:<10} | {rA['R2']:>8.4f} {rA['MAE']:>10,.1f} {rA['RMSE']:>10,.1f} {rA['MAPE_pct']:>7.2f}% | "
          f"{rB['R2']:>8.4f} {rB['MAE']:>10,.1f} {rB['RMSE']:>10,.1f} {rB['MAPE_pct']:>7.2f}% | "
          f"{sinal_r2}{delta_r2:>9.4f} | {sinal_mape}{delta_mape:>10.2f} pp")


# ==============================================================================
# 4. TESTE ESTATÍSTICO: WILCOXON SIGNED-RANK (Resíduos Pareados)
# ==============================================================================
print("\n" + "=" * 85)
print("  TESTE ESTATÍSTICO: WILCOXON SIGNED-RANK TEST")
print("  H0: Não há diferença significativa nos resíduos absolutos entre A e B")
print("=" * 85)

try:
    from scipy.stats import wilcoxon

    # Para comparar de forma justa, precisamos das mesmas observações.
    # Config A tem len(y_A_clean) obs., Config B tem len(y_B_demanda_real) obs.
    # Vamos usar apenas os anos comuns.
    anos_comuns_mask_A = np.isin(anos_A_clean, anos_hist)
    anos_comuns_mask_B = np.isin(anos_hist, anos_A_clean)

    print(f"\n  Anos comuns para teste pareado: {sum(anos_comuns_mask_B)} observações")
    print(f"  Nível de significância: α = 0.05\n")

    for nome in nomes:
        res_abs_A = residuos_A[nome]  # já é |y - y_pred| na Config A
        res_abs_B = residuos_B[nome][anos_comuns_mask_B]  # Filtrar mesmos anos
        res_abs_A_matched = res_abs_A[anos_comuns_mask_A]

        # Garantir mesmo tamanho
        n_pares = min(len(res_abs_A_matched), len(res_abs_B))
        res_abs_A_matched = res_abs_A_matched[:n_pares]
        res_abs_B = res_abs_B[:n_pares]

        # Diferença: d = |resíduo_A| - |resíduo_B|. Se d > 0, B é melhor.
        diferenca = res_abs_A_matched - res_abs_B
        media_dif = np.mean(diferenca)
        mediana_dif = np.median(diferenca)

        if np.all(diferenca == 0):
            print(f"  {nome:<10} | Resíduos idênticos (sem diferença)")
            continue

        stat, p_valor = wilcoxon(res_abs_A_matched, res_abs_B, alternative='two-sided')
        significativo = "SIM (p < 0.05)" if p_valor < 0.05 else "NÃO (p >= 0.05)"
        direcao = "B (Com SNIS) MELHOR" if media_dif > 0 else "A (Sem SNIS) MELHOR"

        print(f"  {nome:<10} | W = {stat:>8.1f} | p = {p_valor:.4f} | Sig.: {significativo}")
        print(f"  {'':<10} | Média(|resA|-|resB|) = {media_dif:>+8.1f} | Direção: {direcao}")

except ImportError:
    print("  [AVISO] scipy não instalado. Teste de Wilcoxon não disponível.")
    print("  Instale com: pip install scipy")


# ==============================================================================
# 5. IMPORTÂNCIA DAS FEATURES (PERMUTATION IMPORTANCE)
# ==============================================================================
print("\n" + "=" * 85)
print("  IMPORTÂNCIA DAS FEATURES (PERMUTATION IMPORTANCE - Config B)")
print("=" * 85)

# Usar o melhor modelo ensemble (GBR) para permutation importance
melhor_modelo_nome = max(resultados_B.keys(), key=lambda k: resultados_B[k]['R2'])
print(f"  Modelo selecionado para análise: {melhor_modelo_nome} (maior R² Config B)")

pipe_imp = Pipeline([('scaler', StandardScaler()), ('model', instanciar_modelos()[melhor_modelo_nome])])
pipe_imp.fit(X_B, y_B_pc)

perm_result = permutation_importance(pipe_imp, X_B, y_B_pc, n_repeats=30, random_state=42, scoring='r2')

print(f"\n  {'Feature':<25} {'Importância Média':>18} {'Desvio Padrão':>15}")
print("  " + "-" * 60)
importancias = []
for idx, feat in enumerate(features_B):
    imp_media = perm_result.importances_mean[idx]
    imp_std = perm_result.importances_std[idx]
    print(f"  {feat:<25} {imp_media:>18.4f} {imp_std:>15.4f}")
    importancias.append({'Feature': feat, 'Importancia_Media': imp_media, 'Importancia_Std': imp_std})

# Destacar features SNIS
print("\n  CONTRIBUIÇÃO ESPECÍFICA DAS VARIÁVEIS SNIS:")
snis_features = ['Idx_Micromedicao']
contribuicao_snis = sum(perm_result.importances_mean[features_B.index(f)] for f in snis_features if f in features_B)
contribuicao_total = sum(perm_result.importances_mean)
if contribuicao_total > 0:
    pct_snis = (contribuicao_snis / contribuicao_total) * 100
    print(f"    Idx_Micromedicao contribui com {pct_snis:.1f}% da importância total das features")
    print(f"    (+ Idx_Perdas é usada indiretamente no rescalonamento da Demanda Total)")


# ==============================================================================
# 6. ANÁLISE DE GANHO INFORMACIONAL POR FEATURE SNIS INDIVIDUAL
# ==============================================================================
print("\n" + "=" * 85)
print("  ANÁLISE DE ABLAÇÃO INCREMENTAL (REMOÇÃO INDIVIDUAL DE FEATURES SNIS)")
print("=" * 85)

# Config B baseline com todas features
pipe_base = Pipeline([('scaler', StandardScaler()), ('model', instanciar_modelos()['GBR'])])
y_pc_base = cross_val_predict(pipe_base, X_B, y_B_pc, cv=LeaveOneOut())
y_dem_base = (y_pc_base * pop_total / 1000.0) / (1.0 - perdas_pct / 100.0)
r2_base = r2_score(y_B_demanda_real, y_dem_base)
mape_base = mean_absolute_percentage_error(y_B_demanda_real, y_dem_base) * 100

print(f"  Baseline (Config B completa, GBR): R² = {r2_base:.4f}, MAPE = {mape_base:.2f}%\n")
print(f"  {'Variável Removida':<30} {'R² sem ela':>12} {'MAPE sem ela':>14} {'ΔR²':>10} {'ΔMAPE':>10} {'Veredicto':>20}")
print("  " + "-" * 100)

# Testar remoção de cada feature
for idx_feat, feat_nome in enumerate(features_B):
    # Criar X sem a feature
    cols_sem = [i for i in range(len(features_B)) if i != idx_feat]
    X_sem = X_B[:, cols_sem]

    pipe_sem = Pipeline([('scaler', StandardScaler()), ('model', instanciar_modelos()['GBR'])])
    y_pc_sem = cross_val_predict(pipe_sem, X_sem, y_B_pc, cv=LeaveOneOut())
    y_dem_sem = (y_pc_sem * pop_total / 1000.0) / (1.0 - perdas_pct / 100.0)
    r2_sem = r2_score(y_B_demanda_real, y_dem_sem)
    mape_sem = mean_absolute_percentage_error(y_B_demanda_real, y_dem_sem) * 100

    delta_r2 = r2_sem - r2_base  # negativo = feature é útil
    delta_mape = mape_sem - mape_base  # positivo = feature é útil

    if delta_r2 < -0.01:
        veredicto = "ESSENCIAL"
    elif delta_r2 < 0:
        veredicto = "ÚTIL"
    else:
        veredicto = "DISPENSÁVEL"

    origem = "(SNIS)" if feat_nome in ['Idx_Micromedicao'] else "(Dataset)"
    print(f"  {feat_nome + ' ' + origem:<30} {r2_sem:>12.4f} {mape_sem:>13.2f}% {delta_r2:>+10.4f} {delta_mape:>+9.2f}pp {veredicto:>20}")

# Testar também remoção do Idx_Perdas do rescalonamento (usar constante)
print(f"\n  {'Teste adicional: sem Idx_Perdas no rescalonamento'}")
# Usar uma perda média constante ao invés de Idx_Perdas variável
perdas_media_cte = np.mean(perdas_pct)
y_dem_sem_perdas = (y_pc_base * pop_total / 1000.0) / (1.0 - perdas_media_cte / 100.0)
r2_sp = r2_score(y_B_demanda_real, y_dem_sem_perdas)
mape_sp = mean_absolute_percentage_error(y_B_demanda_real, y_dem_sem_perdas) * 100
delta_r2_sp = r2_sp - r2_base
delta_mape_sp = mape_sp - mape_base
print(f"  {'Idx_Perdas constante (SNIS)':<30} {r2_sp:>12.4f} {mape_sp:>13.2f}% {delta_r2_sp:>+10.4f} {delta_mape_sp:>+9.2f}pp {'ESSENCIAL' if delta_r2_sp < -0.01 else 'ÚTIL' if delta_r2_sp < 0 else 'DISPENSÁVEL':>20}")


# ==============================================================================
# 7. GRÁFICOS COMPARATIVOS
# ==============================================================================
print("\n" + "=" * 85)
print("  GERANDO GRÁFICOS COMPARATIVOS DO ESTUDO DE ABLAÇÃO")
print("=" * 85)

cores_config = {'Config A\n(Sem SNIS)': '#e74c3c', 'Config B\n(Com SNIS)': '#2ecc71'}

# --- Gráfico 1: Barras Comparativas de R² e MAPE ---
try:
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Estudo de Ablação: Impacto dos Dados SNIS na Precisão dos Modelos\n'
                 'Validação Cruzada Leave-One-Out — Caruaru/PE',
                 fontsize=13, fontweight='bold')

    # Painel 1: R²
    ax1 = axes[0]
    x_pos = np.arange(len(nomes))
    largura = 0.35
    r2_A = [resultados_A[n]['R2'] for n in nomes]
    r2_B = [resultados_B[n]['R2'] for n in nomes]
    bars_A = ax1.bar(x_pos - largura/2, r2_A, largura, color='#e74c3c', alpha=0.85, label='Config A (Sem SNIS)', edgecolor='white')
    bars_B = ax1.bar(x_pos + largura/2, r2_B, largura, color='#2ecc71', alpha=0.85, label='Config B (Com SNIS)', edgecolor='white')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(nomes, fontsize=10)
    ax1.set_ylabel('R² (LOO-CV)', fontsize=11)
    ax1.set_title('Coeficiente de Determinação (R²)\nMaior = Melhor', fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0, 1.0)
    # Adicionar valores nas barras
    for bar in bars_A:
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8, color='#c0392b')
    for bar in bars_B:
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                 f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8, color='#27ae60')

    # Painel 2: MAPE
    ax2 = axes[1]
    mape_A = [resultados_A[n]['MAPE_pct'] for n in nomes]
    mape_B = [resultados_B[n]['MAPE_pct'] for n in nomes]
    bars_A2 = ax2.bar(x_pos - largura/2, mape_A, largura, color='#e74c3c', alpha=0.85, label='Config A (Sem SNIS)', edgecolor='white')
    bars_B2 = ax2.bar(x_pos + largura/2, mape_B, largura, color='#2ecc71', alpha=0.85, label='Config B (Com SNIS)', edgecolor='white')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(nomes, fontsize=10)
    ax2.set_ylabel('MAPE (%) — LOO-CV', fontsize=11)
    ax2.set_title('Erro Percentual Absoluto Médio (MAPE)\nMenor = Melhor', fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)
    for bar in bars_A2:
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                 f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=8, color='#c0392b')
    for bar in bars_B2:
        ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.3,
                 f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=8, color='#27ae60')

    plt.tight_layout()
    cam_g1 = os.path.join(pasta_graficos, 'Ablacao_SNIS_R2_vs_MAPE.png')
    plt.savefig(cam_g1, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Gráfico Barras R² vs MAPE salvo: {cam_g1}")
except Exception as e:
    print(f"  [AVISO] Gráfico 1: {e}")

# --- Gráfico 2: Scatter Obs vs Pred lado a lado ---
try:
    fig, axes = plt.subplots(2, len(nomes), figsize=(5*len(nomes), 10))
    fig.suptitle('Dispersão Observado vs Predito — Config A (Sem SNIS) vs Config B (Com SNIS)\n'
                 'Validação Cruzada Leave-One-Out — Caruaru/PE',
                 fontsize=13, fontweight='bold')

    for idx, nome in enumerate(nomes):
        # Config A
        ax_a = axes[0, idx]
        pipe_A_sc = Pipeline([('scaler', StandardScaler()), ('model', instanciar_modelos()[nome])])
        y_pred_A_sc = cross_val_predict(pipe_A_sc, X_A_clean, y_A_clean, cv=LeaveOneOut())
        ax_a.scatter(y_A_clean, y_pred_A_sc, c='#e74c3c', s=50, alpha=0.8, edgecolors='white')
        lim = [min(y_A_clean.min(), y_pred_A_sc.min())*0.9, max(y_A_clean.max(), y_pred_A_sc.max())*1.1]
        ax_a.plot(lim, lim, 'k--', alpha=0.5)
        ax_a.set_title(f'{nome} — Sem SNIS\nR²={resultados_A[nome]["R2"]:.4f}', fontweight='bold', fontsize=9)
        ax_a.set_xlabel('Observado (×1.000 m³)')
        ax_a.set_ylabel('Predito (×1.000 m³)')
        ax_a.grid(True, alpha=0.3)

        # Config B
        ax_b = axes[1, idx]
        pipe_B_sc = Pipeline([('scaler', StandardScaler()), ('model', instanciar_modelos()[nome])])
        y_pc_pred_sc = cross_val_predict(pipe_B_sc, X_B, y_B_pc, cv=LeaveOneOut())
        y_dem_pred_sc = (y_pc_pred_sc * pop_total / 1000.0) / (1.0 - perdas_pct / 100.0)
        ax_b.scatter(y_B_demanda_real, y_dem_pred_sc, c='#2ecc71', s=50, alpha=0.8, edgecolors='white')
        lim_b = [min(y_B_demanda_real.min(), y_dem_pred_sc.min())*0.9, max(y_B_demanda_real.max(), y_dem_pred_sc.max())*1.1]
        ax_b.plot(lim_b, lim_b, 'k--', alpha=0.5)
        ax_b.set_title(f'{nome} — Com SNIS\nR²={resultados_B[nome]["R2"]:.4f}', fontweight='bold', fontsize=9)
        ax_b.set_xlabel('Observado (×1.000 m³)')
        ax_b.set_ylabel('Predito (×1.000 m³)')
        ax_b.grid(True, alpha=0.3)

    plt.tight_layout()
    cam_g2 = os.path.join(pasta_graficos, 'Ablacao_SNIS_Scatter_Comparativo.png')
    plt.savefig(cam_g2, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Gráfico Scatter Comparativo salvo: {cam_g2}")
except Exception as e:
    print(f"  [AVISO] Gráfico 2: {e}")

# --- Gráfico 3: Importância das Features ---
try:
    fig, ax = plt.subplots(figsize=(10, 5))
    df_imp = pd.DataFrame(importancias).sort_values('Importancia_Media', ascending=True)
    cores_feat = ['#2ecc71' if f in snis_features else '#3498db' for f in df_imp['Feature']]
    ax.barh(df_imp['Feature'], df_imp['Importancia_Media'], xerr=df_imp['Importancia_Std'],
            color=cores_feat, edgecolor='white', alpha=0.85)
    ax.set_xlabel('Importância por Permutação (ΔR²)', fontsize=11)
    ax.set_title(f'Importância das Features (Permutation Importance)\n'
                 f'Modelo: {melhor_modelo_nome} — Config B (Com SNIS)',
                 fontweight='bold', fontsize=12)
    ax.grid(axis='x', alpha=0.3)

    # Legenda manual
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='Feature do SNIS'),
        Patch(facecolor='#3498db', label='Feature do Dataset base'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    plt.tight_layout()
    cam_g3 = os.path.join(pasta_graficos, 'Ablacao_SNIS_Feature_Importance.png')
    plt.savefig(cam_g3, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Gráfico Importância de Features salvo: {cam_g3}")
except Exception as e:
    print(f"  [AVISO] Gráfico 3: {e}")

# --- Gráfico 4: Heatmap Delta (Melhoria Config B sobre Config A) ---
try:
    fig, ax = plt.subplots(figsize=(10, 5))
    metricas_sel = ['R2', 'MAE', 'RMSE', 'MAPE_pct', 'MedAE', 'EV']
    labels_sel = ['R²', 'MAE', 'RMSE', 'MAPE (%)', 'MedAE', 'EV']

    # Para R² e EV: maior é melhor -> delta positivo = B melhor
    # Para MAE, RMSE, MAPE, MedAE: menor é melhor -> delta negativo = B melhor
    # Vamos normalizar: sempre "positivo = B melhor"
    delta_data = []
    for nome in nomes:
        row = []
        for met, lab in zip(metricas_sel, labels_sel):
            va = resultados_A[nome][met]
            vb = resultados_B[nome][met]
            if met in ['R2', 'EV']:
                row.append(vb - va)  # positivo = B melhor
            else:
                row.append(va - vb)  # positivo = B melhor (redução de erro)
        delta_data.append(row)

    df_delta = pd.DataFrame(delta_data, index=nomes, columns=labels_sel)
    sns.heatmap(df_delta, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                linewidths=0.5, ax=ax, cbar_kws={'label': 'Melhoria (positivo = Config B melhor)'})
    ax.set_title('Heatmap de Melhoria: Config B (Com SNIS) sobre Config A (Sem SNIS)\n'
                 'Valores positivos indicam que a inclusão dos dados SNIS melhorou o desempenho',
                 fontweight='bold', fontsize=11)
    ax.set_ylabel('Modelo')
    plt.tight_layout()
    cam_g4 = os.path.join(pasta_graficos, 'Ablacao_SNIS_Heatmap_Delta.png')
    plt.savefig(cam_g4, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Gráfico Heatmap Delta salvo: {cam_g4}")
except Exception as e:
    print(f"  [AVISO] Gráfico 4: {e}")


# ==============================================================================
# 8. EXPORTAÇÃO DOS RESULTADOS EM CSV
# ==============================================================================
print("\n" + "=" * 85)
print("  EXPORTAÇÃO DOS RESULTADOS DA ABLAÇÃO")
print("=" * 85)

linhas_csv = []
for nome in nomes:
    rA = resultados_A[nome]
    rB = resultados_B[nome]
    linhas_csv.append({
        'Modelo': nome,
        'Configuracao': 'A (Sem SNIS)',
        'Target': 'Vol_produzido',
        'Features': ', '.join(features_A),
        'R2': round(rA['R2'], 4),
        'MAE': round(rA['MAE'], 2),
        'RMSE': round(rA['RMSE'], 2),
        'MAPE_pct': round(rA['MAPE_pct'], 2),
        'MedAE': round(rA['MedAE'], 2),
        'MaxError': round(rA['MaxError'], 2),
        'EV': round(rA['EV'], 4),
    })
    linhas_csv.append({
        'Modelo': nome,
        'Configuracao': 'B (Com SNIS)',
        'Target': 'Consumo_pc -> Demanda (via Perdas SNIS)',
        'Features': ', '.join(features_B),
        'R2': round(rB['R2'], 4),
        'MAE': round(rB['MAE'], 2),
        'RMSE': round(rB['RMSE'], 2),
        'MAPE_pct': round(rB['MAPE_pct'], 2),
        'MedAE': round(rB['MedAE'], 2),
        'MaxError': round(rB['MaxError'], 2),
        'EV': round(rB['EV'], 4),
    })

df_ablacao = pd.DataFrame(linhas_csv)
caminho_csv_ablacao = os.path.join(pasta_csv, 'Estudo_Ablacao_SNIS.csv')
df_ablacao.to_csv(caminho_csv_ablacao, index=False, encoding='utf-8-sig')
print(f"  [OK] CSV Resultados da Ablação: {caminho_csv_ablacao}")


# ==============================================================================
# 9. SÍNTESE FINAL DO ESTUDO
# ==============================================================================
print("\n" + "=" * 85)
print("  SÍNTESE FINAL DO ESTUDO DE ABLAÇÃO")
print("=" * 85)

r2_media_A = np.mean([resultados_A[n]['R2'] for n in nomes])
r2_media_B = np.mean([resultados_B[n]['R2'] for n in nomes])
mape_media_A = np.mean([resultados_A[n]['MAPE_pct'] for n in nomes])
mape_media_B = np.mean([resultados_B[n]['MAPE_pct'] for n in nomes])

n_modelos_r2_melhor_B = sum(1 for n in nomes if resultados_B[n]['R2'] > resultados_A[n]['R2'])
n_modelos_mape_melhor_B = sum(1 for n in nomes if resultados_B[n]['MAPE_pct'] < resultados_A[n]['MAPE_pct'])

print(f"\n  R² médio Config A (Sem SNIS): {r2_media_A:.4f}")
print(f"  R² médio Config B (Com SNIS): {r2_media_B:.4f}")
print(f"  Diferença média de R²: {r2_media_B - r2_media_A:+.4f}")
print(f"\n  MAPE médio Config A (Sem SNIS): {mape_media_A:.2f}%")
print(f"  MAPE médio Config B (Com SNIS): {mape_media_B:.2f}%")
print(f"  Diferença média de MAPE: {mape_media_A - mape_media_B:+.2f} pontos percentuais")
print(f"\n  Modelos com R² melhor na Config B: {n_modelos_r2_melhor_B}/{len(nomes)}")
print(f"  Modelos com MAPE melhor na Config B: {n_modelos_mape_melhor_B}/{len(nomes)}")

if r2_media_B > r2_media_A and mape_media_B < mape_media_A:
    print(f"\n  ✅ CONCLUSÃO: A inclusão dos dados do SNIS (Consolidado_Limpo_Caruaru.csv)")
    print(f"     MELHOROU a precisão dos modelos de forma consistente.")
    print(f"     A melhoria no R² médio foi de {(r2_media_B - r2_media_A)*100:.2f} pontos percentuais.")
    print(f"     O MAPE médio foi reduzido em {mape_media_A - mape_media_B:.2f} pontos percentuais.")
elif r2_media_B > r2_media_A:
    print(f"\n  ⚠️  CONCLUSÃO: A inclusão dos dados do SNIS melhorou o R² médio")
    print(f"     mas o impacto no MAPE foi misto.")
elif mape_media_B < mape_media_A:
    print(f"\n  ⚠️  CONCLUSÃO: A inclusão dos dados do SNIS reduziu o MAPE médio")
    print(f"     mas o impacto no R² foi misto.")
else:
    print(f"\n  ⚠️  CONCLUSÃO: Os resultados são mistos. A inclusão dos dados do SNIS")
    print(f"     não mostrou melhoria consistente em todos os critérios.")

print(f"\n  NOTA: A principal contribuição do SNIS ao modelo não é apenas nas features diretas,")
print(f"  mas especialmente na variável Idx_Perdas (IN049), que permite calcular a Demanda")
print(f"  Hídrica Bruta real = Consumo / (1 - Perdas/100), informação indisponível no")
print(f"  Dataset original (que contém apenas Vol_produzido como proxy).")

print("\n" + "=" * 85)
print("  ESTUDO DE ABLAÇÃO CONCLUÍDO COM SUCESSO!")
print("=" * 85)
