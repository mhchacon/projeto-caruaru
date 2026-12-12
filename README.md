# MODELAGEM E PROJECAO DE DEMANDA HIDRICA COM PERDAS - CARUARU/PE (2030-2050)
## Iniciacao Cientifica - Universidade Federal Rural de Pernambuco (UFRPE)
**Autora:** Mariana  
**Area:** Ciencia de Dados aplicada a Recursos Hidricos e Saneamento  
**Data:** Dezembro de 2026  

---

## 1. Visao Geral do Projeto

Este repositorio apresenta a modelagem preditiva e a base analitica que desenvolvi para projetar a **Demanda Hidrica Total Bruta** do municipio de **Caruaru - PE** no horizonte de **2030 a 2050**. Nesta atualizacao, incorporei os novos indicadores operacionais mensais de **2022 a 2026** ([Indicadores-Caruaru (1).xlsx](Indicadores-Caruaru%20(1).xlsx)) sem excluir nenhum registro da serie historica anterior (`1995-2024`), abrangendo:

1. **Base Historica Unificada (`2002-2026`, N=25 anos)**: Integracao integral dos dados socioeconomicos (`1995-2026`), da serie oficial do SNIS (`2002-2022`) e dos 56 registros mensais operacionais de abastecimento (`Jan/2022 a Ago/2026`).
2. **Modelagem Preditiva Multialgoritmica**: Calibracao e avaliacao de 6 modelos de Machine Learning (`MLR`, `Ridge`, `SVR`, `RFR`, `GBR` e `XGBoost`) por validacao cruzada *Leave-One-Out* (`LOO-CV`).
3. **Incorporacao do Indice de Perdas na Distribuicao (`IN049`)**: Conversao do consumo efetivo em demanda bruta na entrada da rede considerando a evolucao historica das perdas e as metas do Marco Legal do Saneamento (Lei no 14.026/2020).
4. **Dinamica Demografica e Territorial**: Balanco espacial preservando os $920,611\text{ km}^2$ do municipio de Caruaru com projecoes anuais de **Populacao Urbana, Populacao Rural, Area Urbana e Area Rural** ($\text{km}^2$ e $\text{m}^2$).
5. **Desagregacao Mensal e Validacao Empirica**: Projecao mensal para `2030-2050` (252 meses) por meio do **Indice de Demanda Hidrica** climatologico (INMET, Estacao A341 / 82900) e validacao direta contra os volumes mensais reais observados entre `2023 e 2026`.

---

## 2. Estrutura do Repositorio

```text
projeto-caruaru/
|
|-- csv/
|   |-- Metricas_Avaliacao_Anual_vs_Mensal.csv          <- Metricas LOO-CV (N=25 anos, 2002-2026)
|   |-- Projecao_Demanda_Hidrica_2030_2050_Anual.csv    <- Projecao anual (2030-2050)
|   |-- Projecao_Demanda_Hidrica_2030_2050_Mensal.csv   <- Projecao mensal (252 meses)
|   |-- Validacao_Mensal_Observada_2023_2026.csv        <- Validacao contra serie mensal real
|   |-- Estudo_Ablacao_SNIS.csv                         <- Resultados do estudo de ablacao
|
|-- database/
|   |-- Caruaru_Dataset_Atualizado.csv                  <- Base unificada (1995-2026)
|   |-- Indicadores_Caruaru_Mensal_2022_2026.csv        <- 56 registros mensais (202201-202608)
|   |-- Indicadores_Caruaru_Anual_2022_2026.csv         <- Consolidado anual (2022-2026)
|   |-- integrar_indicadores.py                         <- Script de integracao da base
|
|-- graficos/
|   |-- Demanda_Hidrica_Anual_vs_Mensal.png
|   |-- Demanda_Ciclo_Sazonal_Mensal.png
|   |-- Evolucao_Demografica_e_Espacial_2030_2050.png
|   |-- Demanda_Scatter_TodosModelos.png
|   |-- Demanda_Heatmap_Metricas.png
|   |-- Ablacao_SNIS_R2_vs_MAPE.png
|   |-- Ablacao_SNIS_Scatter_Comparativo.png
|   |-- Ablacao_SNIS_Feature_Importance.png
|   |-- Ablacao_SNIS_Heatmap_Delta.png
|
|-- Consolidado_Limpo_Caruaru.csv                       <- Serie historica oficial do SNIS (1995-2022)
|-- Indicadores-Caruaru (1).xlsx                        <- Planilha operacional mensal (202201-202608)
|-- demanda_hidrica_anual_e_mensal.py                   <- Pipeline principal de modelagem e projecao
|-- estudo_ablacao_snis.py                              <- Estudo de ablacao e testes estatisticos
|-- Relatorio_Demanda_Anual_e_Mensal.txt                <- Relatorio tecnico consolidado
|-- README.md                                           <- Documentacao do projeto
```

---

## 3. O que Mudou com os Novos Dados (`2022-2026`): Comparacao Antes vs. Depois

### 3.1 Expansao e Enriquecimento da Base de Dados
* **Preservacao integral do historico anterior:** Todos os valores existentes de `1995 a 2024` em `Caruaru_Dataset_Atualizado.csv` e de `1995 a 2022` em `Consolidado_Limpo_Caruaru.csv` foram mantidos intactos.
* **Novos anos e variaveis operacionais:** Foram adicionados os anos de `2025` e `2026` e 16 novas colunas operacionais de `2022 a 2026` (volume consumido operacional, medido e nao medido, consumo proprio, hidrante, estouro de consumo, ligacoes ligadas, cortadas, suprimidas, potenciais, factiveis, medidas, nao medidas, indice de micromedicao operacional e taxa de corte).
* **Preenchimento de lacunas sem sobrescrita:** Em `2023` e `2024`, `Vol_micromedido` estava vazio na base original e passou a contar com os volumes medidos reais (`16.108,08` e `16.297,08` mil $\text{m}^3$). Em `2022`, os valores oficiais do SNIS (`20.325,83` mil $\text{m}^3$ consumidos e `24,57%` de perdas) foram preservados na modelagem, enquanto os indicadores operacionais passaram a compor as novas colunas da base.
* **Anualizacao sazonal de 2026:** Como a planilha vai ate agosto de 2026 (`13.318,52` mil $\text{m}^3$ em 8 meses), apliquei o fator sazonal empirico medio dos anos completos `2023-2025` (razao `Jan-Dez / Jan-Ago = 1,52788`), obtendo `20.349,10` mil $\text{m}^3$ anualizados.
* **Continuidade das variaveis exogenas:** Para os anos `2023-2026`, `Pop_Urbana` de 2023 foi interpolada linearmente entre 2022 e 2024 (`359.659` hab.), `Pop_Total`, `Pop_Urbana`, `PIB_per_capita` e `Area_urbanizada` em `2025-2026` seguiram extrapolacao linear ancorada em `2024`, e `Idx_Perdas` de `2023-2026` acompanhou a tendencia historica observada do SNIS (`2002-2022`).
* **Janela de treinamento ampliada:** Os 6 modelos passaram de **21 anos (`2002-2022`)** para **25 anos (`2002-2026`)**, e o horizonte de projecao passou a iniciar imediatamente apos 2026 (`2027-2050`), mantendo o recorte oficial de analise em `2030-2050`.

### 3.2 Comparacao de Desempenho dos Modelos (`LOO-CV` Anual): Base Anterior vs. Base Atualizada

| Modelo | $R^2$ Anterior (`2002-2022`, N=21) | $R^2$ Atualizado (`2002-2026`, N=25) | $\Delta R^2$ | MAPE Anterior (%) | MAPE Atualizado (%) | $\Delta\text{MAPE}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLR** | 0,6683 | **0,7028** | **+0,0345** | 11,86% | **8,50%** | **-3,36 pp** |
| **Ridge** | 0,6874 | **0,7215** | **+0,0341** | 11,11% | **8,94%** | **-2,17 pp** |
| **SVR** | 0,7583 | **0,8583** | **+0,1000** | 7,97% | **5,64%** | **-2,33 pp** |
| **RFR** | 0,7697 | **0,8592** | **+0,0895** | 7,56% | **6,38%** | **-1,18 pp** |
| **GBR** | 0,7746 | **0,8540** | **+0,0794** | 7,94% | **6,71%** | **-1,23 pp** |
| **XGBoost** | 0,7169 | **0,7977** | **+0,0808** | 9,13% | **7,95%** | **-1,18 pp** |
| **MEDIA (6 modelos)** | **0,7292** | **0,7989** | **+0,0697** | **9,26%** | **7,35%** | **-1,91 pp** |

* **Ganho generalizado:** Todos os 6 modelos melhoraram simultaneamente tanto em $R^2$ quanto em MAPE. Os modelos nao lineares tiveram os maiores saltos: o `RFR` passou a liderar em $R^2$ (**0,8592**, antes `0,7697`), e o `SVR` atingiu o menor erro percentual medio (**5,64%**, antes `7,97%`).
* **Estudo de ablacao atualizado:** Na comparacao entre a Configuracao A (sem SNIS) e a Configuracao B (com SNIS + indicadores `2022-2026`), o $R^2$ medio saltou de `0,1382` para `0,7989` (`+66,08 pp`) e o MAPE medio caiu de `18,45%` para `7,35%` (`-11,10 pp`), contra ganho anterior de `+56,96 pp` em $R^2$ e `-8,82 pp` em MAPE.

### 3.3 Comparacao das Projecoes Quinquenais (`2030-2050`, Media Ensemble)

| Ano | Media Ensemble Anterior ($\times 10^3\text{ m}^3$) | Media Ensemble Atualizada ($\times 10^3\text{ m}^3$) | Diferenca Relativa | Pop. Total Anterior | Pop. Total Atualizada |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2030** | 23.997,6 | **25.153,1** | **+4,82%** | 430.418 | **434.890** |
| **2035** | 23.704,0 | **25.208,2** | **+6,35%** | 460.429 | **465.977** |
| **2040** | 25.720,6 | **27.573,9** | **+7,21%** | 490.440 | **497.064** |
| **2045** | 27.737,1 | **30.150,9** | **+8,70%** | 520.451 | **528.151** |
| **2050** | 29.753,6 | **32.850,5** | **+10,41%** | 550.462 | **559.238** |

**Por que a projecao subiu entre 4,8% e 10,4%?**  
Os novos dados de `2023 a 2026` confirmaram a consolidacao de um patamar de consumo mais elevado (`18.936,9` a `20.349,1` mil $\text{m}^3/\text{ano}$), acima da media historica de `2002-2020`, alem de incorporarem a revisao demografica mais recente (`402.290` habitantes em 2024 e tendencia ate `414.501` em 2026). Isso deslocou para cima tanto a intensidade de consumo per capita estimada quanto a base populacional projetada ate 2050.

### 3.4 Nova Descoberta na Validacao Mensal Real (`2023-2026`)
Antes desta atualizacao, a serie mensal historica era avaliada apenas por desagregacao sintetica. Com os dados mensais reais da planilha (`44` meses entre janeiro de 2023 e agosto de 2026), foi possivel validar diretamente os modelos contra o consumo faturado real mes a mes:
* Usando os **pesos sazonais empiricos (`2023-2025`)**, onde o consumo real varia de `7,80%` (julho) a `9,13%` (dezembro), o MAPE mensal observado ficou entre **2,90% (`MLR`)** e **4,75% (`Ridge`)**.
* Usando exclusivamente os pesos climaticos do **Indice de Demanda Hidrica** (que atribuem `0,57%` a julho e `14,19%` a novembro), o erro frente ao consumo urbano medido real sobe para **44,40% a 47,51%**, pois a demanda residencial e comercial urbana mantem um piso operacional elevado mesmo nos meses frios e chuvosos. Mantive os pesos do **Indice de Demanda Hidrica** na projecao mensal `2030-2050` para preservar a consistencia metodologica climatica do estudo e registrei a validacao empirica em [`csv/Validacao_Mensal_Observada_2023_2026.csv`](csv/Validacao_Mensal_Observada_2023_2026.csv).

---

## 4. Fundamentacao Matematica e Metodologia

### 4.1 Demanda Hidrica Bruta Total e Modelagem por Intensidade Per Capita
A demanda total na entrada da rede distribuidora e dada por:
$$\text{Demanda Total}(t) = \frac{\text{Consumo Efetivo}(t)}{1 - \frac{\text{Perdas}(t)}{100}} = \frac{\text{Populacao Total}(t) \times q_t / 1000}{1 - \frac{\text{IN049}(t)}{100}}$$

* **Eliminacao de *Target Leakage*:** Em vez de utilizar volumes per capita derivados do proprio alvo como entrada, os modelos preveem a intensidade de consumo per capita $q_t$ ($\text{m}^3/\text{hab/ano}$) a partir de preditores exogenos (`PIB_per_capita`, `Tarifa_residencial`, `Idx_Micromedicao`, `Area_Urbana_km2`), reconstruindo a demanda total por conservacao de massa.
* **Prevencao da Saturacao de Arvores:** Modelos baseados em arvores (`RFR`, `GBR`, `XGBoost`) e `SVR-RBF` operam sobre a cota per capita estacionaria, evitando o achatamento artificial em projecoes futuras quando a populacao cresce de `434,9` mil para `559,2` mil habitantes.

### 4.2 Desagregacao Sazonal Climatica: Indice de Demanda Hidrica
O consumo mensal projetado e modulado pelo binomio calor e estiagem com base nas normais climatologicas do INMET para Caruaru-PE:
$$\text{Indice de Demanda Hidrica}_m = 0,55 \times T_{\text{norm},m} + 0,45 \times (1 - P_{\text{norm},m})$$
$$\text{Peso}_m = \frac{\text{Indice de Demanda Hidrica}_m}{\sum_{k=1}^{12} \text{Indice de Demanda Hidrica}_k}, \quad \sum_{m=1}^{12} \text{Peso}_m = 1,000000$$

$$\text{Demanda Mensal}(ano, m) = \text{Demanda Total}(ano) \times \text{Peso}_m$$

| Mes | Temp. Max. (°C) | Precipitacao (mm) | $T_{\text{norm}}$ | $P_{\text{norm}}$ | Indice de Demanda Hidrica | Peso ($\text{Peso}_m$) | Participacao |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Janeiro** | 30,5 | 50,0 | 0,921 | 0,042 | 0,8874 | 0,117137 | **11,71%** |
| **Fevereiro** | 30,8 | 77,7 | 1,000 | 0,136 | 0,9294 | 0,122682 | **12,27%** |
| **Marco** | 30,7 | 132,7 | 0,974 | 0,323 | 0,7648 | 0,100951 | **10,10%** |
| **Abril** | 30,0 | 237,3 | 0,789 | 0,678 | 0,5138 | 0,067829 | **6,78%** |
| **Maio** | 28,8 | 294,9 | 0,474 | 0,873 | 0,4619 | 0,060971 | **6,10%** |
| **Junho** | 27,6 | 332,5 | 0,158 | 1,000 | 0,0984 | 0,012990 | **1,30%** |
| **Julho** | 27,0 | 279,0 | 0,000 | 0,819 | 0,0432 | 0,005707 | **0,57%** |
| **Agosto** | 27,2 | 139,5 | 0,053 | 0,346 | 0,2633 | 0,034751 | **3,48%** |
| **Setembro** | 28,5 | 66,7 | 0,395 | 0,098 | 0,5948 | 0,078510 | **7,85%** |
| **Outubro** | 29,6 | 42,5 | 0,684 | 0,016 | 0,9469 | 0,124994 | **12,50%** |
| **Novembro** | 30,2 | 37,8 | 0,842 | 0,000 | 1,0750 | 0,141891 | **14,19%** |
| **Dezembro** | 30,5 | 43,2 | 0,921 | 0,018 | 0,9969 | 0,131588 | **13,16%** |
| **TOTAL** | - | - | - | - | - | **1,000000** | **100,00%** |

---

## 5. Desempenho dos Modelos Preditivos (`LOO-CV`, `2002-2026`, N=25)

### 5.1 Escala Anual vs. Escala Mensal Desagregada

| Escala | Modelo | MAE | MSE | RMSE | $R^2$ | MAPE (%) | MedAE | MaxError | EV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anual** ($\times 10^3\text{ m}^3$) | **RFR** | 1.424,53 | 3.094.107,65 | **1.759,01** | **0,8592** | 6,38% | 978,61 | 4.170,55 | **0,8593** |
| **Anual** ($\times 10^3\text{ m}^3$) | **SVR** | **1.279,14** | 3.114.106,49 | 1.764,68 | 0,8583 | **5,64%** | **948,34** | 4.739,56 | **0,8593** |
| **Anual** ($\times 10^3\text{ m}^3$) | **GBR** | 1.431,77 | 3.208.126,48 | 1.791,12 | 0,8540 | 6,71% | 1.376,25 | **3.928,30** | 0,8542 |
| **Anual** ($\times 10^3\text{ m}^3$) | **XGBoost** | 1.722,40 | 4.444.976,71 | 2.108,31 | 0,7977 | 7,95% | 1.578,88 | 5.422,93 | 0,8051 |
| **Anual** ($\times 10^3\text{ m}^3$) | **Ridge** | 1.921,28 | 6.119.252,15 | 2.473,71 | 0,7215 | 8,94% | 1.429,92 | 6.205,31 | 0,7221 |
| **Anual** ($\times 10^3\text{ m}^3$) | **MLR** | 1.862,20 | 6.531.414,15 | 2.555,66 | 0,7028 | 8,50% | 1.315,37 | 7.799,32 | 0,7034 |
| **Mensal** ($\times 10^3\text{ m}^3$) | **RFR** | 118,71 | 27.827,89 | **166,82** | **0,9784** | 6,38% | 87,58 | 591,76 | **0,9784** |
| **Mensal** ($\times 10^3\text{ m}^3$) | **SVR** | **106,60** | 28.007,76 | 167,36 | 0,9783 | **5,64%** | **68,22** | 672,50 | **0,9784** |
| **Mensal** ($\times 10^3\text{ m}^3$) | **GBR** | 119,31 | 28.853,36 | 169,86 | 0,9776 | 6,71% | 84,15 | **557,39** | 0,9777 |
| **Mensal** ($\times 10^3\text{ m}^3$) | **XGBoost** | 143,53 | 39.977,38 | 199,94 | 0,9690 | 7,95% | 113,43 | 769,47 | 0,9699 |
| **Mensal** ($\times 10^3\text{ m}^3$) | **Ridge** | 160,11 | 55.035,54 | 234,60 | 0,9573 | 8,94% | 111,90 | 880,48 | 0,9574 |
| **Mensal** ($\times 10^3\text{ m}^3$) | **MLR** | 155,18 | 58.742,46 | 242,37 | 0,9545 | 8,50% | 93,33 | 1.106,65 | 0,9545 |

### 5.2 Validacao Direta Contra o Consumo Mensal Real Observado (`2023-2026`, 44 meses)

| Modelo | MAE Empirico ($\times 10^3\text{ m}^3$) | RMSE Empirico ($\times 10^3\text{ m}^3$) | MAPE Empirico (%) | MAPE Indice Climaticamente Ponderado (%) |
| :--- | :---: | :---: | :---: | :---: |
| **MLR** | **47,33** | **59,12** | **2,90%** | 46,40% |
| **XGBoost** | 52,26 | 65,19 | 3,18% | 45,67% |
| **SVR** | 54,38 | 65,50 | 3,36% | 46,87% |
| **RFR** | 57,97 | 67,02 | 3,61% | 47,51% |
| **GBR** | 65,26 | 75,30 | 4,01% | 46,65% |
| **Ridge** | 78,37 | 93,77 | 4,75% | **44,40%** |

---

## 6. Estudo de Ablacao: Impacto dos Dados SNIS + Indicadores `2022-2026`

Para verificar quantitativamente o ganho obtido ao integrar o SNIS e os novos indicadores (`2022-2026`), mantive o estudo de ablacao controlado comparando:
* **Configuracao A (Sem SNIS):** `Pop_Urbana`, `Pop_Rural`, `PIB_per_capita`, `Tarifa_residencial` e `Area_Urbana_km2` prevendo `Vol_produzido` (`N=21` anos, `2002-2022`).
* **Configuracao B (Com SNIS + Indicadores 2022-2026):** `PIB_per_capita`, `Tarifa_residencial`, `Idx_Micromedicao` e `Area_Urbana_km2` prevendo `Consumo_pc_m3`, rescalonado para a demanda bruta com `Pop_Total` e `Idx_Perdas` (`N=25` anos, `2002-2026`).

### 6.1 Desempenho Comparativo e Teste de Wilcoxon (`N=21` anos pareados, $\alpha = 0,05$)

| Modelo | $R^2$ Sem SNIS | $R^2$ Com SNIS + 22-26 | $\Delta R^2$ | MAPE Sem SNIS | MAPE Com SNIS + 22-26 | $\Delta\text{MAPE}$ | Wilcoxon $W$ | $p$-valor |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLR** | -0,2702 | **0,7028** | **+0,9730** | 22,81% | **8,50%** | **-14,30 pp** | 6,0 | **0,0000** |
| **Ridge** | -0,1131 | **0,7215** | **+0,8346** | 21,92% | **8,94%** | **-12,98 pp** | 7,0 | **0,0000** |
| **SVR** | -0,1830 | **0,8583** | **+1,0413** | 23,41% | **5,64%** | **-17,77 pp** | 9,0 | **0,0000** |
| **RFR** | 0,4403 | **0,8592** | **+0,4189** | 14,38% | **6,38%** | **-8,00 pp** | 33,0 | **0,0029** |
| **GBR** | 0,5410 | **0,8540** | **+0,3130** | 12,74% | **6,71%** | **-6,03 pp** | 44,0 | **0,0113** |
| **XGBoost** | 0,4139 | **0,7977** | **+0,3838** | 15,44% | **7,95%** | **-7,49 pp** | 33,0 | **0,0029** |
| **MEDIA** | **0,1382** | **0,7989** | **+0,6608** | **18,45%** | **7,35%** | **-11,10 pp** | - | **6/6 ($p<0,05$)** |

### 6.2 Importancia das Variaveis (`RFR`, Configuracao B)
* **Permutation Importance:** `Tarifa_residencial` (`0,2484`), `PIB_per_capita` (`0,2045`), `Area_Urbana_km2` (`0,1691`) e `Idx_Micromedicao` (`0,0350`, representando `5,3%` da importancia direta).
* **Papel estrutural do `Idx_Perdas` (`IN049`):** Ao substituir o indice de perdas variavel por uma constante media no rescalonamento, o $R^2$ cai de `0,8592` para `-1,3263` ($\Delta R^2 = -2,1855$) e o MAPE sobe de `6,38%` para `26,95%` (`+20,57 pp`), confirmando que a dinamica de perdas na rede continua sendo o elemento estrutural mais determinante da demanda bruta.

### 6.3 Graficos do Estudo de Ablacao

| Comparativo de Acuracia ($R^2$ e MAPE) | Dispersao Observado vs Predito (Ablacao) |
| :---: | :---: |
| ![Comparativo R2 vs MAPE](graficos/Ablacao_SNIS_R2_vs_MAPE.png) | ![Scatter Comparativo](graficos/Ablacao_SNIS_Scatter_Comparativo.png) |

| Importancia de Features (Permutacao) | Heatmap de Melhoria Multimetrica ($\Delta$) |
| :---: | :---: |
| ![Importancia das Variaveis](graficos/Ablacao_SNIS_Feature_Importance.png) | ![Heatmap de Ganho](graficos/Ablacao_SNIS_Heatmap_Delta.png) |

*Os resultados numericos consolidados estao em [`csv/Estudo_Ablacao_SNIS.csv`](csv/Estudo_Ablacao_SNIS.csv).*

---

## 7. Projecoes Quinquenais de Demanda Hidrica (`2030-2050`)

Valores consolidados em **milhares de metros cubicos por ano ($\times 10^3\text{ m}^3/\text{ano}$)**:

| Ano | Pop. Total | Pop. Urbana | Pop. Rural | Area Urbana ($\text{km}^2$) | Area Rural ($\text{km}^2$) | Perdas (%) | MLR | Ridge | SVR | RFR | GBR | XGBoost | Media Ensemble | Consumo Efetivo | Vol. Perdido |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2030** | 434.890 | 401.936 | 32.954 | 87,36 | 833,25 | 16,91% | 25.974,7 | 25.758,7 | 23.508,0 | 25.870,6 | 25.082,4 | 24.724,3 | **25.153,1** | 20.900,8 | 4.252,3 |
| **2035** | 465.977 | 434.471 | 31.506 | 96,11 | 824,50 | 10,00% | 27.978,4 | 27.666,2 | 20.739,4 | 25.592,9 | 24.813,1 | 24.458,9 | **25.208,2** | 22.687,3 | 2.520,8 |
| **2040** | 497.064 | 467.005 | 30.059 | 104,86 | 815,75 | 10,00% | 32.387,9 | 31.912,6 | 21.283,5 | 27.300,3 | 26.468,5 | 26.090,7 | **27.573,9** | 24.816,5 | 2.757,4 |
| **2045** | 528.151 | 499.539 | 28.611 | 113,61 | 807,00 | 10,00% | 37.115,6 | 36.459,3 | 22.476,4 | 29.007,7 | 28.123,9 | 27.722,4 | **30.150,9** | 27.135,8 | 3.015,1 |
| **2050** | 559.238 | 532.074 | 27.164 | 122,36 | 798,25 | 10,00% | 42.161,3 | 41.306,2 | 23.787,3 | 30.715,0 | 29.779,2 | 29.354,1 | **32.850,5** | 29.565,5 | 3.285,1 |

*A tabela completa ano a ano encontra-se em [`csv/Projecao_Demanda_Hidrica_2030_2050_Anual.csv`](csv/Projecao_Demanda_Hidrica_2030_2050_Anual.csv).*

---

## 8. Projecao Mensal Detalhada (Exemplo Ano 2030)

Demanda desagregada mes a mes para o ano **2030** em **metros cubicos absolutos ($\text{m}^3/\text{mes}$)**:

| Mes | Peso Sazonal | MLR ($\text{m}^3$) | RFR ($\text{m}^3$) | SVR ($\text{m}^3$) | GBR ($\text{m}^3$) | Media Ensemble ($\text{m}^3$) | Consumo Efetivo ($\text{m}^3$) | Volume de Perda ($\text{m}^3$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Janeiro** | 11,71% | 3.042.598 | 3.030.399 | 2.753.653 | 2.938.071 | **2.946.359** | 2.448.255 | 498.105 |
| **Fevereiro** | 12,27% | 3.186.628 | 3.173.852 | 2.884.004 | 3.077.153 | **3.085.833** | 2.564.147 | 521.683 |
| **Marco** | 10,10% | 2.622.172 | 2.611.659 | 2.373.153 | 2.532.088 | **2.539.231** | 2.109.954 | 429.276 |
| **Abril** | 6,78% | 1.761.838 | 1.754.774 | 1.594.522 | 1.701.311 | **1.706.110** | 1.417.679 | 288.431 |
| **Maio** | 6,10% | 1.583.703 | 1.577.354 | 1.433.304 | 1.529.296 | **1.533.610** | 1.274.341 | 259.269 |
| **Junho** | 1,30% | 337.411 | 336.059 | 305.368 | 325.820 | **326.739** | 271.502 | 55.238 |
| **Julho** | 0,57% | 148.238 | 147.643 | 134.160 | 143.145 | **143.549** | 119.282 | 24.268 |
| **Agosto** | 3,48% | 902.647 | 899.028 | 816.925 | 871.637 | **874.095** | 726.327 | 147.773 |
| **Setembro** | 7,85% | 2.039.274 | 2.031.097 | 1.845.610 | 1.969.215 | **1.974.770** | 1.640.920 | 333.850 |
| **Outubro** | 12,50% | 3.246.681 | 3.233.664 | 2.938.355 | 3.135.143 | **3.143.987** | 2.612.474 | 531.516 |
| **Novembro** | 14,19% | 3.685.576 | 3.670.799 | 3.335.569 | 3.558.960 | **3.568.999** | 2.965.633 | 603.367 |
| **Dezembro** | 13,16% | 3.417.959 | 3.404.255 | 3.093.366 | 3.300.536 | **3.309.846** | 2.750.294 | 559.556 |
| **TOTAL** | **100,00%** | **25.974.725** | **25.870.583** | **23.507.989** | **25.082.375** | **25.153.128** | **20.900.808** | **4.252.332** |

*A serie mensal completa (252 meses de 2030 a 2050) encontra-se em [`csv/Projecao_Demanda_Hidrica_2030_2050_Mensal.csv`](csv/Projecao_Demanda_Hidrica_2030_2050_Mensal.csv).*

---

## 9. Visualizacoes Oficiais

### Projecao Anual vs Mensal Continua (`2030-2050`)
![Demanda Hidrica Anual vs Mensal](graficos/Demanda_Hidrica_Anual_vs_Mensal.png)

### Ciclo Sazonal Medio Mensal (Janeiro a Dezembro)
![Ciclo Sazonal Mensal de Demanda](graficos/Demanda_Ciclo_Sazonal_Mensal.png)

### Dinamica Demografica e Territorial (Populacao e Uso do Solo)
![Evolucao Demografica e Espacial](graficos/Evolucao_Demografica_e_Espacial_2030_2050.png)

### Dispersao: Observado vs Predito (`LOO-CV`)
![Dispersao Observado vs Predito](graficos/Demanda_Scatter_TodosModelos.png)

### Heatmap de Metricas de Avaliacao
![Heatmap de Metricas](graficos/Demanda_Heatmap_Metricas.png)

---

## 10. Como Reproduzir os Resultados

```bash
# 1. Instalar as dependencias necessarias
pip install numpy pandas scikit-learn xgboost matplotlib seaborn scipy openpyxl

# 2. Integrar os novos indicadores (2022-2026) ao banco de dados
python database/integrar_indicadores.py

# 3. Executar o pipeline principal de previsao (Anual + Mensal + Projecoes)
python demanda_hidrica_anual_e_mensal.py

# 4. Executar o estudo estatistico de ablacao
python estudo_ablacao_snis.py
```
