"""Leitura da base original, auditoria e gráficos exploratórios."""

from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
DADOS = RAIZ / "dados"
RESULTADOS = RAIZ / "resultados"
GRAFICOS = RESULTADOS / "graficos"
ATRIBUTOS = [
    "Area", "Perimeter", "Major_Axis_Length", "Minor_Axis_Length",
    "Eccentricity", "Convex_Area", "Extent",
]
CLASSES = ["Cammeo", "Osmancik"]
ALVO = "Class"
CORES = ["#0d766f", "#a9511f"]
ROTULOS = [
    "Área (px²)", "Perímetro (px)", "Eixo maior (px)", "Eixo menor (px)",
    "Excentricidade", "Área convexa (px²)", "Extensão",
]


def carregar_dados():
    """Lê o ARFF oficial sem modificar o arquivo nem arredondar as medidas."""
    cabecalho, corpo = (DADOS / "rice_original.arff").read_text(
        encoding="utf-8"
    ).split("@DATA", maxsplit=1)
    colunas = [
        linha.split()[1] for linha in cabecalho.splitlines()
        if linha.upper().startswith("@ATTRIBUTE ")
    ]
    if colunas != ATRIBUTOS + [ALVO]:
        raise ValueError(f"Esquema ARFF diferente do esperado: {colunas}")
    dados = pd.read_csv(
        StringIO(corpo), names=colunas, comment="%", na_values=["?"],
        float_precision="round_trip",
    )
    dados.index.name = "id_linha_arff"
    return dados


def auditar_dados(dados):
    """Conta problemas de qualidade e destaca valores fora das cercas de Tukey."""
    numericos = dados[ATRIBUTOS]
    repetidos = dados.loc[dados.duplicated(subset=ATRIBUTOS, keep=False)]
    conflitos = repetidos.groupby(ATRIBUTOS, dropna=False)[ALVO].nunique()
    q1, q3 = numericos.quantile(0.25), numericos.quantile(0.75)
    iqr = q3 - q1
    limites = pd.DataFrame({"inferior": q1 - 1.5 * iqr, "superior": q3 + 1.5 * iqr})
    fora = numericos.lt(limites["inferior"]) | numericos.gt(limites["superior"])
    return {
        "registros": len(dados),
        "colunas": len(dados.columns),
        "tipos": dados.dtypes.astype(str).to_dict(),
        "classes": dados[ALVO].value_counts().to_dict(),
        "ausentes": dados.isna().sum().to_dict(),
        "duplicatas_extras": int(dados.duplicated().sum()),
        "linhas_com_atributos_repetidos": len(repetidos),
        "grupos_de_atributos_com_classes_conflitantes": int((conflitos > 1).sum()),
        "nao_finitos_por_atributo": (~np.isfinite(numericos)).sum().to_dict(),
        "medidas_nao_positivas": int((numericos <= 0).any(axis=1).sum()),
        "proporcoes_fora_de_0_a_1": int(
            (~dados[["Eccentricity", "Extent"]].apply(lambda coluna: coluna.between(0, 1)))
            .any(axis=1).sum()
        ),
        "eixo_maior_menor_que_eixo_menor": int(
            (dados["Major_Axis_Length"] < dados["Minor_Axis_Length"]).sum()
        ),
        "area_maior_que_area_convexa": int((dados["Area"] > dados["Convex_Area"]).sum()),
        "extremos_por_atributo": fora.sum().to_dict(),
        "linhas_com_algum_extremo": int(fora.any(axis=1).sum()),
        "cercas_1_5_iqr": limites.to_dict(orient="index"),
    }


def validar_dados(dados, auditoria):
    """Protege o protocolo contra alteração da base e duplicatas entre partições."""
    if dados.shape != (3810, 8) or set(dados[ALVO]) != set(CLASSES):
        raise ValueError("Dimensões ou classes diferentes da base UCI esperada.")
    if sum(auditoria["ausentes"].values()) or sum(auditoria["nao_finitos_por_atributo"].values()):
        raise ValueError("Foram encontrados valores ausentes ou não finitos.")
    if auditoria["linhas_com_atributos_repetidos"]:
        raise ValueError("Há perfis repetidos. Revise a divisão antes de treinar.")
    # A auditoria desta edição torna desnecessário remover linhas ou imputar valores.
    return dados


def salvar_grafico(figura, nome):
    GRAFICOS.mkdir(parents=True, exist_ok=True)
    figura.savefig(GRAFICOS / f"{nome}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figura)


def gerar_graficos_eda(dados):
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    contagens = dados[ALVO].value_counts().reindex(CLASSES)
    barras = ax.bar(CLASSES, contagens, color=CORES, width=0.55)
    ax.bar_label(barras, labels=[f"{n} ({n / len(dados):.1%})" for n in contagens], padding=5)
    ax.set(ylim=(0, max(contagens) * 1.19), title="Distribuição das variedades", ylabel="Grãos")
    salvar_grafico(fig, "01_classes")

    fig, eixos = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    for ax, atributo, rotulo in zip(eixos.flat, ATRIBUTOS, ROTULOS):
        bins = np.histogram_bin_edges(dados[atributo], bins=24)
        for classe, cor in zip(CLASSES, CORES):
            ax.hist(dados.loc[dados[ALVO] == classe, atributo], bins=bins, density=True,
                    alpha=0.58, color=cor, label=classe)
        ax.set(xlabel=rotulo, ylabel="Densidade")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))
    eixos.flat[-1].axis("off")
    handles, labels = eixos.flat[0].get_legend_handles_labels()
    eixos.flat[-1].legend(handles, labels, loc="center", frameon=False)
    fig.suptitle("Distribuição das medidas por variedade")
    salvar_grafico(fig, "02_atributos")

    fig, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
    for classe, cor in zip(CLASSES, CORES):
        grupo = dados.loc[dados[ALVO] == classe]
        ax.scatter(grupo["Major_Axis_Length"], grupo["Minor_Axis_Length"],
                   s=8, alpha=0.28, color=cor, linewidths=0, label=classe)
    ax.legend(markerscale=2)
    ax.set(title="Comprimento e largura dos grãos", xlabel="Eixo maior (px)", ylabel="Eixo menor (px)")
    salvar_grafico(fig, "03_eixos")

    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    caixa = ax.boxplot([dados.loc[dados[ALVO] == c, "Area"] for c in CLASSES],
                      tick_labels=CLASSES, patch_artist=True,
                      medianprops={"color": "white", "linewidth": 2},
                      flierprops={"markersize": 3, "alpha": 0.35})
    for caixa_classe, cor in zip(caixa["boxes"], CORES):
        caixa_classe.set_facecolor(cor)
    ax.set(title="Área dos grãos por variedade", ylabel="Área (px²)")
    salvar_grafico(fig, "04_area")

    correlacao = dados[ATRIBUTOS].corr()
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    mapa = ax.imshow(correlacao, cmap="RdBu", vmin=-1, vmax=1)
    ax.set_xticks(range(len(ROTULOS)), ROTULOS, rotation=35, ha="right")
    ax.set_yticks(range(len(ROTULOS)), ROTULOS)
    for (i, j), valor in np.ndenumerate(correlacao.to_numpy()):
        ax.text(j, i, f"{valor:.2f}", ha="center", va="center",
                color="white" if abs(valor) > 0.65 else "black")
    ax.set_title("Correlação de Pearson entre as medidas")
    fig.colorbar(mapa, ax=ax, shrink=0.78)
    salvar_grafico(fig, "05_correlacao")
