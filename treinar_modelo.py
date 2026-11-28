"""Executa a Fase 01 e grava os artefatos usados no notebook e na defesa."""

import json
import platform
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from time import perf_counter
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from analise_dados import (
    ALVO, ATRIBUTOS, CLASSES, DADOS, RAIZ, RESULTADOS, auditar_dados, carregar_dados,
    gerar_graficos_eda, salvar_grafico, validar_dados,
)
from matplotlib import pyplot as plt

SEMENTE = 42
MODELOS = RAIZ / "modelos"


@dataclass(frozen=True)
class Experimento:
    numero: str
    algoritmo: str
    mudanca: str
    atributos: tuple = tuple(ATRIBUTOS)
    k: int = 5
    metade: bool = False

    def pipeline(self):
        if self.algoritmo == "Regressão logística":
            modelo = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        elif self.algoritmo == "Árvore de decisão":
            modelo = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=SEMENTE)
        else:
            modelo = KNeighborsClassifier(n_neighbors=self.k, weights="uniform", metric="minkowski", p=2)
        scaler = "passthrough" if self.algoritmo == "Árvore de decisão" else StandardScaler()
        return Pipeline([("padronizacao", scaler), ("classificador", modelo)])


EXPERIMENTOS = (
    Experimento("E01", "Regressão logística", "Referência inicial"),
    Experimento("E02", "Árvore de decisão", "Troca para árvore sem padronização"),
    Experimento("E03", "KNN", "Troca para KNN com K=5; referência para E04 a E06"),
    Experimento("E04", "KNN", "K de 5 para 3 em relação a E03", k=3),
    Experimento("E05", "KNN", "Remove Major_Axis_Length de E03",
                atributos=tuple(a for a in ATRIBUTOS if a != "Major_Axis_Length")),
    Experimento("E06", "KNN", "Usa metade do treino de E03", metade=True),
)


def gravar_json(caminho, objeto):
    caminho.write_text(json.dumps(objeto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def metade_estratificada(ids, alvo):
    metade, _ = train_test_split(ids, train_size=0.5, stratify=alvo.loc[ids], random_state=SEMENTE)
    return np.sort(metade)


def preparar_divisoes(dados):
    """Cria o teste uma vez e reutiliza os mesmos folds para todos os candidatos."""
    alvo = dados[ALVO]
    treino, teste = train_test_split(
        dados.index.to_numpy(), test_size=0.2, random_state=SEMENTE, stratify=alvo,
    )
    treino, teste = np.sort(treino), np.sort(teste)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    folds = []
    for numero, (pos_ajuste, pos_validacao) in enumerate(cv.split(treino, alvo.loc[treino]), 1):
        ids_ajuste = treino[pos_ajuste]
        folds.append({
            "fold": numero,
            "treino": ids_ajuste.tolist(),
            "validacao": treino[pos_validacao].tolist(),
            "treino_E06": metade_estratificada(ids_ajuste, alvo).tolist(),
        })
    return {
        "id": "Posição do registro no ARFF após @DATA, iniciando em zero",
        "random_state": SEMENTE,
        "treino": treino.tolist(),
        "teste": teste.tolist(),
        "treino_E06": metade_estratificada(treino, alvo).tolist(),
        "folds": folds,
    }


def ajustar(dados, experimento, ids):
    pipeline = experimento.pipeline()
    treino = dados.loc[ids, list(experimento.atributos)]
    alvo = dados.loc[ids, ALVO]
    inicio = perf_counter()
    pipeline.fit(treino, alvo)
    return pipeline, perf_counter() - inicio


def validar_experimentos(dados_treino, divisoes):
    """Faz a seleção usando apenas registros que pertencem ao treino."""
    validacao = {}
    for exp in EXPERIMENTOS:
        resultados = []
        for fold in divisoes["folds"]:
            ids = fold["treino_E06"] if exp.metade else fold["treino"]
            modelo, tempo = ajustar(dados_treino, exp, ids)
            dados_val = dados_treino.loc[fold["validacao"]]
            previsao = modelo.predict(dados_val[list(exp.atributos)])
            resultados.append({
                "fold": fold["fold"],
                "n_treino": len(ids),
                "n_validacao": len(dados_val),
                "f1_macro": f1_score(dados_val[ALVO], previsao, average="macro"),
                "tempo_treino_s": tempo,
            })
        valores = [linha["f1_macro"] for linha in resultados]
        validacao[exp.numero] = {
            "f1_macro_medio": float(np.mean(valores)),
            "f1_macro_desvio": float(np.std(valores, ddof=1)),
            "folds": resultados,
        }
    return validacao


def selecionar_experimento(validacao):
    """Prioriza F1 médio, menor desvio em empate e ordem em novo empate."""
    return sorted(EXPERIMENTOS, key=lambda exp: (
        -validacao[exp.numero]["f1_macro_medio"],
        validacao[exp.numero]["f1_macro_desvio"],
        exp.numero,
    ))[0]


def avaliar_teste(dados, divisoes, experimento):
    ids = divisoes["treino_E06"] if experimento.metade else divisoes["treino"]
    modelo, tempo = ajustar(dados, experimento, ids)
    teste = dados.loc[divisoes["teste"]]
    y_real = teste[ALVO]
    previsao = modelo.predict(teste[list(experimento.atributos)])
    relatorio = classification_report(y_real, previsao, labels=CLASSES, output_dict=True)
    return {
        "n_treino": len(ids),
        "n_teste": len(teste),
        "atributos": list(experimento.atributos),
        "hiperparametros": modelo.named_steps["classificador"].get_params(),
        "f1_macro": f1_score(y_real, previsao, average="macro"),
        "acuracia": accuracy_score(y_real, previsao),
        "tempo_treino_s": tempo,
        "por_classe": {classe: relatorio[classe] for classe in CLASSES},
        "matriz_confusao": confusion_matrix(y_real, previsao, labels=CLASSES).tolist(),
    }, previsao


def criar_tabela(validacao, testes):
    decisoes = {
        "E01": "Referência com modelo linear e 7 atributos.",
        "E02": "Árvore sem limite explícito de profundidade e sem padronização.",
        "E03": "Referência de KNN para as três alterações seguintes.",
    }
    linhas = []
    for exp in EXPERIMENTOS:
        cv, teste = validacao[exp.numero], testes[exp.numero]
        observacao = decisoes.get(exp.numero)
        if observacao is None:
            delta_cv = 100 * (cv["f1_macro_medio"] - validacao["E03"]["f1_macro_medio"])
            delta_teste = 100 * (teste["f1_macro"] - testes["E03"]["f1_macro"])
            observacao = f"F1 macro vs. E03: {delta_cv:+.2f} p.p. na validação e {delta_teste:+.2f} p.p. no teste."
        linhas.append({
            "experimento": exp.numero,
            "algoritmo": exp.algoritmo,
            "o_que_mudou": exp.mudanca,
            "n_treino": teste["n_treino"],
            "n_atributos": len(exp.atributos),
            "f1_macro_cv_media": cv["f1_macro_medio"],
            "f1_macro_cv_desvio": cv["f1_macro_desvio"],
            "f1_macro_teste": teste["f1_macro"],
            "acuracia_teste": teste["acuracia"],
            "tempo_treino_s": teste["tempo_treino_s"],
            "observacao": observacao,
        })
    return pd.DataFrame(linhas)


def gerar_graficos_resultados(tabela, experimentos_teste, vencedor):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    x = np.arange(len(tabela))
    validacao = tabela["f1_macro_cv_media"] * 100
    desvio = tabela["f1_macro_cv_desvio"] * 100
    teste = tabela["f1_macro_teste"] * 100
    ax.errorbar(x - 0.11, validacao, yerr=desvio, fmt="o", capsize=4, color="#0d766f",
                label="Validação (média ± desvio padrão)")
    ax.scatter(x + 0.11, teste, marker="s", color="#a9511f", label="Teste fixo")
    ax.set(xticks=x, xticklabels=tabela["experimento"], ylabel="F1 macro (%)",
           title="Desempenho dos seis experimentos")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    salvar_grafico(fig, "06_comparacao_f1")

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    matriz = np.array(experimentos_teste[vencedor.numero]["matriz_confusao"])
    ConfusionMatrixDisplay(matriz, display_labels=CLASSES).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d",
    )
    ax.set(title=f"Matriz de confusão no teste · {vencedor.numero}",
           xlabel="Variedade prevista", ylabel="Variedade real")
    salvar_grafico(fig, "07_matriz_confusao")


def persistir_modelo(dados, divisoes, vencedor, previsao_teste, validacao, teste):
    ids = divisoes["treino_E06"] if vencedor.metade else divisoes["treino"]
    pipeline, tempo = ajustar(dados, vencedor, ids)
    x_teste = dados.loc[divisoes["teste"], list(vencedor.atributos)]
    antes = pipeline.predict(x_teste)
    np.testing.assert_array_equal(antes, previsao_teste)
    caminho = MODELOS / "modelo.joblib"
    joblib.dump(pipeline, caminho, compress=3)
    recarregado = joblib.load(caminho)
    np.testing.assert_array_equal(antes, recarregado.predict(x_teste))
    bibliotecas = ["numpy", "pandas", "matplotlib", "scipy", "scikit-learn", "joblib",
                   "notebook", "nbconvert", "pytest", "streamlit"]
    scaler = pipeline.named_steps["padronizacao"]
    return {
        "experimento": vencedor.numero,
        "algoritmo": vencedor.algoritmo,
        "classificador": type(pipeline.named_steps["classificador"]).__name__,
        "hiperparametros": teste["hiperparametros"],
        "padronizacao": scaler if isinstance(scaler, str) else {
            "classe": type(scaler).__name__, "params": scaler.get_params(),
        },
        "atributos_em_ordem": list(vencedor.atributos),
        "classes": pipeline.named_steps["classificador"].classes_.tolist(),
        "criterio_de_selecao": "Maior F1 macro médio nos 5 folds de treino; empate por menor desvio e número.",
        "validacao_cruzada": validacao,
        "teste_fixo": teste,
        "n_treino_final": len(ids),
        "tempo_retreino_s": tempo,
        "previsoes_iguais_apos_joblib": True,
        "sha256_modelo": sha256(caminho.read_bytes()).hexdigest(),
        "data_treinamento": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "versoes": {pacote: version(pacote) for pacote in bibliotecas},
    }


def salvar_analise(dados, auditoria):
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    dados.to_csv(DADOS / "rice.csv", index=False)
    dados[ATRIBUTOS].describe().T.to_csv(RESULTADOS / "estatisticas_descritivas.csv")
    medianas = dados.groupby(ALVO)[ATRIBUTOS].median()
    medianas.to_csv(RESULTADOS / "medianas_por_classe.csv")
    gravar_json(RESULTADOS / "auditoria_dados.json", auditoria)
    gerar_graficos_eda(dados)


def avaliar_experimentos_teste(dados, divisoes):
    testes, previsoes = {}, {}
    for exp in EXPERIMENTOS:
        testes[exp.numero], previsoes[exp.numero] = avaliar_teste(dados, divisoes, exp)
    return testes, previsoes


def salvar_resultados(dados, divisoes, validacao, vencedor, testes, previsoes, tabela):
    gravar_json(RESULTADOS / "divisao.json", divisoes)
    tabela.to_csv(RESULTADOS / "experimentos.csv", index=False)
    previsoes_teste = dados.loc[divisoes["teste"], [ALVO]].rename(columns={ALVO: "classe_real"})
    previsoes_teste.assign(**previsoes).to_csv(RESULTADOS / "previsoes_teste.csv")
    gravar_json(RESULTADOS / "metricas.json", {
        "classes_na_ordem_da_matriz": CLASSES,
        "experimento_selecionado": vencedor.numero,
        "validacao_cruzada": validacao,
        "teste_fixo": testes,
    })
    gerar_graficos_resultados(tabela, testes, vencedor)


def retreinar_e_salvar(dados, divisoes, vencedor, validacao, testes, previsoes):
    MODELOS.mkdir(parents=True, exist_ok=True)
    metadata = persistir_modelo(dados, divisoes, vencedor, previsoes[vencedor.numero],
                               validacao[vencedor.numero], testes[vencedor.numero])
    gravar_json(MODELOS / "metadata.json", metadata)
    return metadata


def main():
    dados = carregar_dados()
    auditoria = auditar_dados(dados)
    dados = validar_dados(dados, auditoria)
    salvar_analise(dados, auditoria)
    divisoes = preparar_divisoes(dados)
    validacao = validar_experimentos(dados.loc[divisoes["treino"]], divisoes)
    vencedor = selecionar_experimento(validacao)
    testes, previsoes = avaliar_experimentos_teste(dados, divisoes)
    tabela = criar_tabela(validacao, testes)
    salvar_resultados(dados, divisoes, validacao, vencedor, testes, previsoes, tabela)
    metadata = retreinar_e_salvar(dados, divisoes, vencedor, validacao, testes, previsoes)
    return dados, auditoria, divisoes, tabela, metadata


if __name__ == "__main__":
    _, _, _, tabela, metadata = main()
    print(tabela[["experimento", "f1_macro_cv_media", "f1_macro_teste", "acuracia_teste"]]
          .to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"Experimento selecionado pela validação cruzada: {metadata['experimento']}")
