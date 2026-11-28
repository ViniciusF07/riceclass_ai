"""Verificações científicas dos artefatos gerados pelo script ou notebook."""

import json
from collections import Counter
from hashlib import sha256

import joblib
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from analise_dados import ALVO, ATRIBUTOS, CLASSES, DADOS, RAIZ, RESULTADOS, carregar_dados


def ler_json(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


def test_dados_originais_e_csv_preservam_registros():
    arff = (DADOS / "rice_original.arff").read_bytes()
    assert sha256(arff).hexdigest() == "1af97883100c89de2ea2972f7a28d428f4f1c14711a61defc0b0569e9eb65665"
    base = carregar_dados()
    csv = pd.read_csv(DADOS / "rice.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(base.reset_index(drop=True), csv, check_exact=True)
    assert base[ALVO].value_counts().to_dict() == {"Cammeo": 1630, "Osmancik": 2180}
    assert not base.isna().any().any()
    assert not base[ATRIBUTOS].duplicated().any()


def test_particoes_e_reducao_estratificada_sem_vazamento():
    base = carregar_dados()
    div = ler_json(RESULTADOS / "divisao.json")
    treino, teste = set(div["treino"]), set(div["teste"])
    assert (len(treino), len(teste)) == (3048, 762)
    assert treino.isdisjoint(teste) and treino | teste == set(base.index)
    assert base.loc[sorted(teste), ALVO].value_counts().to_dict() == {"Cammeo": 326, "Osmancik": 436}
    frequencia_validacao = Counter()

    def conferir_metade(ids, metade):
        assert len(metade) == len(set(metade)) == len(ids) // 2
        assert set(metade) <= set(ids)
        total = base.loc[ids, ALVO].value_counts()
        reduzido = base.loc[metade, ALVO].value_counts()
        assert ((total / 2 - reduzido).abs() <= 1).all()

    conferir_metade(div["treino"], div["treino_E06"])
    assert len(div["folds"]) == 5
    for fold in div["folds"]:
        ajuste, validacao = set(fold["treino"]), set(fold["validacao"])
        assert ajuste.isdisjoint(validacao) and ajuste | validacao == treino
        assert len(validacao) == len(fold["validacao"])
        frequencia_validacao.update(validacao)
        conferir_metade(fold["treino"], fold["treino_E06"])
    assert frequencia_validacao == Counter({linha: 1 for linha in treino})


def test_metricas_dos_seis_experimentos_e_selecao():
    base = carregar_dados()
    div = ler_json(RESULTADOS / "divisao.json")
    metricas = ler_json(RESULTADOS / "metricas.json")
    pred = pd.read_csv(RESULTADOS / "previsoes_teste.csv", index_col="id_linha_arff")
    ids = ["E01", "E02", "E03", "E04", "E05", "E06"]
    assert pred.columns.tolist() == ["classe_real"] + ids
    assert pred.index.tolist() == div["teste"]
    np.testing.assert_array_equal(pred["classe_real"], base.loc[div["teste"], ALVO])
    for exp in ids:
        resultado = metricas["teste_fixo"][exp]
        assert resultado["n_teste"] == len(pred)
        assert resultado["n_treino"] == (1524 if exp == "E06" else 3048)
        atributos = [a for a in ATRIBUTOS if exp != "E05" or a != "Major_Axis_Length"]
        assert resultado["atributos"] == atributos
        assert resultado["f1_macro"] == f1_score(pred["classe_real"], pred[exp], average="macro")
        assert resultado["acuracia"] == accuracy_score(pred["classe_real"], pred[exp])
        assert resultado["matriz_confusao"] == confusion_matrix(
            pred["classe_real"], pred[exp], labels=CLASSES,
        ).tolist()
        validacao = metricas["validacao_cruzada"][exp]
        for fold, divisao in zip(validacao["folds"], div["folds"], strict=True):
            assert fold["n_treino"] == len(divisao["treino_E06" if exp == "E06" else "treino"])
            assert fold["n_validacao"] == len(divisao["validacao"])
    melhor = max(ids, key=lambda exp: metricas["validacao_cruzada"][exp]["f1_macro_medio"])
    assert metricas["experimento_selecionado"] == melhor


def test_pipeline_serializado_e_scaler_ajustado_so_no_treino():
    base = carregar_dados()
    div = ler_json(RESULTADOS / "divisao.json")
    metadata = ler_json(RAIZ / "modelos" / "metadata.json")
    artefato = RAIZ / "modelos" / "modelo.joblib"
    assert sha256(artefato.read_bytes()).hexdigest() == metadata["sha256_modelo"]
    pipeline = joblib.load(artefato)
    assert isinstance(pipeline, Pipeline)
    atributos = metadata["atributos_em_ordem"]
    assert pipeline.feature_names_in_.tolist() == atributos
    assert pipeline.classes_.tolist() == CLASSES
    scaler = pipeline.named_steps["padronizacao"]
    ids_treino = div["treino_E06" if metadata["experimento"] == "E06" else "treino"]
    if isinstance(scaler, StandardScaler):
        assert scaler.n_samples_seen_ == len(ids_treino)
        np.testing.assert_allclose(scaler.mean_, base.loc[ids_treino, atributos].mean())
    esperado = pd.read_csv(RESULTADOS / "previsoes_teste.csv")[metadata["experimento"]]
    np.testing.assert_array_equal(pipeline.predict(base.loc[div["teste"], atributos]), esperado)


def test_notebook_executado_sem_erros():
    caminho = RAIZ / "notebooks" / "01_analise_e_experimentos.ipynb"
    notebook = nbformat.read(caminho, as_version=4)
    nbformat.validate(notebook)
    celulas = [celula for celula in notebook.cells if celula.cell_type == "code"]
    assert [celula.execution_count for celula in celulas] == list(range(1, len(celulas) + 1))
    saidas = [saida for celula in celulas for saida in celula.outputs]
    assert all(saida.output_type != "error" for saida in saidas)
    assert sum("image/png" in saida.get("data", {}) for saida in saidas) == 7
