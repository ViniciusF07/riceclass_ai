"""Confere a equivalência do Pipeline exportado e o contrato de carga do Streamlit."""

import json
from hashlib import sha256
from shutil import copy2, copytree

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

import inferencia as inf
from exportar_pkl import SHA256_ORIGINAL, exportar_pkl


def test_pkl_equivale_ao_original_no_teste_fixo():
    pasta = inf.RAIZ / "modelos"
    original = pasta / "modelo.joblib"
    pkl = pasta / inf.ARQUIVO_MODELO
    assert pkl.is_file()
    novo, meta = inf.carregar_modelo(pasta)
    assert sha256(pkl.read_bytes()).hexdigest() == meta["sha256_modelo_pkl"]
    assert sha256(original.read_bytes()).hexdigest() == meta["sha256_modelo"] == SHA256_ORIGINAL
    anterior = joblib.load(original)

    for modelo in (anterior, novo):
        assert type(modelo) is Pipeline
        assert list(modelo.named_steps) == ["padronizacao", "classificador"]
        assert type(modelo[0]) is StandardScaler
        assert type(modelo[1]) is LogisticRegression
        assert modelo.feature_names_in_.tolist() == meta["atributos_em_ordem"]
        assert modelo.classes_.tolist() == meta["classes"]
        assert modelo.n_features_in_ == 7
        assert modelo[0].n_samples_seen_ == meta["n_treino_final"] == 3048
        assert modelo[0].get_params() == meta["padronizacao"]["params"]
        assert modelo[1].get_params() == meta["hiperparametros"]
    assert anterior.get_params(deep=False)["memory"] == novo.get_params(deep=False)["memory"]
    assert anterior.verbose == novo.verbose
    for atributo in ("mean_", "var_", "scale_", "n_samples_seen_", "feature_names_in_", "n_features_in_"):
        np.testing.assert_array_equal(getattr(anterior[0], atributo), getattr(novo[0], atributo))
    for atributo in ("coef_", "intercept_", "n_iter_", "classes_", "n_features_in_"):
        np.testing.assert_array_equal(getattr(anterior[1], atributo), getattr(novo[1], atributo))

    raiz = inf.RAIZ
    ids = json.loads((raiz / "resultados/divisao.json").read_text(encoding="utf-8"))["teste"]
    teste = pd.read_csv(raiz / "dados/rice.csv", float_precision="round_trip").loc[ids]
    referencia = pd.read_csv(raiz / "resultados/previsoes_teste.csv", index_col="id_linha_arff")
    assert len(ids) == 762 and referencia.index.tolist() == ids
    np.testing.assert_array_equal(teste["Class"], referencia["classe_real"])
    entradas = teste[meta["atributos_em_ordem"]]
    real = teste["Class"]
    for modelo in (anterior, novo):
        previstas = modelo.predict(entradas)
        np.testing.assert_array_equal(previstas, referencia["E01"])
        assert accuracy_score(real, previstas) == meta["teste_fixo"]["acuracia"]
        assert f1_score(real, previstas, average="macro") == meta["teste_fixo"]["f1_macro"]
        assert confusion_matrix(real, previstas, labels=meta["classes"]).tolist() == (
            meta["teste_fixo"]["matriz_confusao"]
        )
    np.testing.assert_allclose(novo.predict_proba(entradas), anterior.predict_proba(entradas),
                               rtol=1e-12, atol=1e-14)


def test_exportacao_reproduzivel_e_rejeita_origem_alterada(tmp_path):
    origem = inf.RAIZ / "modelos"
    for nome in ("modelo.joblib", "metadata.json"):
        copy2(origem / nome, tmp_path / nome)
    meta = json.loads((tmp_path / "metadata.json").read_text(encoding="utf-8"))
    assert exportar_pkl(tmp_path) == meta["sha256_modelo_pkl"]
    pkl = tmp_path / inf.ARQUIVO_MODELO
    assert pkl.read_bytes() == (origem / inf.ARQUIVO_MODELO).read_bytes()
    joblib_original = tmp_path / "modelo.joblib"
    assert sha256(joblib_original.read_bytes()).hexdigest() == SHA256_ORIGINAL
    with joblib_original.open("ab") as arquivo:
        arquivo.write(b"x")
    with pytest.raises(ValueError, match="original auditado"):
        exportar_pkl(tmp_path)
    assert sha256(pkl.read_bytes()).hexdigest() == meta["sha256_modelo_pkl"]


def test_streamlit_usa_pkl_e_exibe_erro_sem_ele(tmp_path, monkeypatch):
    raiz = inf.RAIZ
    pasta = tmp_path / "modelos"
    pasta.mkdir()
    for nome in (inf.ARQUIVO_MODELO, "metadata.json"):
        copy2(raiz / "modelos" / nome, pasta / nome)
    for nome in ("dados", "resultados"):
        copytree(raiz / nome, tmp_path / nome)
    log = tmp_path / "logs/previsoes.csv"
    monkeypatch.setattr(inf, "RAIZ", tmp_path)
    monkeypatch.setattr(inf, "LOG", log)

    app = AppTest.from_file(str(raiz / "app.py"), default_timeout=20).run()
    assert not app.exception and not app.error
    next(b for b in app.button if b.label == "Usar exemplo Cammeo").click().run()
    next(b for b in app.button if b.label == "Classificar grão").click().run()
    assert app.success and log.is_file()

    (pasta / inf.ARQUIVO_MODELO).unlink()
    copy2(raiz / "modelos/modelo.joblib", pasta / "modelo.joblib")
    app.run()
    assert not app.exception and not app.button
    assert any("modelo.pkl está ausente" in aviso.value for aviso in app.error)
