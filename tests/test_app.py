import json
from datetime import datetime

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import inferencia as inf


@pytest.fixture
def dados_app():
    modelo, meta = inf.carregar_modelo(inf.RAIZ / "modelos")
    dados = pd.read_csv(inf.RAIZ / "dados/rice.csv", float_precision="round_trip")
    divisao = json.loads((inf.RAIZ / "resultados/divisao.json").read_text(encoding="utf-8"))
    return modelo, meta, dados.loc[sorted(divisao["teste"])]


@pytest.mark.parametrize(("alteracao", "mensagem"), [
    ({"Area": None}, "Preencha"), ({"Perimeter": float("inf")}, "finito"),
    ({"Extent": float("nan")}, "finito"), ({"Perimeter": -1}, "maior que zero"),
    ({"Eccentricity": 1.1}, "entre 0 e 1"), ({"Area": 100.5}, "inteiro"),
    ({"Area": 30_000}, "menor ou igual"), ({"Major_Axis_Length": 50}, "maior ou igual"),
])
def test_validacao_de_entrada(dados_app, alteracao, mensagem):
    _, meta, teste = dados_app
    valores = teste.iloc[0].to_dict() | alteracao
    with pytest.raises(ValueError, match=mensagem):
        inf.preparar_entrada(valores, meta["atributos_em_ordem"])
    valores = teste.iloc[0].to_dict() | {"Perimeter": 700}
    assert inf.preparar_entrada(valores, meta["atributos_em_ordem"]).at[0, "Perimeter"] == 700


def botao(app, rotulo):
    return next(item for item in app.button if item.label == rotulo)


def test_fluxo_previsao_historico_e_rerun(tmp_path, monkeypatch, dados_app):
    log = tmp_path / "logs" / "previsoes.csv"
    monkeypatch.setattr(inf, "LOG", log)
    modelo, meta, teste = dados_app
    ordem = meta["atributos_em_ordem"]
    app = AppTest.from_file(str(inf.RAIZ / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert tuple(entrada.key for entrada in app.number_input) == tuple(ordem)
    assert app.dataframe[0].value.shape[0] == 6
    assert any("Nenhuma previsão" in aviso.value for aviso in app.info)
    botao(app, "Classificar grão").click().run()
    assert app.error and not log.exists()
    anteriores = b""
    osmancik = teste.loc[teste.Class == "Osmancik", ordem]
    primeiro_acerto = osmancik.index[modelo.predict(osmancik) == "Osmancik"].min()
    casos = [("Cammeo", 1), ("Osmancik", 1631), ("Osmancik correto", primeiro_acerto)]
    for n, (rotulo, indice) in enumerate(casos, 1):
        botao(app, f"Usar exemplo {rotulo}").click().run()
        assert inf.exportar_historico(log) == anteriores
        linha = teste.loc[[indice], ordem]
        esperado = modelo.predict(linha)[0]
        prob = modelo.predict_proba(linha)[0, list(modelo.classes_).index(esperado)]
        botao(app, "Classificar grão").click().run()
        assert not app.exception and not app.error and app.success
        avaliacao = "acertou" if esperado == teste.at[indice, "Class"] else "errou"
        assert any(f"ID {indice}" in m.value and avaliacao in m.value for m in app.markdown)
        atual = inf.exportar_historico(log)
        assert atual.startswith(anteriores)
        assert atual.count(b"classe_prevista") == 1
        quadro = pd.read_csv(log, float_precision="round_trip")
        assert quadro.shape[0] == n
        registro = quadro.iloc[-1]
        assert registro.classe_prevista == esperado and registro.experimento == meta["experimento"]
        assert registro.probabilidade == pytest.approx(prob)
        assert registro[ordem].to_dict() == linha.iloc[0].to_dict()
        assert registro.fuso == "America/Sao_Paulo"
        assert datetime.fromisoformat(f"{registro.data}T{registro.hora}").utcoffset() is not None
        assert app.dataframe[-1].value.shape[0] == n
        assert app.get("download_button")
        app.run()
        assert inf.exportar_historico(log) == atual
        anteriores = atual
    app.number_input[0].set_value(int(linha.iloc[0]["Area"]) - 1)
    botao(app, "Classificar grão").click().run()
    assert app.success and not any("classe real **" in m.value for m in app.markdown)


def test_hash_incorreto_bloqueia_carregamento(tmp_path):
    pasta = inf.RAIZ / "modelos"
    (tmp_path / "metadata.json").write_bytes((pasta / "metadata.json").read_bytes())
    (tmp_path / inf.ARQUIVO_MODELO).write_bytes((pasta / inf.ARQUIVO_MODELO).read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        inf.carregar_modelo(tmp_path)


def test_artefato_ausente_e_metadados_invalidos(tmp_path, monkeypatch):
    pasta = tmp_path / "modelos"
    pasta.mkdir()
    with pytest.raises(FileNotFoundError):
        inf.carregar_modelo(pasta)
    caminho = inf.RAIZ / "app.py"
    monkeypatch.setattr(inf, "RAIZ", tmp_path)
    app = AppTest.from_file(str(caminho)).run()
    assert not app.exception and "Não foi possível carregar" in app.error[0].value
    (pasta / "metadata.json").write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        inf.carregar_modelo(pasta)


def test_falha_de_gravacao_aparece_sem_sucesso(tmp_path, monkeypatch):
    diretorio_bloqueado = tmp_path / "arquivo"
    diretorio_bloqueado.touch()
    monkeypatch.setattr(inf, "LOG", diretorio_bloqueado / "previsoes.csv")
    app = AppTest.from_file(str(inf.RAIZ / "app.py"), default_timeout=20).run()
    botao(app, "Usar exemplo Cammeo").click().run()
    botao(app, "Classificar grão").click().run()
    assert not app.exception and not app.success
    assert any("registro em CSV falhou" in erro.value for erro in app.error)
