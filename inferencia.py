"""Contrato de entrada, previsão e persistência das previsões do RiceClass AI."""

import csv
import json
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parent
LOG = RAIZ / "logs" / "previsoes.csv"
ARQUIVO_MODELO = "modelo.pkl"
ATRIBUTOS = {
    "Area": ("Área (px²)", "Quantidade de pixels dentro do contorno do grão."),
    "Perimeter": ("Perímetro (px)", "Comprimento do contorno do grão."),
    "Major_Axis_Length": ("Eixo maior (px)", "Comprimento do eixo mais longo do grão."),
    "Minor_Axis_Length": ("Eixo menor (px)", "Comprimento do eixo mais curto do grão."),
    "Eccentricity": ("Excentricidade", "Medida de alongamento entre 0 e 1."),
    "Convex_Area": ("Área convexa (px²)", "Área do menor envoltório convexo em torno do grão."),
    "Extent": ("Extensão", "Fração da caixa delimitadora ocupada pelo grão, de 0 a 1."),
}
INTEIROS = {"Area", "Convex_Area"}
PROPORCOES = {"Eccentricity", "Extent"}
CAMPOS_LOG = ["data", "hora", "fuso", *ATRIBUTOS, "classe_prevista", "experimento", "probabilidade"]
TRAVA_CSV = Lock()


def carregar_modelo(pasta):
    metadados = json.loads((pasta / "metadata.json").read_text(encoding="utf-8"))
    conteudo = (pasta / ARQUIVO_MODELO).read_bytes()
    if sha256(conteudo).hexdigest() != metadados["sha256_modelo_pkl"]:
        raise ValueError("O arquivo modelo.pkl diverge do SHA-256 dos metadados.")
    modelo = joblib.load(BytesIO(conteudo))
    if not isinstance(modelo, Pipeline):
        raise ValueError("O arquivo salvo precisa conter um Pipeline.")
    if not (list(ATRIBUTOS) == metadados["atributos_em_ordem"] == list(modelo.feature_names_in_)):
        raise ValueError("As colunas e sua ordem divergem entre formulário, metadados e Pipeline.")
    if metadados["classes"] != list(modelo.classes_) or set(modelo.classes_) != {"Cammeo", "Osmancik"}:
        raise ValueError("As classes dos artefatos precisam ser Cammeo e Osmancik.")
    if not isinstance(metadados["experimento"], str) or not metadados["experimento"]:
        raise ValueError("O identificador de experimento está ausente.")
    return modelo, metadados


def preparar_entrada(valores, ordem):
    entrada = {}
    for nome in ordem:
        rotulo = ATRIBUTOS[nome][0]
        try:
            valor = float(valores.get(nome))
        except (ValueError, TypeError, OverflowError):
            raise ValueError(f"Preencha o campo {rotulo} com um número.") from None
        if not isfinite(valor):
            raise ValueError(f"Informe um valor finito em {rotulo}.")
        if nome in PROPORCOES:
            if not 0 <= valor <= 1:
                raise ValueError(f"{rotulo} deve estar entre 0 e 1.")
        elif valor <= 0:
            raise ValueError(f"{rotulo} deve ser maior que zero.")
        if nome in INTEIROS and (not valor.is_integer() or valor > 2**53 - 1):
            raise ValueError(f"{rotulo} deve ser um inteiro dentro da precisão do formulário.")
        entrada[nome] = int(valor) if nome in INTEIROS else valor
    if entrada["Area"] > entrada["Convex_Area"]:
        raise ValueError("A área deve ser menor ou igual à área convexa.")
    if entrada["Major_Axis_Length"] < entrada["Minor_Axis_Length"]:
        raise ValueError("O eixo maior deve ser maior ou igual ao eixo menor.")
    return pd.DataFrame([entrada], columns=ordem)


def prever(modelo, entrada):
    classe = str(modelo.predict(entrada)[0])
    posicao = list(modelo.classes_).index(classe)
    probabilidade = float(modelo.predict_proba(entrada)[0, posicao])
    if not 0 <= probabilidade <= 1:
        raise ValueError("O Pipeline devolveu uma probabilidade inválida.")
    return classe, probabilidade


def registrar_previsao(caminho, entrada, classe, experimento, probabilidade):
    fuso = ZoneInfo("America/Sao_Paulo")
    data, hora = datetime.now(fuso).isoformat(timespec="seconds").split("T")
    registro = {
        "data": data,
        "hora": hora,
        "fuso": fuso.key,
        **{coluna: entrada.at[0, coluna] for coluna in ATRIBUTOS},
        "classe_prevista": classe,
        "experimento": experimento,
        "probabilidade": probabilidade,
    }
    # A trava é compartilhada pelas sessões do mesmo servidor Streamlit.
    with TRAVA_CSV:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        with caminho.open("a+", encoding="utf-8", newline="") as arquivo:
            arquivo.seek(0)
            cabecalho = next(csv.reader(arquivo), None)
            if cabecalho is not None and cabecalho != CAMPOS_LOG:
                raise ValueError("O cabeçalho do histórico é incompatível.")
            escritor = csv.DictWriter(arquivo, fieldnames=CAMPOS_LOG)
            if cabecalho is None:
                escritor.writeheader()
            escritor.writerow(registro)


def exportar_historico(caminho):
    """Captura os mesmos bytes para exibir e baixar, sem ler durante uma escrita."""
    with TRAVA_CSV:
        try:
            return caminho.read_bytes()
        except FileNotFoundError:
            return b""
