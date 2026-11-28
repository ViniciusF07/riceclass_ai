"""Interface Streamlit do RiceClass AI."""

import json
import logging
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

import inferencia as inf

logger = logging.getLogger(__name__)


@st.cache_resource
def modelo_em_cache(pasta, revisoes):
    return inf.carregar_modelo(pasta)


@st.cache_data
def carregar_contexto(raiz, experimento, revisoes):
    resultados = raiz / "resultados"
    dados = pd.read_csv(raiz / "dados" / "rice.csv", float_precision="round_trip")
    divisao = json.loads((resultados / "divisao.json").read_text(encoding="utf-8"))
    teste = dados.loc[sorted(divisao["teste"])]
    exemplos = {classe: int(grupo.index[0]) for classe, grupo in teste.groupby("Class")}
    previsoes = pd.read_csv(resultados / "previsoes_teste.csv", index_col="id_linha_arff")
    if not previsoes.index.is_unique or set(previsoes.index) != set(teste.index):
        raise ValueError("Os IDs das previsões divergem do teste fixo.")
    previsoes = previsoes.loc[teste.index]
    if not previsoes["classe_real"].equals(teste["Class"]):
        raise ValueError("Os rótulos das previsões divergem da base.")
    acertos = teste.index[(teste["Class"] == "Osmancik") & (previsoes[experimento] == "Osmancik")]
    if len(acertos):
        exemplos["Osmancik correto"] = int(acertos.min())
    faixas = dados[list(inf.ATRIBUTOS)].agg(["min", "max"])
    experimentos = pd.read_csv(resultados / "experimentos.csv")
    return dados.loc[sorted(set(exemplos.values()))], exemplos, faixas, len(dados), experimentos


def carregar_exemplo(linha):
    st.session_state.pop("resultado", None)
    for nome in inf.ATRIBUTOS:
        st.session_state[nome] = int(linha[nome]) if nome in inf.INTEIROS else float(linha[nome])


def percentual(valor):
    return f"{valor:.2%}".replace(".", ",")


def mostrar_classificacao(modelo, meta, dados_exemplo, exemplos, faixas, quantidade):
    resumo = meta["teste_fixo"]
    st.caption(f"Base UCI 545 · {quantidade:,} grãos · Cammeo e Osmancik".replace(",", "."))
    colunas = st.columns(3)
    colunas[0].metric("Experimento", meta["experimento"], border=True)
    colunas[1].metric("Acurácia no teste", percentual(resumo["acuracia"]), border=True)
    colunas[2].metric("F1 macro no teste", percentual(resumo["f1_macro"]), border=True)
    st.caption(f"Modelo em uso · {meta['algoritmo']}")

    st.subheader("Medidas do grão")
    st.write("Preencha as sete medidas ou carregue um exemplo do conjunto de teste.")
    botoes = st.columns(len(exemplos))
    for coluna, (rotulo, indice) in zip(botoes, exemplos.items(), strict=True):
        coluna.button(f"Usar exemplo {rotulo}", on_click=carregar_exemplo,
                      args=(dados_exemplo.loc[indice],), width="stretch")
    st.caption("Exemplos do teste fixo · " + " · ".join(
        f"{classe} #{exemplos[classe]}" for classe in meta["classes"]
    ) + " são os menores IDs de cada classe, escolhidos sem consultar a previsão.")
    if "Osmancik correto" in exemplos:
        st.caption(f"Osmancik #{exemplos['Osmancik correto']} é o menor ID real dessa variedade "
                   "que o modelo acertou no teste. Foi escolhido pelo acerto para a demonstração.")

    with st.form("classificacao", enter_to_submit=False):
        valores = {}
        for i, (nome, (rotulo, descricao)) in enumerate(inf.ATRIBUTOS.items()):
            if i % 2 == 0:
                blocos = st.columns(2)
            inteiro = nome in inf.INTEIROS
            intervalo = faixas[nome]
            digitos = 0 if inteiro else (3 if nome in inf.PROPORCOES else 1)
            faixa = " a ".join(f"{valor:.{digitos}f}".replace(".", ",") for valor in intervalo)
            parametros = {"step": 1} if inteiro else {"step": 0.001, "format": "%.8f"}
            valores[nome] = blocos[i % 2].number_input(
                rotulo, key=nome, value=None, placeholder=faixa,
                help=f"{descricao} Faixa observada na base: {faixa}.", **parametros,
            )
        st.caption("Os intervalos nos campos mostram os valores observados na base. "
                   "A validação usa os limites físicos das medidas.")
        enviado = st.form_submit_button("Classificar grão", type="primary")

    if enviado:
        st.session_state.pop("resultado", None)
        try:
            entrada = inf.preparar_entrada(valores, meta["atributos_em_ordem"])
        except ValueError as erro:
            st.error(str(erro))
            return
        try:
            classe, probabilidade = inf.prever(modelo, entrada)
        except Exception:
            logger.exception("Falha ao executar o Pipeline")
            st.error("Não foi possível gerar a previsão. Consulte o terminal para detalhes.")
            return
        gravado = True
        try:
            inf.registrar_previsao(inf.LOG, entrada, classe, meta["experimento"], probabilidade)
        except (OSError, ValueError):
            logger.exception("Falha ao gravar o histórico")
            gravado = False
        iguais = dados_exemplo[entrada.columns].eq(entrada.iloc[0]).all(axis=1)
        referencia = None
        if iguais.any():
            indice = dados_exemplo.index[iguais][0]
            referencia = (indice, dados_exemplo.at[indice, "Class"])
        st.session_state["resultado"] = (classe, probabilidade, gravado, referencia)

    if "resultado" in st.session_state:
        classe, probabilidade, gravado, referencia = st.session_state["resultado"]
        with st.container(border=True):
            st.subheader(f"Variedade prevista · {classe}")
            st.write(f"Probabilidade estimada pelo modelo **{percentual(probabilidade)}**")
            if referencia is not None:
                indice, real = referencia
                avaliacao = "acertou" if classe == real else "errou"
                st.write(f"Teste fixo · ID {indice} · classe real **{real}**. O modelo {avaliacao}.")
            if gravado:
                st.success("Previsão registrada no histórico.")
            else:
                st.error("A previsão foi gerada, mas o registro em CSV falhou. Confira o terminal.")


def mostrar_experimentos(meta, experimentos):
    st.subheader("Comparação dos seis experimentos")
    st.write(f"**{meta['experimento']} · {meta['algoritmo']}** obteve o maior F1 macro médio "
             f"na validação cruzada ({percentual(meta['validacao_cruzada']['f1_macro_medio'])}). "
             "O teste fixo foi reservado para avaliar os seis experimentos depois da seleção.")
    colunas = {
        "experimento": "ID", "algoritmo": "Algoritmo", "o_que_mudou": "O que mudou",
        "f1_macro_cv_media": "F1 macro · validação", "f1_macro_teste": "F1 macro · teste",
        "acuracia_teste": "Acurácia · teste", "observacao": "Observação",
    }
    tabela = experimentos[list(colunas)].rename(columns=colunas)
    tabela["ID"] = tabela["ID"].map(lambda x: f"{x} ★" if x == meta["experimento"] else x)
    for nome in ("F1 macro · validação", "F1 macro · teste", "Acurácia · teste"):
        tabela[nome] = tabela[nome].map(percentual)
    st.dataframe(tabela, hide_index=True, width="stretch")
    st.caption("★ Experimento selecionado. Validação calculada em cinco folds somente no treino.")
    for coluna, nome in zip(st.columns([3, 2]), ["06_comparacao_f1.png", "07_matriz_confusao.png"]):
        caminho = inf.RAIZ / "resultados" / "graficos" / nome
        if caminho.is_file():
            coluna.image(str(caminho), width="stretch")
        else:
            coluna.warning(f"Gráfico indisponível ({nome}).")


def mostrar_historico():
    st.subheader("Histórico de previsões")
    st.caption("Horários de Brasília. Use o download para guardar uma cópia do histórico.")
    try:
        conteudo = inf.exportar_historico(inf.LOG)
        if not conteudo:
            st.info("Nenhuma previsão registrada. Envie uma classificação para iniciar o histórico.")
            return
        tabela = pd.read_csv(BytesIO(conteudo))
        if tabela.columns.tolist() != inf.CAMPOS_LOG:
            raise ValueError("Cabeçalho incompatível.")
    except (OSError, ValueError):
        logger.exception("Falha ao ler o histórico")
        st.error("O histórico não pôde ser lido. Confira o arquivo de log no servidor.")
        return
    if tabela.empty:
        st.info("Nenhuma previsão registrada.")
        return
    st.dataframe(tabela.iloc[::-1], hide_index=True, width="stretch", column_config={
        "data": "Data", "hora": "Hora", "fuso": "Fuso", "classe_prevista": "Variedade prevista",
        "experimento": "Experimento",
        "probabilidade": st.column_config.NumberColumn("Probabilidade estimada", format="percent"),
        **{nome: valores[0] for nome, valores in inf.ATRIBUTOS.items()},
    }, column_order=["data", "hora", "classe_prevista", "experimento", "probabilidade",
                     *inf.ATRIBUTOS, "fuso"])
    st.download_button("Baixar histórico em CSV", conteudo, "previsoes.csv", "text/csv",
                       on_click="ignore")


def main():
    st.set_page_config(page_title="RiceClass AI", page_icon="🌾", layout="wide")
    st.title("🌾 RiceClass AI")
    st.caption("Classificação de variedades de arroz por medidas morfológicas")
    pasta = inf.RAIZ / "modelos"
    try:
        revisoes = tuple((pasta / nome).stat().st_mtime_ns
                         for nome in (inf.ARQUIVO_MODELO, "metadata.json"))
        modelo, meta = modelo_em_cache(pasta, revisoes)
        arquivos = ["dados/rice.csv", "resultados/divisao.json", "resultados/previsoes_teste.csv",
                    "resultados/experimentos.csv"]
        contexto = carregar_contexto(inf.RAIZ, meta["experimento"], tuple(
            (inf.RAIZ / nome).stat().st_mtime_ns for nome in arquivos
        ))
        # Verifica também os campos necessários para apresentar o resultado.
        percentual(meta["teste_fixo"]["acuracia"])
        percentual(meta["teste_fixo"]["f1_macro"])
        percentual(meta["validacao_cruzada"]["f1_macro_medio"])
        if not isinstance(meta["algoritmo"], str):
            raise ValueError("Algoritmo inválido nos metadados.")
    except FileNotFoundError as erro:
        logger.exception("Artefato da aplicação ausente")
        nome = Path(erro.filename).name
        st.error(f"Não foi possível carregar a aplicação. O arquivo {nome} está ausente.")
        st.stop()
    except Exception:
        logger.exception("Falha ao carregar os artefatos da aplicação")
        st.error("Não foi possível carregar os artefatos da aplicação. "
                 "Confira os arquivos em modelos, dados e resultados e consulte o terminal.")
        st.stop()

    classificacao, experimentos, historico = st.tabs(["Classificação", "Experimentos", "Histórico"])
    with classificacao:
        mostrar_classificacao(modelo, meta, *contexto[:-1])
    with experimentos:
        mostrar_experimentos(meta, contexto[-1])
    with historico:
        mostrar_historico()


if __name__ == "__main__":
    main()
