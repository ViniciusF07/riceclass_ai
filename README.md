# RiceClass AI

Classificação supervisionada de grãos de arroz das variedades **Cammeo** e **Osmancik**, a partir de medidas de área, contorno e forma. Projeto das disciplinas de MLOps e Mineração de Dados do curso de Tecnologia em Inteligência Artificial da Faculdade Estadual Piauí, Instituto de Tecnologia (PIT). Orientação de Douglas Lopes de Sousa Mendes.

O objetivo é comparar modelos nas mesmas condições de avaliação e disponibilizar o escolhido em uma aplicação que registre as previsões. A base UCI 545 tem **3.810 registros, sete preditores numéricos e duas classes**. As medidas foram extraídas de imagens pelos autores da base. O formulário recebe essas medidas. [Dados, licença e atribuição](dados/README.md) · [Relatório técnico](docs/relatorio_tecnico.md)

[Abrir a aplicação no Streamlit Community Cloud](https://riceclassai-agmzxmzlwvd76dpbmj9hsw.streamlit.app/) · [Repositório acadêmico no GitHub](https://github.com/ViniciusF07/riceclass_ai)

## Metodologia e resultados

A divisão estratificada com semente 42 separa 3.048 registros de treino e 762 de teste fixo. Seis experimentos com três algoritmos foram comparados por F1 macro em cinco folds estratificados do treino. Depois da seleção, todos os candidatos foram avaliados nos mesmos 762 grãos.

| Experimento | Configuração | F1 macro na validação | F1 macro no teste | Acurácia no teste |
| --- | --- | ---: | ---: | ---: |
| E01 | Regressão logística | **93,03%** | **91,38%** | **91,60%** |
| E02 | Árvore de decisão | 88,56% | 89,53% | 89,76% |
| E03 | KNN, K=5 | 92,12% | 90,72% | 90,94% |
| E04 | KNN, K=3 | 91,66% | 89,49% | 89,76% |
| E05 | KNN, K=5, sem eixo maior | 92,05% | 90,45% | 90,68% |
| E06 | KNN, K=5, com metade do treino | 91,64% | 89,77% | 90,03% |

E01 venceu pelo F1 macro médio da validação e foi retreinado nos 3.048 registros de treino. Acertou **698** casos e errou **64** no teste. O Pipeline reúne `StandardScaler` e `LogisticRegression`. `modelo.joblib` e `modelo.pkl` contêm o mesmo Pipeline treinado, ambos serializados com **Joblib**. O Streamlit verifica o SHA-256 e carrega exclusivamente o PKL por `joblib.load()`. [Tabela completa](resultados/experimentos.csv) · [Métricas](resultados/metricas.json) · [Metadados](modelos/metadata.json)

## Executar e testar

O ambiente local foi validado com **Python 3.14.3** e **Streamlit 1.67.0**. Na raiz do projeto, crie e ative um ambiente virtual.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

No Linux, use `python3 -m venv .venv` e `source .venv/bin/activate`. No Windows, se a ativação estiver bloqueada, substitua `python` nos comandos abaixo por `.\.venv\Scripts\python.exe`.

```text
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

Abra o endereço local exibido no terminal. Preencha as sete medidas ou selecione um exemplo e aguarde o formulário carregar. Clique em **Classificar grão**. Cada envio válido mostra a classe e a probabilidade estimada e registra a previsão em `logs/previsoes.csv`. A aba **Histórico** permite baixar o CSV. Na hospedagem, o histórico é compartilhado por sessões da mesma instância e pode ser perdido após reinicialização.

## Capturas da aplicação

As capturas foram feitas na aplicação hospedada. A imagem do histórico mostra os três registros da verificação.

![Formulário de classificação com sete medidas e três exemplos](docs/capturas/atuais/01_tela_inicial.png)

- Acerto de Cammeo no ID 1 e acerto de Osmancik no ID 1643. [Cammeo](docs/capturas/atuais/02_resultado_cammeo.png) · [Osmancik](docs/capturas/atuais/03_resultado_osmancik.png)
- O ID 1631 é Osmancik e foi previsto como Cammeo com 54,50%. [Erro de classificação](docs/capturas/atuais/04_erro_classificacao.png)
- Comparação dos seis candidatos, matriz de confusão de E01 e registro dos envios. [Experimentos](docs/capturas/atuais/05_experimentos.png) · [Matriz](docs/capturas/atuais/06_matriz_confusao.png) · [Histórico](docs/capturas/atuais/07_historico.png)

## Reprodução científica

Em cópias independentes do projeto, instale as dependências e execute o script em uma cópia ou o notebook em outra. Essas execuções regravam dados derivados, resultados, gráficos e metadados científicos. Use uma cópia separada para demonstrar o aplicativo com os artefatos da entrega.

```text
python treinar_modelo.py
python -m nbconvert --to notebook --execute --inplace notebooks/01_analise_e_experimentos.ipynb
```

Cada comando reproduz o fluxo científico completo. Compare os IDs, as previsões e as métricas. Os tempos de execução variam. Para recriar somente o PKL de distribuição a partir do original auditado, use `python exportar_pkl.py`, que verifica o hash e serializa o Pipeline existente sem ajuste. [Notebook executado](notebooks/01_analise_e_experimentos.ipynb) · [Partições](resultados/divisao.json) · [Previsões de teste](resultados/previsoes_teste.csv)

| Caminho | Conteúdo |
| --- | --- |
| [dados/](dados/) | ARFF original, CSV e atribuição |
| [notebooks/](notebooks/) | Análise exploratória e experimentos executados |
| [modelos/](modelos/) | Pipeline em dois arquivos e metadados |
| [resultados/](resultados/) | Métricas, IDs, previsões e sete gráficos científicos |
| [app.py](app.py) e [inferencia.py](inferencia.py) | Interface, validação, inferência e histórico |
| [tests/](tests/) | Testes dos dados, do protocolo, dos modelos e da aplicação |
| [docs/](docs/) | Relatório técnico consolidado e capturas selecionadas |

## Limitações e referências

O teste usa grãos da mesma base do treino. A avaliação não mede generalização para outros lotes, equipamentos ou condições de captura. As probabilidades são estimativas do modelo e sua calibração não foi avaliada. A aplicação depende das medidas morfológicas e o histórico é local à instância.

A base é de Çınar e Köklü (2019), distribuída pela UCI sob CC BY 4.0. [Conjunto de dados](https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik) · [Artigo de origem](https://ijisae.org/index.php/IJISAE/article/view/1068) · [Atribuição e dicionário](dados/README.md).

