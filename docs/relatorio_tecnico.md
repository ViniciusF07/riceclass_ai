# RiceClass AI · relatório técnico

## 1. Contexto e objetivo

Este trabalho das disciplinas de MLOps e Mineração de Dados, na Faculdade Estadual Piauí, Instituto de Tecnologia (PIT), compara classificadores supervisionados de grãos de arroz das variedades Cammeo e Osmancik. O objetivo é avaliar seis configurações com partições comuns, selecionar um modelo com dados de treinamento e disponibilizá-lo em um aplicativo Streamlit que registre a inferência. A orientação é de Douglas Lopes de Sousa Mendes.

## 2. Base, origem e licença

A base pública **Rice (Cammeo and Osmancik)**, UCI 545, foi publicada por İ. Çınar e M. Köklü em 2019 sob **CC BY 4.0**. Os autores extraíram sete medidas de imagens de grãos. Cada linha descreve um grão. A base contém **3.810 registros e oito colunas**, com 1.630 Cammeo (42,78%) e 2.180 Osmancik (57,22%). O treinamento usa o ARFF original. O CSV preserva a ordem e o valor dos registros e serve à aplicação. O ID persistido é a posição após `@DATA`, iniciada em zero. [Atribuição, dicionário e hashes de origem](../dados/README.md)

| Campo | Tipo | Interpretação |
| --- | --- | --- |
| `Area` | Inteiro | Quantidade de pixels contidos no contorno do grão, em px². |
| `Perimeter` | Real | Comprimento do contorno, em pixels. |
| `Major_Axis_Length` | Real | Comprimento do eixo maior, em pixels. |
| `Minor_Axis_Length` | Real | Comprimento do eixo menor, em pixels. |
| `Eccentricity` | Real | Excentricidade da elipse equivalente, entre zero e um. |
| `Convex_Area` | Inteiro | Área do menor envoltório convexo que contém o grão, em px². |
| `Extent` | Real | Fração da caixa delimitadora ocupada pelo grão. |
| `Class` | Texto | Alvo supervisionado, Cammeo ou Osmancik. |

## 3. Análise exploratória

A mediana de área foi de 14.212 px² para Cammeo e 11.552,5 px² para Osmancik. A mediana do eixo maior foi de 205,72 e 175,67 px, respectivamente. As distribuições se sobrepõem. A correlação de Pearson foi de aproximadamente 0,999 entre área e área convexa e de 0,972 entre perímetro e eixo maior. A semelhança entre medidas sustenta a hipótese de que parte da informação do eixo maior esteja disponível nos outros preditores. [Medianas por classe](../resultados/medianas_por_classe.csv) · [Dispersão dos eixos](../resultados/graficos/03_eixos.png) · [Correlação](../resultados/graficos/05_correlacao.png)

A auditoria encontrou zero valores ausentes ou não finitos, duplicatas e perfis com rótulos conflitantes. As medidas respeitaram as restrições verificadas de positividade, proporções, ordem dos eixos e relação entre área e área convexa. As cercas de Tukey (1,5 vezes o intervalo interquartil) sinalizaram 85 grãos em pelo menos um atributo. Todos passaram nas verificações físicas e foram mantidos. [Auditoria da base](../resultados/auditoria_dados.json) · [Gráficos científicos](../resultados/graficos/)

## 4. Pré-processamento, divisão e validação cruzada

Os registros e os rótulos textuais foram preservados. O `StandardScaler` dos Pipelines de regressão logística e KNN aprendeu médias e escalas exclusivamente nas linhas de ajuste de cada fold ou do treino final. A árvore recebeu as escalas originais. A descrição exploratória da base inteira serviu para caracterizar os dados.

A divisão estratificada 80/20, com semente 42, produziu 3.048 registros de treino (1.304 Cammeo e 1.744 Osmancik) e 762 de teste (326 e 436). A validação cruzada usou cinco folds estratificados compartilhados pelos seis experimentos, somente no treino. Cada linha de treino apareceu uma vez na validação. Em E06, a redução estratificada foi aplicada dentro de cada conjunto de ajuste, com 1.219 registros por fold. O ajuste final desse candidato usou 1.524 registros. As linhas de validação de cada fold e os 762 IDs de teste foram preservados. [Partições persistidas](../resultados/divisao.json)

## 5. Algoritmos e experimentos

A regressão logística combina atributos numa fronteira de decisão linear e produz probabilidades por classe. E01 usa `C=1`, solucionador `lbfgs` e até 1.000 iterações. A árvore de decisão cria regras por limiares e permite interações entre medidas. E02 usa Gini, semente 42 e profundidade sem limite explícito. O KNN classifica por voto dos vizinhos mais próximos, com pesos uniformes e distância euclidiana. E03 fornece a referência para comparar a mudança de K, a retirada de uma coluna e a redução do treino.

| ID | Mudança experimental | Treino final | Preditores | F1 macro CV ± DP (p.p.) | F1 macro teste | Acurácia teste |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E01 | Regressão logística padronizada | 3.048 | 7 | 93,03% ± 0,92 | 91,38% | 91,60% |
| E02 | Árvore de decisão em escala original | 3.048 | 7 | 88,56% ± 1,50 | 89,53% | 89,76% |
| E03 | KNN com K=5 | 3.048 | 7 | 92,12% ± 0,69 | 90,72% | 90,94% |
| E04 | E03 com K=3 | 3.048 | 7 | 91,66% ± 0,71 | 89,49% | 89,76% |
| E05 | E03 sem `Major_Axis_Length` | 3.048 | 6 | 92,05% ± 0,65 | 90,45% | 90,68% |
| E06 | E03 com metade das linhas de ajuste | 1.524 | 7 | 91,64% ± 0,79 | 89,77% | 90,03% |

O desvio padrão é amostral entre os folds. Frente a E03, a queda de F1 macro no teste foi de 1,23 ponto percentual em E04, 0,27 em E05 e 0,95 em E06. As comparações descrevem as partições avaliadas. O CSV registra também as observações de cada experimento e o tempo de ajuste, que depende do ambiente. [Tabela completa](../resultados/experimentos.csv) · [Métricas por fold e classe](../resultados/metricas.json) · [Comparação em gráfico](../resultados/graficos/06_comparacao_f1.png)

## 6. Seleção, avaliação e matriz de confusão

O F1 macro calcula a média dos F1 das classes com peso igual. A maior média nos cinco folds de treino determinou a seleção antes da avaliação no teste. E01 alcançou 93,03%, cerca de 0,91 ponto percentual a mais que E03, o segundo colocado. Foi retreinado nos 3.048 registros de treino com a mesma configuração e os sete atributos. No teste fixo, obteve **91,38% de F1 macro e 91,60% de acurácia**, com **698 acertos e 64 erros**.

| Classe real ↓ / prevista → | Cammeo | Osmancik | Recall |
| --- | ---: | ---: | ---: |
| Cammeo | 288 | 38 | 88,34% |
| Osmancik | 26 | 410 | 94,04% |

O recall mede a proporção da classe real corretamente reconhecida. Cammeo teve recall inferior ao de Osmancik neste teste. [Previsões alinhadas aos 762 IDs](../resultados/previsoes_teste.csv) · [Matriz de confusão](../resultados/graficos/07_matriz_confusao.png)

## 7. Pipeline e serialização

O modelo reúne `StandardScaler` e `LogisticRegression` em um Pipeline scikit-learn. Os dois arquivos abaixo foram gravados com Joblib e representam o mesmo Pipeline treinado. O PKL foi obtido recarregando e serializando o original auditado, sem ajuste adicional. A verificação comparou etapas, atributos, hiperparâmetros, parâmetros aprendidos, 762 classes previstas e 1.524 probabilidades. Na execução auditada, todas as classes e probabilidades coincidiram exatamente.

| Artefato | Bytes | SHA-256 |
| --- | ---: | --- |
| `modelo.joblib` | 1.209 | `b8181caee14ddcba75bf6c5381e245ea06f3fc5a35472e5fa98ebd4d6d3b0407` |
| `modelo.pkl` | 1.213 | `5cd4c5a2d8e066cf71c3390c734067c3ad65a1eac1dd4c80d1312f1c6c2bb27e` |

[Modelos e metadados](../modelos/) · [Exportação reprodutível](../exportar_pkl.py)

## 8. Aplicação, inferência e histórico

`app.py` organiza três abas no Streamlit. `inferencia.py` verifica o hash e carrega exclusivamente o PKL com `joblib.load()`. A submissão valida as sete medidas e cria uma linha na ordem dos metadados. O Pipeline aplica a padronização e devolve a classe e a probabilidade associada à posição dessa classe em `classes_`. A aplicação realiza inferência com os parâmetros aprendidos.

Cada envio válido gera uma linha em `logs/previsoes.csv` com data, hora com deslocamento UTC, fuso, sete medidas, classe prevista, experimento e probabilidade. A aba Histórico mostra as linhas e permite baixar o arquivo. A aba Experimentos apresenta os seis resultados e a matriz.

A aplicação está hospedada no Streamlit Community Cloud, em Linux com Python 3.14.10, Streamlit 1.67.0, scikit-learn 1.9.1 e Joblib 1.6.0. Em sessão sem login, a verificação reproduziu os três resultados abaixo e comparou as 18 métricas exibidas na aba Experimentos com as métricas persistidas. Uma submissão vazia foi rejeitada sem registrar previsão. Os três envios válidos acrescentaram três linhas, com cabeçalho único. A recarga manteve o CSV baixado idêntico e, a 390 px, os sete campos permaneceram dentro da área visível. [Aplicação hospedada](https://riceclassai-agmzxmzlwvd76dpbmj9hsw.streamlit.app/) · [Repositório acadêmico](https://github.com/ViniciusF07/riceclass_ai)

| ID de teste | Classe real | Classe prevista | Probabilidade da classe prevista |
| ---: | --- | --- | ---: |
| 1 | Cammeo | Cammeo | [98,50%](capturas/atuais/02_resultado_cammeo.png) |
| 1643 | Osmancik | Osmancik | [63,55%](capturas/atuais/03_resultado_osmancik.png) |
| 1631 | Osmancik | Cammeo | [54,50%](capturas/atuais/04_erro_classificacao.png) |

Os IDs 1 e 1631 são os menores IDs de teste das respectivas classes. O ID 1643 é o menor Osmancik do teste classificado corretamente e foi selecionado para demonstração. [Formulário](capturas/atuais/01_tela_inicial.png) · [Experimentos](capturas/atuais/05_experimentos.png) · [Matriz na aplicação](capturas/atuais/06_matriz_confusao.png) · [Histórico](capturas/atuais/07_historico.png)

## 9. Testes e reprodutibilidade

O script e o notebook compartilham a lógica dos experimentos. Na reprodução científica auditada, ambos regeneraram os mesmos índices e previsões de teste e as mesmas métricas científicas. Os tempos de processamento variam. A suíte de 20 testes cobre integridade da base, partições, métricas, equivalência dos modelos, carga exclusiva do PKL, validação do formulário e persistência. As métricas neste relatório são as da avaliação original preservada. A validação do checkout é local, em Windows.

[Instalação e comandos](../README.md#executar-e-testar) · [Notebook executado](../notebooks/01_analise_e_experimentos.ipynb) · [Script de treinamento](../treinar_modelo.py) · [Testes automatizados](../tests/)

## 10. Limitações científicas e técnicas

Treino e teste vêm da mesma fonte. A base não fornece identificadores por lote ou sessão de aquisição para validação por grupo. A generalização para outros equipamentos, lotes e condições de captura exige dados externos. As diferenças entre as configurações são descritivas. As probabilidades são estimativas do modelo e sua calibração não foi avaliada.

A interface depende das medidas morfológicas já extraídas. O registro é local à instância. A trava coordena threads do mesmo processo, e a reconstrução de uma instância hospedada pode apagar o histórico. As capturas registram a execução hospedada. A exportação permite conservar cópias do CSV.

## 11. Referências

- Çınar, İ. e Köklü, M. (2019). *Rice (Cammeo and Osmancik)*. UCI Machine Learning Repository. DOI `10.24432/C5MW4Z`. [Ficha oficial](https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik)
- Çınar, İ. e Köklü, M. (2019). *Classification of Rice Varieties Using Artificial Intelligence Methods*. International Journal of Intelligent Systems and Applications in Engineering, 7(3), 188–194. DOI `10.18201/ijisae.2019355381`. [Artigo na revista](https://ijisae.org/index.php/IJISAE/article/view/1068)
- Creative Commons. *Attribution 4.0 International*. [Licença CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
