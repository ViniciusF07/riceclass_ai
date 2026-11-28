# Dados da UCI

**Atribuição.** Çınar, İ. e Köklü, M. (2019). *Rice (Cammeo and Osmancik)* [conjunto de dados]. UCI Machine Learning Repository, ID 545. DOI `10.24432/C5MW4Z`. Licença CC BY 4.0. [Ficha oficial](https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik) · [Licença](https://creativecommons.org/licenses/by/4.0/)

Os autores também pedem a referência ao artigo *Classification of Rice Varieties Using Artificial Intelligence Methods*, IJISAE, 7(3), 188–194. DOI `10.18201/ijisae.2019355381`. [Artigo na revista](https://ijisae.org/index.php/IJISAE/article/view/1068)

**Obtenção.** [ZIP oficial da UCI](https://archive.ics.uci.edu/static/public/545/rice%2Bcammeo%2Band%2Bosmancik.zip), baixado em 28/11/2026. O SHA-256 do ZIP baixado coincidiu com o da cópia local fornecida.

| Arquivo | Procedência | SHA-256 |
| --- | --- | --- |
| ZIP oficial | Download da UCI | `fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9` |
| `rice_original.arff` | Conteúdo integral de `Rice_Cammeo_Osmancik.arff`, renomeado localmente | `1af97883100c89de2ea2972f7a28d428f4f1c14711a61defc0b0569e9eb65665` |
| `Citation_Request.txt` | Arquivo de atribuição dos autores, extraído do ZIP | `7184131b2ca0a456f619ede4cec7cf84607f8d9b32e6f5aab5be6e59f52dfc48` |

`rice.csv` é uma adaptação de formato gerada pelo projeto, com cabeçalho de colunas. Mantém os mesmos 3.810 registros, ordem e valores. O treinamento lê o ARFF. Os índices persistidos correspondem à posição de cada registro depois de `@DATA`, começando em zero.

| Atributo | Tipo na cópia usada | Significado |
| --- | --- | --- |
| `Area` | Inteiro | Número de pixels contidos no contorno do grão, medida de área em px² |
| `Perimeter` | Real | Comprimento do contorno em pixels |
| `Major_Axis_Length` | Real | Comprimento do eixo maior em pixels |
| `Minor_Axis_Length` | Real | Comprimento do eixo menor em pixels |
| `Eccentricity` | Real | Excentricidade da elipse equivalente, entre 0 e 1. Valores maiores representam mais alongamento |
| `Convex_Area` | Inteiro | Área, em px², do menor envoltório convexo que contém o grão |
| `Extent` | Real | Fração da caixa delimitadora ocupada pelo grão |
| `Class` | Texto | Variedade alvo, Cammeo ou Osmancik |

As medidas foram extraídas de imagens pelos autores. A auditoria dos dados e as estatísticas estão disponíveis nos [resultados](../resultados/) e são discutidas no [relatório técnico](../docs/relatorio_tecnico.md).
