# Detecção de Anomalias em Transações com Python

Projeto prático de análise de dados e machine learning para identificar transações suspeitas em um conjunto de dados financeiros usando Python e Isolation Forest.

## Objetivo

O objetivo deste projeto é detectar transações anômalas que podem representar fraude, erro operacional ou comportamento fora do padrão.  
A proposta é aplicar técnicas de exploração de dados, pré-processamento e detecção de anomalias em um cenário realista de transações financeiras.

## Tecnologias utilizadas

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Estrutura do projeto

```text
.
├── anomaly_detection.py
├── creditcard.csv
├── requirements.txt
└── README.md
```

## Como executar

1. Baixe o dataset `creditcard.csv`.
2. Coloque o arquivo na mesma pasta do script `anomaly_detection.py`.
3. Instale as dependências:

```bash
pip install -r requirements.txt
```

4. Execute o projeto:

```bash
python anomaly_detection.py
```

## Sobre o dataset

Este projeto pode ser testado com bases públicas de fraude em cartão de crédito, como o dataset `Credit Card Fraud Detection` disponível no Kaggle.

O arquivo deve conter colunas como:

- `Time`
- `Amount`
- `Class`
- `V1` até `V28`

## Funcionamento do projeto

O fluxo do projeto é o seguinte:

1. Carregamento do arquivo CSV.
2. Análise inicial dos dados.
3. Tratamento e padronização de variáveis numéricas.
4. Treinamento do modelo `Isolation Forest`.
5. Identificação das transações anômalas.
6. Avaliação dos resultados com métricas e gráficos.
7. Exportação dos resultados em CSV.

## Algoritmo utilizado

O modelo principal utilizado foi o **Isolation Forest**, uma técnica de detecção de anomalias que identifica observações incomuns por meio do isolamento de pontos raros em relação ao restante da base.

## Principais saídas

O projeto gera:

- matriz de confusão;
- relatório de classificação;
- gráfico da distribuição dos valores;
- gráfico do score de anomalia;
- lista das transações detectadas como suspeitas;
- arquivos CSV com os resultados.

## Resultados esperados

Ao final da execução, o programa exibe quais transações foram classificadas como normais e quais foram marcadas como anômalas, permitindo análise posterior dos casos mais suspeitos.

## Aprendizados

Este projeto reforça conceitos de:

- análise exploratória de dados;
- tratamento de variáveis;
- detecção de anomalias;
- avaliação de modelos em cenários desbalanceados;
- organização de um projeto em Python para portfólio.

## Melhorias futuras

Algumas melhorias possíveis para próximas versões:

- testar outros algoritmos de anomalia;
- criar interface com Streamlit;
- adicionar seleção automática de parâmetros;
- incluir comparação entre modelos;
- salvar gráficos como imagens no projeto.

## Autor

Matheus Castro