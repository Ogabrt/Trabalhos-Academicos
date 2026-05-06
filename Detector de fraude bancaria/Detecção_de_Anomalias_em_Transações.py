import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score

# =========================================================
# 1. CONFIGURAÇÕES
# =========================================================
ARQUIVO = "creditcard.csv"
RANDOM_STATE = 42
CONTAMINATION = 0.002  # ajuste inicial próximo da taxa rara de fraude
SALVAR_RESULTADO = True

# =========================================================
# 2. CARREGAMENTO DOS DADOS
# =========================================================
df = pd.read_csv(ARQUIVO)

print("=" * 60)
print("PRIMEIRAS LINHAS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("INFORMAÇÕES GERAIS")
print("=" * 60)
print(df.info())

print("\n" + "=" * 60)
print("VALORES NULOS")
print("=" * 60)
print(df.isnull().sum())

print("\n" + "=" * 60)
print("DISTRIBUIÇÃO DA CLASSE")
print("=" * 60)
print(df["Class"].value_counts())
print(df["Class"].value_counts(normalize=True) * 100)

# =========================================================
# 3. ANÁLISE EXPLORATÓRIA
# =========================================================
plt.figure(figsize=(8, 4))
sns.countplot(x="Class", data=df)
plt.title("Distribuição das Classes")
plt.xticks([0, 1], ["Normal", "Fraude"])
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
sns.histplot(df["Amount"], bins=50, kde=True)
plt.title("Distribuição do Valor das Transações")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 4))
sns.boxplot(x=df["Amount"])
plt.title("Boxplot do Valor das Transações")
plt.tight_layout()
plt.show()

# =========================================================
# 4. PRÉ-PROCESSAMENTO
# =========================================================
# O dataset clássico já possui V1...V28 transformadas;
# Time e Amount costumam ser escalados separadamente.
df_model = df.copy()

scaler = StandardScaler()
df_model[["Time", "Amount"]] = scaler.fit_transform(df_model[["Time", "Amount"]])

# Features usadas no modelo
X = df_model.drop(columns=["Class"])
y_true = df_model["Class"]

print("\n" + "=" * 60)
print("FORMATO DAS FEATURES")
print("=" * 60)
print(X.shape)

# =========================================================
# 5. TREINAMENTO DO MODELO
# =========================================================
model = IsolationForest(
    n_estimators=200,
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(X)

# Predição do IsolationForest:
#  1  = normal
# -1  = anomalia
pred_iforest = model.predict(X)

# Converter para padrão binário:
# 0 = normal
# 1 = anomalia/fraude
y_pred = np.where(pred_iforest == -1, 1, 0)

# Score de anomalia: quanto menor, mais suspeito
df["anomaly_score"] = model.decision_function(X)
df["predicted_anomaly"] = y_pred

# =========================================================
# 6. AVALIAÇÃO
# =========================================================
cm = confusion_matrix(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\n" + "=" * 60)
print("MATRIZ DE CONFUSÃO")
print("=" * 60)
print(cm)

print("\n" + "=" * 60)
print("MÉTRICAS")
print("=" * 60)
print(f"Precisão : {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")

print("\n" + "=" * 60)
print("RELATÓRIO DE CLASSIFICAÇÃO")
print("=" * 60)
print(classification_report(y_true, y_pred, target_names=["Normal", "Fraude"], zero_division=0))

# =========================================================
# 7. VISUALIZAÇÕES DOS RESULTADOS
# =========================================================
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Prev. Normal", "Prev. Fraude"],
            yticklabels=["Real Normal", "Real Fraude"])
plt.title("Matriz de Confusão")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.histplot(data=df, x="anomaly_score", hue="Class", bins=50, kde=True, element="step")
plt.title("Distribuição do Score de Anomalia")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(
    data=df.sample(min(5000, len(df)), random_state=RANDOM_STATE),
    x="Time",
    y="Amount",
    hue="predicted_anomaly",
    palette={0: "blue", 1: "red"},
    alpha=0.6
)
plt.title("Transações Normais vs Anômalas")
plt.legend(title="Predição", labels=["Normal", "Anomalia"])
plt.tight_layout()
plt.show()

# =========================================================
# 8. INSPEÇÃO DAS ANOMALIAS
# =========================================================
anomalias = df[df["predicted_anomaly"] == 1].sort_values(by="anomaly_score")

print("\n" + "=" * 60)
print("TOP 10 ANOMALIAS MAIS SUSPEITAS")
print("=" * 60)
print(anomalias.head(10))

print("\n" + "=" * 60)
print("RESUMO DAS ANOMALIAS")
print("=" * 60)
print(anomalias[["Amount", "anomaly_score", "Class"]].describe())

# =========================================================
# 9. EXPORTAÇÃO DOS RESULTADOS
# =========================================================
if SALVAR_RESULTADO:
    df.to_csv("resultado_anomalias.csv", index=False)
    anomalias.to_csv("transacoes_anomalas.csv", index=False)
    print("\nArquivos salvos com sucesso:")
    print("- resultado_anomalias.csv")
    print("- transacoes_anomalas.csv")