import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.title('Análise Estatística de Vinhos')

df_red = pd.read_csv("winequality-red.csv", sep=';')
df_white = pd.read_csv("winequality-white.csv", sep=';')

# Limpando os dados faltantes
df_red.dropna(inplace=True)
df_white.dropna(inplace=True)

# Curva de Gauss do pH
fig, eixo = plt.subplots(figsize=(8, 4))
sns.histplot(df_red['pH'], kde=True, color='blue', ax=eixo)
eixo.set_title('Distribuição do pH: Verificando a Normalidade')
st.pyplot(fig)

# Calculando Limites de Normalidade (Regra dos 2 Desvios Padrão)
media_ph = df_red['pH'].mean()
std_ph = df_red['pH'].std()

limite_superior = media_ph + (2 * std_ph)
limite_inferior = media_ph - (2 * std_ph)

# Identificando vinhos "anormais" (Outliers)
outliers = df_red[(df_red['pH'] > limite_superior) | (df_red['pH'] < limite_inferior)]
st.write(f"Número de vinhos fora do padrão normal (95% de confiança): {len(outliers)}")

# Boxplot
fig2, eixo2 = plt.subplots(figsize=(6, 4))
sns.boxplot(y=df_red['quality'], color='lightgreen', ax=eixo2)
eixo2.set_title('Distribuição da Qualidade por Quartis')
st.pyplot(fig2)

# Qual a nota que define os 25% melhores vinhos (Q3)?
q3_qualidade = df_red['quality'].quantile(0.75)
st.write(f"Notas iguais ou acima de {q3_qualidade} representam a elite da base.")

# Analisando a relação entre Álcool e Densidade
fig2, eixo2 = plt.subplots(figsize=(6, 4))
sns.scatterplot(x='alcohol', y='density', data=df_red)
eixo2.set_title('Relação Álcool vs Densidade')
st.pyplot(fig2)

plt.figure(figsize=(10, 6))

# Gráfico de barras ordenando pela nota
fig2, eixo = plt.subplots(figsize=(10, 6))
sns.countplot(data=df_red, x='quality', color='royalblue')

eixo.set_title('Vinhos tintos por Nota de Qualidade', fontsize=14, pad=15)
eixo.set_xlabel('Nota de Qualidade (Sensorial)', fontsize=12)
eixo.set_ylabel('Quantidade de Amostras', fontsize=12)

st.pyplot(fig2)

fig2, eixo = plt.subplots(figsize=(10, 6))
sns.countplot(data=df_white, x='quality', color='royalblue')

eixo.set_title('Vinhos brancos por Nota de Qualidade', fontsize=14, pad=15)
eixo.set_xlabel('Nota de Qualidade (Sensorial)', fontsize=12)
eixo.set_ylabel('Quantidade de Amostras', fontsize=12)

st.pyplot(fig2)

# Grafico de pizza
df_vinhos = pd.concat([df_red, df_white], ignore_index=True)

df_filtered = df_vinhos[df_vinhos['quality'].isin([5, 6, 7])]
qualidade_counts = df_filtered['quality'].value_counts().sort_index()
labels = qualidade_counts.index.astype(str)
sizes = qualidade_counts.values
fig3, eixo3 = plt.subplots(figsize=(6, 6))
eixo3.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=['lightcoral', 'lightskyblue', 'lightgreen'])
eixo3.set_title('Proporção Geral de Vinhos por Nota de Qualidade', fontsize=14)

st.pyplot(fig3)

# Unindo as bases para uma análise de portfólio completa
df = pd.concat([df_red, df_white], ignore_index=True)
st.write(f"Total de registros: {len(df)}")
# Preparação
features = df.drop('quality', axis=1)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# K ideal (Método do Cotovelo)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)
fig3, eixo3 = plt.subplots(figsize=(6, 6))
eixo3.plot(range(1, 11), wcss, marker='o')
eixo3.set_title('Método do Cotovelo')
eixo3.set_xlabel('Número de Clusters')
eixo3.set_ylabel('WCSS')
st.pyplot(fig3)