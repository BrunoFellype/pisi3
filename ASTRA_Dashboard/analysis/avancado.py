"""Análises avançadas (PCA, HDBSCAN, classificação, SHAP, justiça) para o dashboard.

Mesma lógica de scripts/auditoria_complementar_artigo.py, mas devolvendo tabelas
e gráficos para a aba "Análises Avançadas". O cálculo roda uma vez e fica em cache.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
    precision_score, r2_score, recall_score, roc_auc_score, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from analysis.clusters import FEATURES_KMEANS

try:
    from visualization.graphs import criar_grafico_densidade_por_grupo
    from visualization.style import CATEGORICAL_PALETTE
except ImportError:
    from ASTRA_Dashboard.visualization.graphs import criar_grafico_densidade_por_grupo
    from ASTRA_Dashboard.visualization.style import CATEGORICAL_PALETTE

LIMIAR_GPA = 3.5
SEMENTE = 42
# Só hábitos e idade. final_exam_score e assignment_score ficam de fora de propósito:
# são resultados acadêmicos e vazariam o GPA para o modelo.
FEATURES_MODELO = FEATURES_KMEANS + ["age"]


def _pca_e_outliers(df):
    X = StandardScaler().fit_transform(df[FEATURES_KMEANS])
    pca = PCA(n_components=2, random_state=SEMENTE)
    X_pca = pca.fit_transform(X)

    sil_orig = silhouette_score(X, KMeans(3, random_state=SEMENTE, n_init=10).fit_predict(X))
    sil_pca = silhouette_score(X_pca, KMeans(3, random_state=SEMENTE, n_init=10).fit_predict(X_pca))

    rotulos = KMeans(3, random_state=SEMENTE, n_init=10).fit_predict(X)
    out = df.copy()
    out["cluster_bruto"] = rotulos
    ordem = out.groupby("cluster_bruto")["GPA"].mean().sort_values(ascending=False).index
    out["Perfil"] = out["cluster_bruto"].map({c: f"Perfil {i + 1}" for i, c in enumerate(ordem)})
    out["PC1"], out["PC2"] = X_pca[:, 0], X_pca[:, 1]
    out["Atípico"] = np.where(
        HDBSCAN(min_cluster_size=30, min_samples=10, copy=True).fit_predict(X_pca) == -1, "Atípico", "Típico"
    )

    cargas = pd.DataFrame(pca.components_.T, index=FEATURES_KMEANS, columns=["PC1", "PC2"]).round(3)
    cargas.insert(0, "Hábito", cargas.index)
    return {
        "variancia": [float(v) for v in pca.explained_variance_ratio_],
        "sil_orig": float(sil_orig),
        "sil_pca": float(sil_pca),
        "cargas": cargas.reset_index(drop=True),
        "dados": out,
    }


def _classificacao(df):
    y = (df["GPA"] >= LIMIAR_GPA).astype(int)
    Xtr, Xte, ytr, yte = train_test_split(
        df[FEATURES_MODELO], y, test_size=0.2, random_state=SEMENTE, stratify=y
    )
    linhas, matrizes = [], {}
    for nome, peso in [("Sem balanceamento", None), ("Balanceado (class_weight)", "balanced")]:
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.03, class_weight=peso, random_state=SEMENTE
        ).fit(Xtr, ytr)
        pred = clf.predict(Xte)
        linhas.append({
            "Modelo": nome,
            "Acurácia": round(accuracy_score(yte, pred), 3),
            "Precisão": round(precision_score(yte, pred), 3),
            "Recall": round(recall_score(yte, pred), 3),
            "F1": round(f1_score(yte, pred), 3),
            "AUC-ROC": round(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]), 3),
        })
        matrizes[nome] = confusion_matrix(yte, pred)
    return {
        "metricas": pd.DataFrame(linhas),
        "matrizes": matrizes,
        "positivos": float(y.mean() * 100),
    }


ROTULOS_CURTOS = {
    "study_hours_per_day": "Horas de estudo",
    "sleep_hours": "Horas de sono",
    "mental_stress_level": "Estresse",
    "class_attendance_percent": "Frequência",
    "social_media_hours": "Redes sociais",
    "age": "Idade",
    "cluster_perfil": "Perfil comportamental",
}


def _shap_e_justica(df, motor):
    """SHAP e justiça usam o MESMO modelo e o MESMO teste do motor preditivo do simulador."""
    X_test, y_test = motor["X_test"], motor["y_test"]
    pred = np.clip(motor["modelo"].predict(X_test), 0.0, 4.0)

    shap_df, comparacao, aviso = None, None, None
    if motor.get("importancia_shap") is not None:
        shap_df = motor["importancia_shap"].copy()
        perm = motor["importancia"].set_index("Variável")["Queda no R²"].clip(lower=0)
        comparacao = shap_df.set_index("Variável").join(perm)
        comparacao["% do SHAP"] = (comparacao["|SHAP| médio"] / comparacao["|SHAP| médio"].sum() * 100).round(1)
        comparacao["% da permutação"] = (comparacao["Queda no R²"] / comparacao["Queda no R²"].sum() * 100).round(1)
        comparacao["Posição SHAP"] = comparacao["|SHAP| médio"].rank(ascending=False).astype(int)
        comparacao["Posição permutação"] = comparacao["Queda no R²"].rank(ascending=False, method="first").astype(int)
        comparacao = comparacao.round({"|SHAP| médio": 4, "Queda no R²": 4}).reset_index()
        comparacao["Variável"] = comparacao["Variável"].map(lambda v: ROTULOS_CURTOS.get(v, v))
        shap_df["Variável"] = shap_df["Variável"].map(lambda v: ROTULOS_CURTOS.get(v, v))
        shap_df = shap_df.sort_values("|SHAP| médio")
    else:
        aviso = "Biblioteca 'shap' não instalada (pip install shap)."

    aval = df.loc[X_test.index].copy()
    aval["previsto"] = pred
    mae_geral = mean_absolute_error(y_test, pred)
    justica = {}
    for atributo, rotulo in [("gender", "Gênero"), ("country", "País"),
                             ("family_income_level", "Renda familiar"), ("part_time_job", "Trabalha")]:
        if atributo not in aval.columns:
            continue
        linhas = []
        for grupo, sub in aval.groupby(atributo):
            mae = mean_absolute_error(sub["GPA"], sub["previsto"])
            linhas.append({
                rotulo: grupo,
                "Alunos (teste)": len(sub),
                "GPA real": round(sub["GPA"].mean(), 3),
                "GPA previsto": round(sub["previsto"].mean(), 3),
                "Viés (previsto − real)": round(float((sub["previsto"] - sub["GPA"]).mean()), 3),
                "MAE": round(mae, 4),
                "MAE ÷ MAE geral": round(mae / mae_geral, 2),
            })
        justica[rotulo] = pd.DataFrame(linhas)
    return {"shap": shap_df, "comparacao": comparacao, "aviso": aviso, "justica": justica,
            "mae_geral": float(mae_geral), "modelo": motor["nome"]}


def _vazamento(df):
    """Mostra quanto do GPA cada grupo de variáveis explica (teste 80/20)."""
    grupos = {
        "Só hábitos + idade (usado nos modelos)": FEATURES_MODELO,
        "Só notas (final_exam_score + assignment_score)": ["final_exam_score", "assignment_score"],
        "Hábitos + idade + notas": FEATURES_MODELO + ["final_exam_score", "assignment_score"],
    }
    linhas = []
    for nome, cols in grupos.items():
        Xtr, Xte, ytr, yte = train_test_split(df[cols], df["GPA"], test_size=0.2, random_state=SEMENTE)
        reg = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.03, random_state=SEMENTE).fit(Xtr, ytr)
        linhas.append({
            "Variáveis usadas para prever o GPA": nome,
            "R² (teste)": round(float(r2_score(yte, np.clip(reg.predict(Xte), 0, 4))), 3),
        })
    corr = df[["GPA", "final_exam_score", "assignment_score"]].corr().loc["GPA"]
    return {
        "tabela": pd.DataFrame(linhas),
        "corr_prova": float(corr["final_exam_score"]),
        "corr_trabalhos": float(corr["assignment_score"]),
    }


def _composicao_atipicos(dados):
    """Entre os melhores alunos (Perfil 1), como atípicos e típicos se distribuem nas categorias."""
    p1 = dados[dados["Perfil"] == "Perfil 1"]
    linhas = []
    for col, rotulo in [("gender", "Gênero"), ("family_income_level", "Renda familiar"),
                        ("part_time_job", "Trabalha"), ("major", "Curso")]:
        pct = pd.crosstab(p1[col], p1["Atípico"], normalize="columns") * 100
        for cat in pct.index:
            tip, ati = pct.loc[cat].get("Típico", 0.0), pct.loc[cat].get("Atípico", 0.0)
            linhas.append({
                "Característica": rotulo, "Categoria": cat,
                "% dos típicos": round(tip, 1), "% dos atípicos": round(ati, 1),
                "Diferença (p.p.)": round(ati - tip, 1),
            })
    tabela = pd.DataFrame(linhas)
    tabela = tabela.reindex(tabela["Diferença (p.p.)"].abs().sort_values(ascending=False).index).head(8)
    medias = p1.groupby("Atípico")[["mental_stress_level", "sleep_hours", "study_hours_per_day"]].mean().round(2)
    return {"diferencas": tabela.reset_index(drop=True), "n_tipicos": int((p1["Atípico"] == "Típico").sum()),
            "n_atipicos": int((p1["Atípico"] == "Atípico").sum()), "medias": medias}


def _limiares(df):
    linhas = []
    for lim in (3.0, 3.5, 3.8):
        y = (df["GPA"] >= lim).astype(int)
        Xtr, Xte, ytr, yte = train_test_split(
            df[FEATURES_MODELO], y, test_size=0.2, random_state=SEMENTE, stratify=y
        )
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.03, class_weight="balanced", random_state=SEMENTE
        ).fit(Xtr, ytr)
        linhas.append({
            "Limiar (GPA ≥)": lim, "% de positivos": round(float(y.mean() * 100), 1),
            "F1": round(f1_score(yte, clf.predict(Xte)), 3),
            "AUC-ROC": round(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]), 3),
        })
    return pd.DataFrame(linhas)


@lru_cache(maxsize=1)
def _calcular(chave):
    # chave só serve para o cache; o df e o motor vêm de _DF_ATUAL e _MOTOR_ATUAL
    df = _DF_ATUAL
    pca = _pca_e_outliers(df)
    return {
        "vazamento": _vazamento(df),
        "composicao": _composicao_atipicos(pca["dados"]),
        "limiares": _limiares(df),
        "pca": pca,
        "classificacao": _classificacao(df),
        "explicabilidade": _shap_e_justica(df, _MOTOR_ATUAL),
    }


_DF_ATUAL = None
_MOTOR_ATUAL = None


def calcular_analises_avancadas(df, motor):
    """Roda tudo sobre a base completa e guarda o resultado em cache.

    `motor` é o resultado de treinar_motor_preditivo(df): SHAP e justiça usam esse mesmo modelo.
    """
    global _DF_ATUAL, _MOTOR_ATUAL
    _DF_ATUAL = df.reset_index(drop=True)
    _MOTOR_ATUAL = motor
    return _calcular((len(df), round(float(df["GPA"].sum()), 4), id(motor)))


def grafico_pca_outliers(dados):
    ordem_perfis = sorted(dados["Perfil"].dropna().unique())
    mapa_cores = {
        perfil: CATEGORICAL_PALETTE[indice % len(CATEGORICAL_PALETTE)]
        for indice, perfil in enumerate(ordem_perfis)
    }
    return criar_grafico_densidade_por_grupo(
        dados,
        "PC1",
        "PC2",
        "Perfil",
        ordem_perfis,
        mapa_cores,
        "Componente principal 1 (PC1)",
        "Componente principal 2 (PC2)",
        "Hábitos dos estudantes em dois componentes principais (PCA)",
        destaques=dados.loc[dados["Atípico"] == "Atípico"],
        label_destaques="Densidade de estudantes atípicos (HDBSCAN)"
    )


def grafico_shap(shap_df):
    return px.bar(shap_df, x="|SHAP| médio", y="Variável", orientation="h",
                  labels={"|SHAP| médio": "|SHAP| médio (pontos de GPA)", "Variável": ""})


def grafico_forca_perfis(motor):
    """Gráfico de força por perfil: quanto cada variável empurra o GPA previsto
    para cima (verde) ou para baixo (vermelho) em relação à média geral do modelo."""
    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    shap_teste, base = motor.get("shap_teste"), motor.get("shap_base")
    if shap_teste is None:
        return None
    perfis = motor["X_test"]["cluster_perfil"]
    medias = shap_teste.groupby(perfis).mean()
    contagem = perfis.value_counts()
    ordem = sorted(medias.index)
    fig = make_subplots(
        rows=1, cols=len(ordem), shared_yaxes=True, horizontal_spacing=0.04,
        subplot_titles=[
            f"{p.replace('Perfil Comportamental ', 'Perfil ')} ({contagem[p]} alunos)<br>"
            f"<sup>{base:.2f} → {base + medias.loc[p].sum():.2f}</sup>".replace(".", ",")
            for p in ordem
        ],
    )
    variaveis = list(shap_teste.columns)
    rotulos = [ROTULOS_CURTOS.get(v, v) for v in variaveis]
    for i, p in enumerate(ordem, start=1):
        valores = medias.loc[p, variaveis].to_numpy()
        fig.add_trace(go.Bar(
            x=valores, y=rotulos, orientation="h",
            marker_color=["#34D399" if v >= 0 else "#F43F5E" for v in valores],
            text=[f"{v:+.2f}".replace(".", ",") for v in valores], textposition="outside",
            hovertemplate="%{y}: %{x:+.3f} ponto de GPA<extra>" + p + "</extra>",
            showlegend=False,
        ), row=1, col=i)
        fig.add_vline(x=0, line_color="#94A3B8", line_width=1, row=1, col=i)
    limite = float(np.abs(medias.to_numpy()).max()) * 1.45
    fig.update_xaxes(range=[-limite, limite], title_text="Contribuição (pontos de GPA)")
    fig.update_layout(height=430, margin=dict(t=90, b=60))
    return fig


def grafico_confusao(matriz, titulo):
    return px.imshow(
        matriz, text_auto=True, x=["Previsto abaixo", "Previsto ≥ 3,5"],
        y=["Real abaixo", "Real ≥ 3,5"], aspect="auto", title=titulo,
    )
