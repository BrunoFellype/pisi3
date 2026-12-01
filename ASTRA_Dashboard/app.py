# -------------------------------------------------------------------------
# CONFIGURAÇÃO DE DIRETÓRIOS E IMPORTAÇÕES UNIFICADAS DO PROJETO ASTRA
# -------------------------------------------------------------------------
import os
import sys
from functools import lru_cache
from pathlib import Path

DASHBOARD_ROOT = Path(__file__).resolve().parent
if str(DASHBOARD_ROOT) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_ROOT))

from dash import Dash, Input, Output, State, dcc, html, dash_table
import pandas as pd
import plotly.express as px
import numpy as np

# Bloco unificado de importação dos motores analíticos (Correlações, K-Means e Predição)
from analysis.correlacoes import (
    HABIT_VARIABLES,
    PERFORMANCE_VARIABLES,
    calcular_correlacoes,
    calcular_matriz_correlacoes
)
from analysis.clusters import executar_kmeans
from analysis.avancado import (
    calcular_analises_avancadas, grafico_shap, grafico_confusao, grafico_forca_perfis,
)
from analysis.predicao import (
    treinar_motor_preditivo, atribuir_perfil, explicar_shap, FEATURES_HABITOS_CLUSTER,
)
from analysis.correlacoes import calcular_correlacoes, calcular_matriz_correlacoes
from data.load import get_Dataset
from visualization.graphs import (
    criar_grafico_gpa_major, criar_grafico_genero,
    criar_grafico_internet, criar_grafico_perfil_clusters, criar_grafico_renda,
    criar_grafico_distribuicao_gpa, criar_grafico_distribuicao_notas,
    criar_grafico_comparacao_modelos, criar_grafico_cotovelo_silhueta,
    criar_grafico_trabalho, criar_heatmap_correlacao,
    criar_grafico_real_vs_previsto, criar_grafico_dispersao_correlacao,
    criar_grafico_amostra_clusters, criar_grafico_kde_gpa_perfis, criar_grafico_forca_individual,
)
from visualization.style import ASTRA_COLORS, estilizar_grafico

TAB_STYLE = {
    "backgroundColor": "#0F172A",
    "color": "#94A3B8",
    "borderBottom": "1px solid #1E293B",
    "padding": "12px 18px",
    "fontWeight": "600"
}

TAB_SELECTED_STYLE = {
    "backgroundColor": "#1E293B",
    "color": "#38BDF8",
    "borderTop": "3px solid #38BDF8",
    "borderBottom": "1px solid #1E293B",
    "padding": "12px 18px",
    "fontWeight": "700"
}

ROTULOS_VARIAVEIS = {
    "student_id": "Identificador do estudante",
    "age": "Idade",
    "gender": "Gênero",
    "country": "País",
    "major": "Curso",
    "university_year": "Ano acadêmico",
    "GPA": "Desempenho acadêmico (GPA)",
    "study_hours_per_day": "Horas de estudo por dia",
    "class_attendance_percent": "Frequência nas aulas (%)",
    "sleep_hours": "Horas de sono por noite",
    "screen_time_hours": "Tempo de tela (horas)",
    "social_media_hours": "Tempo em redes sociais (horas)",
    "gaming_hours": "Tempo com jogos (horas)",
    "exercise_hours_per_week": "Atividade física (horas por semana)",
    "part_time_job": "Trabalho em meio período",
    "relationship_status": "Estado civil",
    "family_income_level": "Faixa de renda familiar",
    "internet_quality": "Qualidade da internet",
    "mental_stress_level": "Nível de estresse mental",
    "AI_tool_usage_hours": "Horas de uso de ferramentas de IA",
    "favorite_AI_tool": "Ferramenta de IA preferida",
    "note_taking_method": "Método de anotação",
    "exam_preparation_days": "Dias de preparação para exames",
    "coffee_consumption_per_day": "Consumo diário de café",
    "extracurricular_hours_per_week": "Horas semanais em atividades extracurriculares",
    "final_exam_score": "Nota da prova final",
    "assignment_score": "Nota das atividades"
}

try:
    import sklearn
    SKLEARN_DISPONIVEL = True
except ImportError:
    SKLEARN_DISPONIVEL = False

app = Dash(__name__, title="ASTRA - Inteligência Acadêmica", suppress_callback_exceptions=True)

# Template HTML base com regras de hover de alto contraste
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            /* 1. Opções da Sidebar (Radio e Checkbox) */
            #trabalho label,
            .dash-radioitems label,
            #ativar-kmeans label,
            .dash-checklist label {
                color: #c084fc !important;
                cursor: pointer;
                font-size: 13px;
                transition: all 0.2s ease-in-out !important;
            }

            /* Efeito Hover nas opções de seleção */
            #trabalho label:hover,
            .dash-radioitems label:hover,
            #ativar-kmeans label:hover,
            .dash-checklist label:hover {
                color: #ffffff !important;
                text-shadow: 0 0 10px #ede4ff, 0 0 20px #c084fc !important;
            }

            /* 2. Destaque dos números dos sliders ao passar o mouse ou quando ativos */
            .rc-slider-mark-text:hover,
            .rc-slider-mark-text-active,
            div.rc-slider-mark span:hover {
                color: #ffffff !important;
                font-weight: 800 !important;
                text-shadow: 0 0 10px #ffffff !important;
            }

            /* 3. Trilho e marcador do Slider */
            .rc-slider-track {
                background-color: #8b5cf6 !important;
            }

            .rc-slider-handle {
                border-color: #c084fc !important;
                background-color: #201d2a !important;
            }

            .rc-slider-handle:hover,
            .rc-slider-handle-dragging.rc-slider-handle-dragging {
                border-color: #ffffff !important;
                box-shadow: 0 0 12px #c084fc !important;
            }

            #parametros-simulador .rc-slider-tooltip-inner {
                background-color: #F8FAFC !important;
                color: #1F2937 !important;
                border: 1px solid #CBD5E1 !important;
                font-weight: 700 !important;
            }

            #parametros-simulador .rc-slider-tooltip-arrow {
                border-top-color: #F8FAFC !important;
            }

            #parametros-simulador input[type="number"] {
                background-color: #F8FAFC !important;
                color: #1F2937 !important;
                border-color: #CBD5E1 !important;
            }

            #parametros-simulador input[type="number"]:focus,
            #parametros-simulador input[type="number"]:focus-visible {
                color: #111827 !important;
                border-color: #8B5CF6 !important;
                outline: 2px solid rgba(139, 92, 246, 0.35) !important;
            }

            #parametros-simulador input[type="number"]:disabled,
            #parametros-simulador input[type="number"][readonly] {
                background-color: #E5E7EB !important;
                color: #374151 !important;
                opacity: 1 !important;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

server = app.server
df_raw = get_Dataset()

CSS = {"backgroundColor": ASTRA_COLORS["bg_dark"], "color": ASTRA_COLORS["text_primary"], "fontFamily": "Plus Jakarta Sans, sans-serif", "minHeight": "100vh", "padding": "24px 32px"}
SIDEBAR = {"backgroundColor": "#0F172A", "borderRight": "1px solid #1E293B", "padding": "20px", "width": "285px", "flexShrink": 0}
CONTENT = {"flex": 1, "padding": "0 0 0 26px", "minWidth": 0}
CARD = {"background": "linear-gradient(135deg, #1E293B 0%, #0F172A 100%)", "border": "1px solid #334155", "borderTop": "3px solid #38BDF8", "borderRadius": "12px", "padding": "16px 20px"}
GRID_2 = {"display": "grid", "gridTemplateColumns": "repeat(2, minmax(0, 1fr))", "gap": "20px", "alignItems": "stretch"}
GRID_3 = {"display": "grid", "gridTemplateColumns": "repeat(3, minmax(0, 1fr))", "gap": "16px"}
GRID_4 = {"display": "grid", "gridTemplateColumns": "repeat(4, minmax(0, 1fr))", "gap": "12px"}


def mark_style(text):
    return {
        "label": str(text),
        "style": {
            "color": "#c084fc",
            "fontSize": "11px",
            "fontWeight": "600"
        }
    }


def control_label(text):
    return html.Label(text, style={"color": "#ede4ff", "fontWeight": "600", "display": "block", "marginBottom": "8px"})


def multi_control(identifier, label, options):
    rotulos_opcoes = {
        "Biology": "Biologia",
        "Business": "Negócios",
        "Computer Science": "Ciência da Computação",
        "Economics": "Economia",
        "Engineering": "Engenharia",
        "Law": "Direito",
        "Mathematics": "Matemática",
        "Medicine": "Medicina",
        "Physics": "Física",
        "Psychology": "Psicologia",
        "Female": "Feminino",
        "Male": "Masculino",
        "High": "Alta",
        "Low": "Baixa",
        "Middle": "Média",
        "Handwritten": "Manuscrito",
        "Mixed": "Misto"
    }
    return html.Div([
        control_label(label),
        dcc.Dropdown(
            id=identifier,
            options=[
                {
                    "label": (
                        f"{item}º ano"
                        if identifier == "anos"
                        else rotulos_opcoes.get(str(item), str(item))
                    ),
                    "value": item
                }
                for item in options
            ],
            value=options,
            multi=True,
            style={"color": "#0F172A"}
        )
    ], style={"marginBottom": "18px"})


def metric(label, value, delta=None):
    children = [
        html.Div(
            label,
            style={
                "color": "#c084fc",
                "fontSize": "0.82rem",
                "fontWeight": "600",
                "textTransform": "uppercase"
            }
        ),
        html.Div(
            value,
            style={
                "color": "#ede4ff",
                "fontSize": "1.85rem",
                "fontWeight": "800",
                "marginTop": "5px"
            }
        )
    ]
    if delta is not None:
        children.append(html.Div(delta, style={"color": "#34D399", "fontSize": "0.85rem"}))
    return html.Div(children, style=CARD)


def metric_featured(label, value, description=None):
    return html.Div(
        [
            html.P(
                label.upper(),
                style={
                    "fontSize": "0.78rem",
                    "fontWeight": "700",
                    "letterSpacing": "1.2px",
                    "color": "#94A3B8",
                    "margin": "0 0 12px 0"
                }
            ),
            html.H2(
                value,
                style={
                    "fontSize": "2.2rem",
                    "fontWeight": "800",
                    "color": ASTRA_COLORS["accent_cyan"],
                    "margin": "0 0 8px 0"
                }
            ),
            html.P(
                description,
                style={
                    "fontSize": "0.88rem",
                    "color": "#94A3B8",
                    "margin": "0"
                }
            ) if description else None
        ],
        style={
            **CARD,
            "padding": "26px 30px",
            "borderLeft": f"4px solid {ASTRA_COLORS['accent_cyan']}",
            "marginBottom": "28px"
        }
    )


def graph(figure):
    return dcc.Graph(figure=figure, config={"displayModeBar": False}, style={"backgroundColor": ASTRA_COLORS["card_dark"]})


def dashboard_section(titulo, descricao, children):
    return html.Section(
        [
            html.Div(
                [
                    html.H2(
                        titulo,
                        style={
                            "fontSize": "1.3rem",
                            "fontWeight": "700",
                            "color": ASTRA_COLORS["text_primary"],
                            "marginBottom": "6px"
                        }
                    ),
                    html.P(
                        descricao,
                        style={
                            "color": "#94A3B8",
                            "fontSize": "0.9rem",
                            "marginBottom": "20px"
                        }
                    )
                ]
            ),
            *children
        ],
        style={
            "marginBottom": "36px"
        }
    )


def gpa_para_nota(gpa):
    return (gpa / 4) * 10


def br(valor, casas=2, sinal=False):
    """Formata número no padrão brasileiro (vírgula decimal)."""
    return format(valor, f"{'+' if sinal else ''}.{casas}f").replace(".", ",")


def filtered_data(cursos, anos, generos, idade, trabalho, estresse, frequencia, rendas, metodos):
    data = df_raw.copy()
    if cursos:
        data = data[data["major"].isin(cursos)]
    if anos:
        data = data[data["university_year"].isin(anos)]
    if generos:
        data = data[data["gender"].isin(generos)]
    data = data[(data["age"] >= idade[0]) & (data["age"] <= idade[1])]
    if trabalho == "Sim (Trabalha)":
        data = data[data["part_time_job"] == "Yes"]
    elif trabalho == "Não":
        data = data[data["part_time_job"] == "No"]
    data = data[(data["mental_stress_level"] >= estresse[0]) & (data["mental_stress_level"] <= estresse[1])]
    data = data[(data["class_attendance_percent"] >= frequencia[0]) & (data["class_attendance_percent"] <= frequencia[1])]
    if rendas:
        data = data[data["family_income_level"].isin(rendas)]
    if metodos:
        data = data[data["note_taking_method"].isin(metodos)]
    return data


def project_section():
    return html.Section([
        html.H2(
            "Sobre o Projeto",
            style={
                "color": "#F8FAFC",
                "marginBottom": "12px"
            }
        ),
        html.P(
            "O ASTRA apresenta uma análise exploratória e preditiva "
            "de dados sobre hábitos e desempenho acadêmico universitário.",
            style={
                "color": "#CBD5E1",
                "fontSize": "1rem",
                "lineHeight": "1.7",
                "marginBottom": "24px"
            }
        ),
        html.Div([
            html.H3(
                "Objetivo principal",
                style={"color": "#C0A7EA", "marginTop": "0"}
            ),
            html.P(
                "Desenvolver uma plataforma analítica e preditiva que "
                "centraliza a rotina acadêmica universitária, "
                "correlacionando hábitos de estudo, sono, bem-estar e "
                "uso de ferramentas tecnológicas para antecipar o "
                "desempenho acadêmico (GPA) e reduzir o risco de "
                "sobrecarga estudantil.",
                style={
                    "color": "#CBD5E1",
                    "lineHeight": "1.7",
                    "marginBottom": "0"
                }
            )
        ], style={
            "backgroundColor": "#1E293B",
            "padding": "20px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "20px"
        }),
        html.Details([
            html.Summary(
                "🎯 Objetivos secundários",
                style={
                    "cursor": "pointer",
                    "fontSize": "1.05rem",
                    "fontWeight": "700",
                    "color": "#F8FAFC"
                }
            ),
            dcc.Markdown("""
- **Investigação exploratória:** realizar a limpeza, transformação e análise exploratória de dados multivariados sobre hábitos de 10.000 estudantes universitários.
- **Identificação de fatores críticos:** mapear correlações estatísticas entre indicadores comportamentais e o rendimento acadêmico final.
- **Modelagem preditiva:** estruturar modelos de regressão capazes de estimar a pontuação acadêmica com base em registros diários.
- **Interface de suporte à decisão:** disponibilizar um painel interativo intuitivo que transforme métricas estatísticas em recomendações práticas.
            """, style={
                "color": "#CBD5E1",
                "lineHeight": "1.8",
                "marginTop": "14px"
            })
        ], style={
            "backgroundColor": "#0F172A",
            "padding": "18px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "20px"
        }),
        html.Details([
            html.Summary(
                "❓ Perguntas norteadoras da pesquisa",
                style={
                    "cursor": "pointer",
                    "fontSize": "1.05rem",
                    "fontWeight": "700",
                    "color": "#F8FAFC"
                }
            ),
            html.Div([
                html.P(
                    "1. De que maneira o equilíbrio entre horas de sono "
                    "e nível de estresse modula o impacto das horas de "
                    "estudo no desempenho acadêmico (GPA)?",
                    style={
                        "color": "#CBD5E1",
                        "lineHeight": "1.7"
                    }
                ),
                html.P(
                    "2. Qual é a correlação do uso de ferramentas de "
                    "Inteligência Artificial no desempenho dos estudantes "
                    "quando contrastado com o tempo gasto em redes sociais "
                    "e a frequência às aulas?",
                    style={
                        "color": "#CBD5E1",
                        "lineHeight": "1.7",
                        "marginBottom": "0"
                    }
                )
            ], style={"marginTop": "14px"})
        ], style={
            "backgroundColor": "#0F172A",
            "padding": "18px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "20px"
        })
    ])


def methodology_section():
    return html.Section([
        html.H2(
            "Metodologia da Análise",
            style={
                "color": "#F8FAFC",
                "marginBottom": "12px"
            }
        ),
        html.P(
            "Esta seção apresenta os procedimentos utilizados para "
            "explorar os dados, investigar relações entre hábitos e "
            "desempenho acadêmico e identificar perfis de estudantes.",
            style={
                "color": "#CBD5E1",
                "fontSize": "1rem",
                "lineHeight": "1.7",
                "marginBottom": "24px"
            }
        ),
        html.Details([
            html.Summary(
                "📂 1. Dados e preparação",
                style={
                    "cursor": "pointer",
                    "fontSize": "1.05rem",
                    "fontWeight": "700",
                    "color": "#C0A7EA"
                }
            ),
            dcc.Markdown("""
O estudo utiliza um conjunto de dados sobre estudantes universitários, disponibilizado no Kaggle, composto por **10.000 registros e 27 variáveis**.

Os dados abrangem características dos estudantes, hábitos cotidianos, utilização de ferramentas tecnológicas e indicadores de desempenho acadêmico.

A preparação dos dados é importante para verificar sua consistência e adequação às análises estatísticas e aos modelos utilizados no dashboard. 

Antes das análises, foram investigados valores atípicos, dados ausentes, a interpretação da base de dados e os objetivos possíveis dentro dos limites das 27 variáveis.
            """, style={
                "color": "#CBD5E1",
                "lineHeight": "1.8",
                "marginTop": "14px"
            })
        ], style={
            "backgroundColor": "#0F172A",
            "padding": "18px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "16px"
        }),
        html.Details([
            html.Summary(
                "📊 2. Análise exploratória e correlações",
                style={
                    "cursor": "pointer",
                    "fontSize": "1.05rem",
                    "fontWeight": "700",
                    "color": "#C0A7EA"
                }
            ),
            dcc.Markdown("""
A análise exploratória permite compreender as características do conjunto de dados e investigar possíveis relações entre os hábitos dos estudantes e seu desempenho acadêmico.

São utilizadas medidas estatísticas e visualizações para examinar a distribuição das variáveis e identificar padrões relevantes.

Para investigar as relações entre as variáveis, o dashboard utiliza:

- **Correlação de Pearson:** avalia a intensidade e a direção da relação linear entre duas variáveis.
- **Correlação de Spearman:** avalia a intensidade e a direção de relações monotônicas com base nos postos dos valores.

A análise também considera a significância estatística e a correção para múltiplas comparações, auxiliando na interpretação dos resultados encontrados. 

Entre as 27 variáveis, três são essenciais para a análise: GPA, nota da prova final e nota das atividades. O GPA é a variável-alvo.
            """, style={
                "color": "#CBD5E1",
                "lineHeight": "1.8",
                "marginTop": "14px"
            })
        ], style={
            "backgroundColor": "#0F172A",
            "padding": "18px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "16px"
        }),
        html.Details([
            html.Summary(
                "🧩 3. Agrupamento de estudantes — K-Means",
                style={
                    "cursor": "pointer",
                    "fontSize": "1.05rem",
                    "fontWeight": "700",
                    "color": "#C0A7EA"
                }
            ),
            dcc.Markdown("""
O algoritmo **K-Means** é utilizado para agrupar estudantes com características semelhantes, permitindo explorar diferentes perfis presentes no conjunto de dados.

As variáveis de entrada são cinco hábitos: horas de estudo, horas de sono, nível de estresse, frequência às aulas e horas em redes sociais. Todas são padronizadas com **StandardScaler** (média 0 e desvio padrão 1). O **GPA não entra** no agrupamento: ele é usado apenas para ordenar e nomear os perfis encontrados.

O procedimento é executado para diferentes quantidades de grupos, com valores de **K entre 2 e 8**.

Para visualizar os perfis em duas dimensões, aplica-se a **PCA** (Análise de Componentes Principais) sobre as variáveis padronizadas. A PCA serve só para o gráfico; o K-Means roda no espaço completo das cinco variáveis.

A avaliação dos agrupamentos considera duas métricas principais:

- **Inércia:** mede a soma dos quadrados das distâncias entre as observações e os respectivos centroides. Valores menores indicam grupos mais compactos, embora a métrica tenda a diminuir à medida que o número de grupos aumenta.
- **Coeficiente de silhueta:** avalia a proximidade das observações em relação ao próprio grupo em comparação com os demais. Valores mais elevados geralmente indicam melhor separação entre os agrupamentos.

Os resultados permitem comparar as configurações testadas e examinar as características médias dos grupos identificados.
            """, style={
                "color": "#CBD5E1",
                "lineHeight": "1.8",
                "marginTop": "14px"
            })
        ], style={
            "backgroundColor": "#0F172A",
            "padding": "18px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "20px"
        }),
        html.Details([
            html.Summary(
                "🧠 4. Modelagem preditiva e avaliação",
                style={
                    "cursor": "pointer",
                    "fontSize": "1.05rem",
                    "fontWeight": "700",
                    "color": "#C0A7EA"
                }
            ),
            dcc.Markdown("""
A etapa de modelagem preditiva busca estimar o **desempenho acadêmico (GPA)** dos estudantes a partir das características utilizadas pelo motor preditivo.

Para isso, o dashboard compara três algoritmos de regressão:

- **Regressão Ridge:** regressão linear com regularização L2, que reduz a influência de coeficientes excessivamente elevados e melhora a estabilidade das estimativas.
- **Random Forest Regressor:** combina diferentes árvores de decisão, permitindo representar relações não lineares entre as variáveis.
- **Gradient Boosting (HistGradientBoostingRegressor):** constrói árvores sequencialmente, buscando reduzir os erros produzidos nas etapas anteriores.

Além dos hábitos e da idade, os modelos recebem o **perfil comportamental** do estudante (K-Means com k = 3 sobre os cinco hábitos, sem o GPA). Esse agrupamento é ajustado apenas no conjunto de treino; os estudantes de teste são classificados nos perfis já aprendidos.

### Treinamento e validação

Os dados são divididos em dois conjuntos:

- **80% para treinamento:** utilizados no ajuste dos modelos.
- **20% para teste:** reservados para avaliar o desempenho preditivo em observações não utilizadas durante o treinamento.

A comparação dos algoritmos permite identificar o modelo com melhor desempenho segundo os critérios definidos no motor preditivo. As métricas também são calculadas no treino: se o resultado do treino for muito melhor que o do teste, há indício de sobreajuste.

A importância das variáveis é medida de duas formas, no **mesmo modelo** e no **mesmo conjunto de teste**: por **permutação** (embaralha-se uma variável e mede-se quanto o R² cai) e por **SHAP** (quantos pontos de GPA cada variável soma ou tira de cada previsão). As escalas são diferentes; a ordem das variáveis tende a ser a mesma (a aba Análises avançadas compara as duas). No simulador, o gráfico de força (SHAP) muda a cada rotina simulada.

### Métricas de avaliação

A qualidade das previsões é examinada por meio de três métricas:

| Métrica | Interpretação |
|---|---|
| **R²** | Indica a proporção da variabilidade do GPA explicada pelo modelo no conjunto avaliado. |
| **MAE** | Representa a média dos erros absolutos entre os valores reais e previstos. |
| **RMSE** | Mede a raiz do erro quadrático médio, atribuindo maior peso aos erros de maior magnitude. |

Para MAE e RMSE, valores menores indicam previsões mais próximas dos valores observados. Para R², valores maiores geralmente indicam melhor ajuste.

### Validação visual

O dashboard também apresenta um gráfico de dispersão comparando os valores reais e previstos do GPA no conjunto de teste.

A linha de referência representa a situação ideal, na qual o valor previsto é igual ao valor observado.

**Importante:** as estimativas representam associações aprendidas a partir dos dados. Elas não demonstram que alterações isoladas nos hábitos de um estudante causarão necessariamente mudanças em seu desempenho acadêmico.
            """, style={
                "color": "#CBD5E1",
                "lineHeight": "1.8",
                "marginTop": "14px"
            })
        ], style={
            "backgroundColor": "#0F172A",
            "padding": "18px",
            "borderRadius": "10px",
            "border": "1px solid #334155",
            "marginBottom": "20px"
        })
    ])


def dictionary_section():
    dictionary_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "Data",
        "dicionario_de_dados.md"
    )

    dictionary_text = (
        open(dictionary_path, encoding="utf-8").read()
        if os.path.exists(dictionary_path)
        else "Consulte o arquivo Data/dicionario_de_dados.md no repositório."
    )
    for coluna, rotulo in ROTULOS_VARIAVEIS.items():
        dictionary_text = dictionary_text.replace(f"`{coluna}`", f"`{rotulo}`")
    for valor, rotulo in {
        "Female": "Feminino",
        "Male": "Masculino",
        "Yes": "Sim",
        "No": "Não",
        "Low": "Baixa",
        "Middle": "Média",
        "High": "Alta",
        "Poor": "Ruim",
        "Average": "Média",
        "Good": "Boa",
        "Handwritten": "Manuscrito",
        "Mixed": "Misto",
        "None": "Não informado"
    }.items():
        dictionary_text = dictionary_text.replace(f"`{valor}`", f"`{rotulo}`")
    dictionary_text = (
        dictionary_text
        .replace("dataset", "conjunto de dados")
        .replace("outliers", "valores atípicos")
        .replace("Grade Point Average", "média de desempenho acadêmico")
        .replace("`AI_tool_usage_hours == 0`", "`horas de uso de ferramentas de IA iguais a zero`")
    )

    return html.Section([
        html.H2(
            "Dicionário de Dados",
            style={
                "color": "#F8FAFC",
                "marginBottom": "12px"
            }
        ),
        html.P(
            "Consulte a descrição das variáveis utilizadas no conjunto "
            "de dados, incluindo seus significados e características.",
            style={
                "color": "#CBD5E1",
                "lineHeight": "1.7",
                "marginBottom": "20px"
            }
        ),
        html.Details([
            html.Summary(
                "📖 Visualizar dicionário de dados",
                style={
                    "cursor": "pointer",
                    "fontSize": "1.05rem",
                    "fontWeight": "700",
                    "color": "#C0A7EA"
                }
            ),
            dcc.Markdown(
                dictionary_text,
                style={
                    "color": "#CBD5E1",
                    "marginTop": "18px",
                    "lineHeight": "1.8"
                }
            )
        ], style={
            "backgroundColor": "#0F172A",
            "padding": "18px",
            "borderRadius": "10px",
            "border": "1px solid #334155"
        })
    ])


def layout_controls():
    return html.Aside([
        html.H2("⚡ Filtros ASTRA", style={"color": "#38BDF8"}),
        html.P("Personalize sua análise:", style={"color": "#c084fc", "fontSize": "13px"}),
        
        multi_control("cursos", "Cursos (Graduação):", sorted(df_raw["major"].dropna().unique())),
        multi_control("anos", "Período / Ano acadêmico:", sorted(df_raw["university_year"].dropna().unique())),
        multi_control("generos", "Gênero:", sorted(df_raw["gender"].dropna().unique())),
        
        control_label("Faixa Etária (Idade):"),
        dcc.RangeSlider(
            id="idade",
            min=int(df_raw["age"].min()),
            max=int(df_raw["age"].max()),
            value=[int(df_raw["age"].min()), int(df_raw["age"].max())],
            step=1,
            marks={i: mark_style(str(i)) for i in range(18, 30, 2)}
        ),
        html.Div(style={"height": "20px"}),
        
        control_label("Trabalho em Meio Período:"),
        dcc.RadioItems(
            id="trabalho",
            options=[{"label": x, "value": x} for x in ["Todos", "Sim (Trabalha)", "Não"]],
            value="Todos",
            labelStyle={"display": "block", "marginBottom": "6px", "cursor": "pointer"}
        ),
        html.Div(style={"height": "18px"}),
        
        control_label("Faixa de Estresse Mental (0 a 10):"),
        dcc.RangeSlider(
            id="estresse",
            min=0,
            max=10,
            value=[0, 10],
            step=0.5,
            marks={i: mark_style(str(i)) for i in range(0, 11, 2)}
        ),
        html.Div(style={"height": "20px"}),
        
        control_label("Frequência às Aulas (%):"),
        dcc.RangeSlider(
            id="frequencia",
            min=0,
            max=100,
            value=[0, 100],
            step=5,
            marks={i: mark_style(f"{i}%") for i in range(0, 101, 25)}
        ),
        html.Div(style={"height": "20px"}),
        
        multi_control("rendas", "Nível de Renda Familiar:", sorted(df_raw["family_income_level"].dropna().unique())),
        multi_control("metodos", "Método de Anotação:", sorted(df_raw["note_taking_method"].dropna().unique())),
        html.Hr(style={"borderColor": "#1E293B", "margin": "24px 0"}),
        
        html.H3("🤖 Aprendizado de Máquina (K-Means)", style={"color": "#38BDF8"}),
        dcc.Checklist(
            id="ativar-kmeans",
            options=[{"label": " Ativar Clusterização K-Means", "value": "ativo"}],
            value=["ativo"],
            labelStyle={"cursor": "pointer"}
        ),
        html.Div(style={"height": "12px"}),
        control_label("Quantidade de Perfis (K):"),
        dcc.Slider(
            id="k-clusters",
            min=2,
            max=5,
            value=3,
            step=1,
            marks={i: mark_style(str(i)) for i in range(2, 6)}
        ),
    ], style=SIDEBAR)


app.layout = html.Div([
    layout_controls(),
    html.Main([
        html.Div([
            html.H1("ASTRA — Painel de Hábitos e Desempenho Acadêmico",
                    style={"color": "#F8FAFC", "marginBottom": "4px"}),
            html.P("Plataforma analítica e preditiva da rotina e rendimento universitário.",
                    style={"color": "#c084fc", "marginBottom": "20px"}),
        ]),
        dcc.Tabs(
            id="main-tabs",
            value="tab-simulador",
            children=[
                dcc.Tab(
                    label="Visão Geral", 
                    value="tab-geral", 
                    style=TAB_STYLE, 
                    selected_style=TAB_SELECTED_STYLE
                ),
                dcc.Tab(
                    label="Hábitos e Correlações", 
                    value="tab-correlacoes", 
                    style=TAB_STYLE, 
                    selected_style=TAB_SELECTED_STYLE
                ),
                dcc.Tab(
                    label="Perfis e Predição", 
                    value="tab-simulador", 
                    style=TAB_STYLE, 
                    selected_style=TAB_SELECTED_STYLE
                ),
                dcc.Tab(
                    label="Análises Avançadas",
                    value="tab-avancado",
                    style=TAB_STYLE,
                    selected_style=TAB_SELECTED_STYLE
                ),
                dcc.Tab(
                    label="Metodologia",
                    value="tab-metodologia", 
                    style=TAB_STYLE, 
                    selected_style=TAB_SELECTED_STYLE
                ),
            ],
            style={"marginBottom": "24px"}
        ),
        html.Div(id="dashboard-content")
    ], style=CONTENT)
], style={**CSS, "display": "flex"})


# -------------------------------------------------------------------------
# CACHE EM MEMÓRIA DO MOTOR PREDITIVO (@LRU_CACHE)
# -------------------------------------------------------------------------
# Utiliza @lru_cache(maxsize=1) para garantir que o torneio de modelos de regressão
# (Ridge, Random Forest e HistGradientBoosting) seja treinado apenas uma única vez
# sobre a base bruta (df_raw), evitando retreinamento custoso a cada interação na UI.
@lru_cache(maxsize=1)
def obter_motor_preditivo():
    return treinar_motor_preditivo(df_raw)


def _tabela_escura(df):
    rotulos = {
        **ROTULOS_VARIAVEIS,
        "Female": "Feminino",
        "Male": "Masculino",
        "Yes": "Sim",
        "No": "Não",
        "Low": "Baixa",
        "Middle": "Média",
        "High": "Alta",
        "Poor": "Ruim",
        "Average": "Média",
        "Good": "Boa",
        "Handwritten": "Manuscrito",
        "Mixed": "Misto",
        "Digital": "Digital"
    }
    dados = df.copy()
    for coluna in dados.select_dtypes(include=["object", "string"]).columns:
        dados[coluna] = dados[coluna].map(
            lambda valor: rotulos.get(valor, valor) if isinstance(valor, str) else valor
        )
    for coluna in dados.select_dtypes(include=["float"]).columns:
        dados[coluna] = dados[coluna].map(lambda v: "" if pd.isna(v) else str(v).replace(".", ","))
    return dash_table.DataTable(
        data=dados.to_dict("records"),
        columns=[
            {"name": rotulos.get(str(coluna), str(coluna)), "id": str(coluna)}
            for coluna in dados.columns
        ],
        style_table={"overflowX": "auto", "marginBottom": "20px"},
        style_header={"backgroundColor": "#1E293B", "color": "#F8FAFC", "fontWeight": "bold"},
        style_cell={"backgroundColor": "#0F172A", "color": "#CBD5E1", "padding": "10px", "border": "1px solid #334155"},
    )


def layout_analises_avancadas():
    """Aba com PCA, outliers (HDBSCAN), classificação, SHAP e justiça. Usa a base completa."""
    if not SKLEARN_DISPONIVEL:
        return html.P("O pacote scikit-learn não está disponível.", style={"color": "#FBBF24"})

    motor = obter_motor_preditivo()
    r = calcular_analises_avancadas(df_raw, motor)
    pca, clf, expl = r["pca"], r["classificacao"], r["explicabilidade"]
    dados = pca["dados"]
    comp, vaz = r["composicao"], r["vazamento"]
    var1, var2 = pca["variancia"]
    n_out = int((dados["Atípico"] == "Atípico").sum())
    p1 = dados[dados["Perfil"] == "Perfil 1"]
    out_p1 = p1[p1["Atípico"] == "Atípico"]

    cols = ["GPA"] + list(pca["cargas"]["Hábito"])
    comparativo = pd.DataFrame([
        {
            "Grupo": nome, "Alunos": len(g),
            **{c: f"{g[c].mean():.2f} ± {g[c].std():.2f}".replace(".", ",") if len(g) > 1 else "-" for c in cols},
        }
        for nome, g in [("Perfil 1 (todos)", p1), ("Perfil 1 atípicos", out_p1)]
    ])

    fig_forca = grafico_forca_perfis(motor)
    if fig_forca is not None:
        estilizar_grafico(fig_forca, "Gráfico de força por perfil: o que puxa o GPA previsto de cada grupo")
        fig_forca.update_layout(height=430, margin=dict(t=110, b=60))

    figs_confusao = []
    for nome, m in clf["matrizes"].items():
        fig_c = grafico_confusao(m, nome)
        estilizar_grafico(fig_c, nome)
        figs_confusao.append(graph(fig_c))

    blocos = [
        html.H2("🔬 Análises Avançadas", style={"color": "#38BDF8"}),
        html.P(f"Calculadas sobre a base completa ({len(df_raw):,} alunos), ignorando os filtros da barra lateral.".replace(",", "."),
               style={"color": "#c084fc"}),

        html.H3("1. Perfis explicados por gráficos de força (SHAP)", style={"color": "#F8FAFC"}),
        html.P(
            "Em vez de resumir os hábitos em eixos abstratos (PCA), mostramos por que cada perfil tem o GPA "
            "previsto que tem. Cada barra é a contribuição média da variável (SHAP) para os alunos daquele perfil "
            f"no conjunto de teste, partindo da média do modelo ({br(motor['shap_base'], 2)}). "
            "Verde empurra o GPA para cima; vermelho, para baixo.",
            style={"color": "#94A3B8"}),
        graph(fig_forca) if fig_forca is not None else html.P("SHAP indisponível.", style={"color": "#FBBF24"}),
        html.P(
            f"Silhueta do K-Means (k=3) nos 5 hábitos: {br(pca['sil_orig'], 3)}. "
            f"O PCA ({br((var1 + var2) * 100, 1)}% da variação em 2 eixos) fica só como etapa técnica do HDBSCAN abaixo.",
            style={"color": "#64748B", "fontSize": "0.85rem"}),

        html.H3("2. Alunos atípicos (HDBSCAN)", style={"color": "#F8FAFC", "marginTop": "28px"}),
        html.P(
            f"O HDBSCAN marcou {n_out} alunos ({br(n_out / len(dados) * 100, 2)}% da base) fora de qualquer região densa. "
            f"No Perfil 1 (melhor GPA) são {len(out_p1)} alunos ({br(len(out_p1) / len(p1) * 100, 2)}%): "
            "bons em GPA, mas com hábitos diferentes dos colegas.",
            style={"color": "#94A3B8"}),
        _tabela_escura(comparativo),
        html.P(
            f"O que diferencia os {comp['n_atipicos']} atípicos dos {comp['n_tipicos']} típicos do Perfil 1? "
            "Maiores diferenças de composição (pontos percentuais):",
            style={"color": "#94A3B8"}),
        _tabela_escura(comp["diferencas"]),
        html.P("Médias de estresse, sono e estudo nos dois grupos:", style={"color": "#94A3B8"}),
        _tabela_escura(comp["medias"].reset_index()),

        html.H3("3. Vazamento de informações do GPA", style={"color": "#F8FAFC", "marginTop": "28px"}),
        html.P(
            f"As notas de prova e de trabalhos têm correlação {br(vaz['corr_prova'], 2)} e {br(vaz['corr_trabalhos'], 2)} "
            "com o GPA: são resultados acadêmicos, quase a mesma informação do alvo. Por isso ficam fora de todos "
            "os modelos. A tabela mostra o quanto cada grupo explica o GPA (R² no teste). "
            "O GPA também não entra no K-Means.",
            style={"color": "#94A3B8"}),
        _tabela_escura(vaz["tabela"]),

        html.H3("4. Classificação: GPA ≥ 3,5", style={"color": "#F8FAFC", "marginTop": "28px"}),
        html.P(
            f"{br(clf['positivos'], 1)}% dos alunos passam do limiar. Comparamos o modelo com e sem "
            "balanceamento das classes. Usa só hábitos e idade (sem nota de prova nem trabalhos, para não vazar o GPA).",
            style={"color": "#94A3B8"}),
        _tabela_escura(clf["metricas"]),
        html.Div(figs_confusao, style=GRID_2),
        html.P("Outros limiares de corte (modelo balanceado). Na conversão linear para 0 a 10 (GPA × 2,5), 3,5 equivale a 8,75:",
               style={"color": "#94A3B8"}),
        _tabela_escura(r["limiares"]),

        html.H3("5. Explicabilidade (SHAP)", style={"color": "#F8FAFC", "marginTop": "28px"}),
    ]

    if expl["shap"] is not None:
        fig_shap = grafico_shap(expl["shap"])
        estilizar_grafico(fig_shap, f"Quanto cada variável move a previsão do GPA (|SHAP| médio) — {expl['modelo']}")
        blocos.append(graph(fig_shap))
        blocos.append(html.P(
            f"SHAP e permutação usam o mesmo modelo do simulador e o mesmo conjunto de teste "
            f"({len(motor['X_test']):,} alunos). ".replace(",", ".") + "As escalas são diferentes: SHAP mede pontos de GPA; a permutação mede a queda do R², que cresce "
            "com o quadrado do erro e por isso exagera a variável mais forte. " + (
                "As posições coincidem nos dois métodos:" if (expl["comparacao"]["Posição SHAP"] == expl["comparacao"]["Posição permutação"]).all()
                else "As posições diferem em algumas variáveis:"),
            style={"color": "#94A3B8"}))
        blocos.append(_tabela_escura(expl["comparacao"]))
    else:
        blocos.append(html.P(expl["aviso"], style={"color": "#FBBF24"}))

    blocos.append(html.H3("6. Justiça: o erro é igual entre grupos?", style={"color": "#F8FAFC", "marginTop": "28px"}))
    blocos.append(html.P(
        f"Erro do modelo de GPA por grupo, no conjunto de teste (MAE geral = {br(expl['mae_geral'], 3)}). "
        "MAE ÷ MAE geral perto de 1 indica erro parecido para todos. Viés positivo = o modelo superestima o grupo; "
        "negativo = subestima. Gênero, país e renda não entram no modelo, mas podem se correlacionar com os hábitos.",
        style={"color": "#94A3B8"}))
    for tabela in expl["justica"].values():
        blocos.append(_tabela_escura(tabela))

    blocos += [
        html.H3("7. Normalização e balanceamento", style={"color": "#F8FAFC", "marginTop": "28px"}),
        html.Ul([
            html.Li("Normalização: StandardScaler (média 0, desvio 1) nos 5 hábitos antes do K-Means (e do PCA usado pelo HDBSCAN), "
                    "e nas variáveis numéricas dos modelos de regressão (junto com imputação pela mediana)."),
            html.Li("Divisão treino/teste: 80/20 com semente 42, feita antes de ajustar scaler, K-Means e modelos."),
            html.Li(f"Balanceamento: só na classificação (GPA ≥ 3,5 tem {br(clf['positivos'], 1)}% de positivos). "
                    "Comparamos sem balanceamento e com class_weight='balanced' (tabela da seção 4)."),
            html.Li("Regressão do GPA não é balanceada: o alvo é contínuo."),
        ], style={"color": "#94A3B8"}),
    ]

    return html.Section(blocos)


def layout_simulador_desempenho():
    if not SKLEARN_DISPONIVEL:
        return html.Section([
            html.H2("⚡ Motor Preditivo de Desempenho Acadêmico"),
            html.P("O pacote scikit-learn não está disponível.", style={"color": "#FBBF24"})
        ])

    return html.Div([
        html.H2("⚡ Simulador de Desempenho (Motor Preditivo)", style={"color": "#38BDF8"}),
        html.P("Simule cenários da rotina de um estudante e estime o impacto no GPA através dos modelos de regressão.",
                style={"color": "#c084fc", "marginBottom": "20px"}),
        
        html.H3("Parâmetros da Rotina a Simular", style={"color": "#F8FAFC", "marginBottom": "12px"}),
        html.Div([
            html.Div([
                control_label("Horas de estudo diário:"),
                dcc.Slider(
                    id="sim-estudo",
                    min=0.0,
                    max=10.0,
                    step=0.5,
                    value=4.0,
                    marks={i: mark_style(f"{i}h") for i in range(11)}
                )
            ]),
            html.Div([
                control_label("Frequência presencial às aulas (%):"),
                dcc.Slider(
                    id="sim-frequencia",
                    min=50,
                    max=100,
                    step=1,
                    value=85,
                    marks={50: mark_style("50%"), 75: mark_style("75%"), 100: mark_style("100%")}
                )
            ]),
            html.Div([
                control_label("Horas de sono por noite:"),
                dcc.Slider(
                    id="sim-sono",
                    min=3.0,
                    max=10.0,
                    step=0.5,
                    value=7.0,
                    marks={i: mark_style(f"{i}h") for i in range(3, 11)}
                )
            ]),
            html.Div([
                control_label("Nível de estresse mental (1 a 9, faixa da base):"),
                dcc.Slider(
                    id="sim-estresse",
                    min=1,
                    max=9,
                    step=0.5,
                    value=4.0,
                    marks={1: mark_style("Baixo"), 5: mark_style("Médio"), 9: mark_style("Alto")}
                )
            ]),
            html.Div([
                control_label("Tempo em redes sociais (h/dia):"),
                dcc.Slider(
                    id="sim-redes",
                    min=0.0,
                    max=8.0,
                    step=0.5,
                    value=2.0,
                    marks={i: mark_style(f"{i}h") for i in range(9)}
                )
            ]),
            html.Div([
                control_label("Idade do estudante (18 a 28, faixa da base):"),
                dcc.Slider(
                    id="sim-idade",
                    min=18,
                    max=28,
                    step=1,
                    value=21,
                    marks={18: mark_style("18"), 23: mark_style("23"), 28: mark_style("28")}
                )
            ]),
        ], id="parametros-simulador", style={"display": "grid", "gridTemplateColumns": "repeat(2, minmax(0, 1fr))", "gap": "20px", "marginBottom": "24px"}),

        html.Button("Calcular Previsão de Desempenho", id="gerar-previsao", n_clicks=1,
                    style={"padding": "12px 24px", "backgroundColor": "#38BDF8", "color": "#0F172A",
                           "border": 0, "borderRadius": "8px", "fontWeight": "800", "cursor": "pointer"}),

        html.Div(id="resultado-simulador-container", style={"marginTop": "24px"})
    ])


# -------------------------------------------------------------------------
# CALLBACK DO SIMULADOR DE DESEMPENHO E EXTRAÇÃO DE IMPORTÂNCIAS
# -------------------------------------------------------------------------
@app.callback(
    Output("resultado-simulador-container", "children"),
    Input("gerar-previsao", "n_clicks"),
    State("sim-estudo", "value"),
    State("sim-sono", "value"),
    State("sim-estresse", "value"),
    State("sim-frequencia", "value"),
    State("sim-redes", "value"),
    State("sim-idade", "value"),
    prevent_initial_call=False
)
def executar_simulacao(n_clicks, estudo, sono, estresse, frequencia, redes, idade):
    if not SKLEARN_DISPONIVEL:
        return html.Div()
    
    motor = obter_motor_preditivo()
    
    values = {
        "study_hours_per_day": estudo,
        "sleep_hours": sono,
        "mental_stress_level": estresse,
        "class_attendance_percent": frequencia,
        "social_media_hours": redes,
        "age": idade
    }

    # -------------------------------------------------------------------------
    # ATRIBUIÇÃO AUTOMÁTICA DE PERFIL COMPORTAMENTAL PARA A SIMULAÇÃO:
    # 1ª Tentativa: Usa o K-Means real ajustado no motor preditivo.
    # 2ª Tentativa (Fallback): Se o modelo falhar, usa a heurística de limiares.
    # -------------------------------------------------------------------------
    try:
        habitos_simulados = pd.DataFrame([{
            coluna: values[coluna] for coluna in FEATURES_HABITOS_CLUSTER
        }])
        perfil_simulado = atribuir_perfil(motor, habitos_simulados).iloc[0]
    except Exception:
        # Fallback heurístico caso o K-Means/atribuir_perfil apresente algum erro
        if estresse >= 7.0:
            perfil_simulado = "Perfil Comportamental C"
        elif estudo >= 5.0:
            perfil_simulado = "Perfil Comportamental A"
        else:
            perfil_simulado = "Perfil Comportamental B"

    values["cluster_perfil"] = perfil_simulado

    entrada = pd.DataFrame(
        [{feature: values.get(feature, 0) for feature in motor["features"]}], 
        columns=motor["features"]
    )
    
    gpa = max(0.0, min(4.0, float(motor["modelo"].predict(entrada)[0])))
    
    if sono < 5.5 and estresse >= 6.0:
        classificacao = "Indício de sobrecarga acadêmica"
        cor_status = "#F43F5E"
        obs = "Atenção: pouco sono com estresse alto é sinal de sobrecarga, mesmo quando o GPA previsto é bom."
    elif gpa >= 3.5:
        classificacao = "Alto desempenho acadêmico"
        cor_status = "#34D399"
        obs = "Padrão de rotina consistente e favorável para manter o GPA próximo da faixa máxima."
    elif gpa >= 2.5:
        classificacao = "Desempenho intermediário"
        cor_status = "#FBBF24"
        obs = "Desempenho médio. No modelo, as horas de estudo e a frequência às aulas são os fatores que mais elevam o GPA."
    else:
        classificacao = "Atenção ao desempenho"
        cor_status = "#F43F5E"
        obs = "Projeção abaixo de 2,5: rotina com risco de baixo desempenho."

    children = [
        html.Div([
            metric("Desempenho acadêmico estimado (GPA)", f"{br(gpa, 2)}"),
            html.Div([
                metric("Classificação projetada", classificacao),
                html.P(f"Equivalente a {br(gpa_para_nota(gpa), 2)}/10 na escala decimal. {obs}", 
                       style={"color": cor_status, "marginTop": "8px", "fontSize": "0.9rem"})
            ])
        ], style=GRID_2),
        html.P(f"Perfil comportamental atribuído automaticamente à simulação: {perfil_simulado}",
               style={"color": "#38BDF8", "fontSize": "0.85rem", "marginTop": "8px"}),
        html.P(f"Nota: estimativa estatística. O modelo foi treinado com {len(df_raw) - len(motor['X_test']):,} estudantes e testado com outros {len(motor['X_test']):,}.".replace(",", "."),
               style={"color": "#c084fc", "fontSize": "0.85rem", "marginTop": "4px"})
    ]

    # ---------------------------------------------------------------------
    # GRÁFICO DE FORÇA (SHAP LOCAL): muda a cada rotina simulada.
    # Mostra quanto cada variável empurra ESTA previsão para cima ou para baixo
    # a partir da média do modelo. Usa o mesmo modelo vencedor do torneio.
    # ---------------------------------------------------------------------
    rotulos_variaveis = {
        "age": "Idade",
        "social_media_hours": "Redes sociais (h/dia)",
        "sleep_hours": "Sono (h/noite)",
        "mental_stress_level": "Estresse (1 a 9)",
        "study_hours_per_day": "Estudo (h/dia)",
        "class_attendance_percent": "Frequência (%)",
        "cluster_perfil": "Perfil comportamental",
    }
    contribuicoes, base = explicar_shap(motor, entrada)
    if contribuicoes is not None:
        fig = criar_grafico_forca_individual(contribuicoes.iloc[0].to_dict(), base, gpa, rotulos_variaveis)
        children.append(graph(fig))
        children.append(html.P(
            "Verde soma pontos de GPA; vermelho tira. A soma das barras leva da média do modelo "
            f"({br(base, 2)}) ao GPA previsto. Modelo: {motor['nome']}. Mude os controles e o gráfico muda junto.",
            style={"color": "#94A3B8", "fontSize": "0.85rem"}))
    else:
        children.append(html.P("Biblioteca 'shap' não instalada: gráfico de força indisponível.",
                               style={"color": "#FBBF24"}))

    return html.Div(children)


def layout_visao_geral(data):
    total_estudantes = len(df_raw)
    estudantes_analisados = len(data)

    percentual_amostra = (
        estudantes_analisados / total_estudantes * 100
        if total_estudantes > 0
        else 0
    )

    gpa_medio = data["GPA"].mean()
    frequencia_media = data["class_attendance_percent"].mean()
    estudo_medio = data["study_hours_per_day"].mean()
    sono_medio = data["sleep_hours"].mean()
    estresse_medio = data["mental_stress_level"].mean()

    return html.Div([
        html.H1(
            "Visão Geral",
            style={
                "color": "#F8FAFC",
                "marginBottom": "8px"
            }
        ),
        metric_featured(
            label="Amostra analisada",
            value=f"{estudantes_analisados:,}".replace(",", ".") + " estudantes",
            description=(
                f"{br(percentual_amostra, 1)}% do conjunto de dados original"
            )
        ),
        dashboard_section(
            "Indicadores Gerais",
            "Resumo dos principais indicadores da amostra selecionada.",
            [
                html.Div(
                    [
                        metric("Desempenho acadêmico médio (GPA)", f"{br(gpa_medio, 2)}"),
                        metric("Frequência média", f"{br(frequencia_media, 1)}%"),
                        metric("Estudo diário", f"{br(estudo_medio, 1)} h"),
                        metric("Sono diário", f"{br(sono_medio, 1)} h"),
                        metric("Estresse médio", f"{br(estresse_medio, 1)}")
                    ],
                    style={
                        "display": "grid",
                        "gridTemplateColumns": "repeat(auto-fit, minmax(185px, 1fr))",
                        "gap": "14px"
                    }
                )
            ]
        ),
        dashboard_section(
            "Desempenho Acadêmico",
            "Distribuição dos indicadores de rendimento dos estudantes.",
            [
                html.Div(
                    [
                        graph(criar_grafico_distribuicao_gpa(data)),
                        graph(criar_grafico_distribuicao_notas(data))
                    ],
                    style=GRID_2
                )
            ]
        ),
        html.Details(
            [
                html.Summary(
                    "Características da Amostra",
                    style={
                        "cursor": "pointer",
                        "fontWeight": "700",
                        "fontSize": "1.1rem",
                        "marginBottom": "20px"
                    }
                ),
                html.Div(
                    [
                        graph(criar_grafico_genero(data)),
                        graph(criar_grafico_renda(data)),
                        graph(criar_grafico_trabalho(data)),
                        graph(criar_grafico_internet(data))
                    ],
                    style=GRID_2
                )
            ],
            style={
                **CARD,
                "marginBottom": "28px"
            }
        ),
        dashboard_section(
            "Comparações Complementares",
            "Exploração do desempenho acadêmico entre diferentes cursos.",
            [
                graph(criar_grafico_gpa_major(data))
            ]
        )
    ])


def layout_habitos_correlacoes(data):
    matriz_correlacao = calcular_matriz_correlacoes(df=data)

    heatmap = criar_heatmap_correlacao(
        matriz_correlacao,
        "Hábitos vs. Desempenho Acadêmico"
    )

    resultados_correlacao = calcular_correlacoes(df=data)

    tabela_correlacao = pd.DataFrame(
        resultados_correlacao["habito_desempenho"]
    )[
        [
            "variavel",
            "desempenho",
            "correlacao",
            "spearman",
            "valor_p",
            "valor_p_ajustado_fdr",
            "pares_validos"
        ]
    ].rename(columns={
        "variavel": "Hábito",
        "desempenho": "Desempenho",
        "correlacao": "Pearson (r)",
        "spearman": "Spearman (rho)",
        "valor_p": "p-valor",
        "valor_p_ajustado_fdr": "p-valor ajustado (FDR)",
        "pares_validos": "Pares válidos"
    }).round({
        "Pearson (r)": 3,
        "Spearman (rho)": 3,
        "p-valor": 4,
        "p-valor ajustado (FDR)": 4
    })

    tabela_correlacao["Hábito"] = tabela_correlacao["Hábito"].map(
        lambda valor: ROTULOS_VARIAVEIS.get(valor, valor)
    )

    tabela_correlacao["Desempenho"] = tabela_correlacao["Desempenho"].map(
        lambda valor: ROTULOS_VARIAVEIS.get(valor, valor)
    )

    return html.Div([
        html.H2(
            "Matriz de correlações e fatores críticos",
            style={
                "color": "#F8FAFC",
                "marginTop": "20px"
            }
        ),
        html.P(
            "A matriz mostra associações lineares (Pearson) entre "
            "hábitos e indicadores de desempenho. Associação não implica causalidade.",
            style={"color": "#c084fc"}
        ),
        graph(heatmap),
        html.H2("Exploração de correlações"),
        html.P("Selecione duas variáveis para explorar a relação entre elas."),
        html.Div(
            [
                html.Div(
                    [
                        html.Label("Variável do eixo X"),
                        dcc.Dropdown(
                            id="correlacao-x",
                            options=[
                                {"label": ROTULOS_VARIAVEIS.get(coluna, coluna), "value": coluna}
                                for coluna in HABIT_VARIABLES + PERFORMANCE_VARIABLES
                                if coluna in data.columns
                            ],
                            value="study_hours_per_day",
                            clearable=False,
                            style={
                                "color": "#1E293B",
                                "backgroundColor": "#FFFFFF"
                            }
                        ),
                    ],
                    style={"flex": "1"},
                ),
                html.Div(
                    [
                        html.Label("Variável do eixo Y"),
                        dcc.Dropdown(
                            id="correlacao-y",
                            options=[
                                {"label": ROTULOS_VARIAVEIS.get(coluna, coluna), "value": coluna}
                                for coluna in HABIT_VARIABLES + PERFORMANCE_VARIABLES
                                if coluna in data.columns
                            ],
                            value="GPA",
                            clearable=False,
                            style={
                                "color": "#1E293B",
                                "backgroundColor": "#FFFFFF"
                            }
                        ),
                    ],
                    style={"flex": "1"},
                ),
            ],
            style={
                "display": "flex",
                "gap": "20px",
                "marginBottom": "20px",
            },
        ),
        dcc.Graph(
            id="grafico-dispersao-correlacao",
            figure={},
        ),
        html.H3(
            "Correlações com os indicadores de desempenho",
            style={
                "color": "#F8FAFC",
                "marginTop": "20px"
            }
        ),
        html.P(
            "Spearman é apresentado como diagnóstico de robustez diante "
            "do efeito teto. Os valores-p da família hábito-desempenho "
            "foram ajustados pelo método Benjamini-Hochberg (FDR).",
            style={"color": "#94A3B8"}
        ),
        dash_table.DataTable(
            data=tabela_correlacao.to_dict("records"),
            columns=[
                {"name": coluna, "id": coluna}
                for coluna in tabela_correlacao.columns
            ],
            sort_action="native",
            page_size=12,
            style_table={"overflowX": "auto"},
            style_header={
                "backgroundColor": ASTRA_COLORS["border_subtle"],
                "color": ASTRA_COLORS["text_primary"],
                "fontWeight": "700"
            },
            style_cell={
                "backgroundColor": ASTRA_COLORS["card_dark"],
                "color": ASTRA_COLORS["text_primary"],
                "textAlign": "left",
                "padding": "8px"
            }
        )
    ])


def layout_perfis_estudantes(
    df_cluster,
    ordem_perfis,
    mapa_cores_perfis,
    silhueta_atual,
    k_clusters
):
    grafico_clusters = criar_grafico_amostra_clusters(
        df_cluster,
        ordem_perfis,
        mapa_cores_perfis
    )
    grafico_kde_gpa = criar_grafico_kde_gpa_perfis(
        df_cluster,
        ordem_perfis,
        mapa_cores_perfis
    )

    colunas_habitos = {
        "study_hours_per_day": ("Horas de Estudo", 0, 10),
        "sleep_hours": ("Horas de Sono", 0, 10),
        "mental_stress_level": ("Nível de Estresse", 0, 10),
        "class_attendance_percent": ("Frequência", 0, 100),
        "GPA": ("GPA (Proporcional)", 0, 4)
    }

    dados_perfil = []

    for cluster_id in sorted(df_cluster["cluster_id"].unique()):
        mascara_cluster = df_cluster["cluster_id"] == cluster_id
        dados_cluster = df_cluster.loc[mascara_cluster]

        perfil = dados_cluster["perfil_cluster"].iloc[0]

        for coluna, (nome_habito, min_val, max_val) in colunas_habitos.items():
            media_real = dados_cluster[coluna].mean()
            desvio_real = dados_cluster[coluna].std()

            media_normalizada = (
                (media_real - min_val) / (max_val - min_val)
            ) * 100

            media_normalizada = max(0, min(100, media_normalizada))
            desvio_normalizado = (desvio_real / (max_val - min_val)) * 100

            dados_perfil.append({
                "Hábito": nome_habito,
                "Média": round(media_normalizada, 1),
                "Desvio": round(desvio_normalizado, 1),
                "Média Real": round(media_real, 2),
                "Desvio Real": round(desvio_real, 2),
                "perfil_cluster": perfil,
                "cluster_id": cluster_id
            })

    df_perfil = pd.DataFrame(dados_perfil)

    def _fmt(valor):
        return f"{valor:.2f}".replace(".", ",")

    linhas_tabela = []
    for cluster_id in sorted(df_cluster["cluster_id"].unique()):
        linha_perfil = df_perfil[df_perfil["cluster_id"] == cluster_id]
        linha = {
            "Perfil": linha_perfil["perfil_cluster"].iloc[0],
            "Alunos": int((df_cluster["cluster_id"] == cluster_id).sum()),
        }
        for _, item in linha_perfil.iterrows():
            linha[item["Hábito"]] = f"{_fmt(item['Média Real'])} ± {_fmt(item['Desvio Real'])}"
        linhas_tabela.append(linha)
    tabela_media_desvio = pd.DataFrame(linhas_tabela)

    grafico_perfil =criar_grafico_perfil_clusters(
        df_perfil,
        ordem_perfis,
        mapa_cores_perfis
    )

    qualidade_silhueta = (
        "Boa separação"
        if silhueta_atual >= 0.35
        else "Separação moderada/fraca"
    )

    return html.Section([
        html.H2(
            f"Perfis de estudantes — Agrupamento K-Means (k = {k_clusters})",
            style={"marginTop": "30px"}
        ),
        html.P(
            "Segmentação dos estudantes com base em cinco hábitos padronizados "
            "(estudo, sono, estresse, frequência e redes sociais). O GPA não entra "
            "no agrupamento: é usado apenas para ordenar e nomear os perfis.",
            style={"color": "#94A3B8"}
        ),
        html.Div([
            metric(
                f"Coeficiente de silhueta (k={k_clusters})",
                f"{br(silhueta_atual, 3)}",
                qualidade_silhueta
            )
        ], style={
            "marginBottom": "20px",
            "maxWidth": "350px"
        }),
        html.P(
            "⚠️ Gráfico de dispersão com AMOSTRA: mostra só cerca de 300 alunos sorteados "
            "(proporcional ao tamanho de cada perfil, semente 42) em dois dos cinco hábitos, "
            "frequência e estresse, o par que mais separa os perfis. Com todos os pontos, os grupos "
            "viram uma mancha só. Médias, tabela e curvas de densidade usam todos os alunos filtrados.",
            style={"color": "#FBBF24", "fontSize": "0.9rem"}
        ),
        html.Div([
            graph(grafico_clusters),
            graph(grafico_kde_gpa)
        ], style=GRID_2),
        graph(grafico_perfil),
        html.H3(
            "Média ± desvio-padrão por perfil (unidades originais)",
            style={"color": "#F8FAFC", "marginTop": "24px"}
        ),
        html.P(
            "A média sozinha esconde a dispersão. O desvio-padrão mostra o quanto "
            "os alunos de um mesmo perfil variam: quando ele é grande em relação à "
            "diferença entre perfis, os grupos se sobrepõem.",
            style={"color": "#94A3B8"}
        ),
        dash_table.DataTable(
            data=tabela_media_desvio.to_dict("records"),
            columns=[{"name": col, "id": col} for col in tabela_media_desvio.columns],
            style_table={"overflowX": "auto", "marginBottom": "28px"},
            style_header={
                "backgroundColor": "#1E293B",
                "color": "#F8FAFC",
                "fontWeight": "bold"
            },
            style_cell={
                "backgroundColor": "#0F172A",
                "color": "#CBD5E1",
                "padding": "10px",
                "border": "1px solid #334155"
            }
        )
    ])

def layout_avaliacao_kmeans(df_metricas_k, k_escolhido=None):
    metricas_apresentacao = df_metricas_k.rename(columns={
        "k": "Quantidade de grupos (k)",
        "Silhouette Score": "Coeficiente de silhueta"
    })
    return html.Section([
        html.H2(
            "Avaliação do agrupamento — K-Means",
            style={"color": "#F8FAFC", "marginBottom": "10px"}
        ),
        html.P(
            "Comparação entre diferentes valores de K utilizando "
            "métricas de qualidade e compactação dos agrupamentos.",
            style={"color": "#94A3B8", "marginBottom": "16px"}
        ),

        graph(criar_grafico_cotovelo_silhueta(df_metricas_k, k_escolhido)),

        dash_table.DataTable(
            data=metricas_apresentacao.to_dict("records"),
            columns=[
                {"name": col, "id": col}
                for col in metricas_apresentacao.columns
            ],
            style_table={
                "overflowX": "auto",
                "marginBottom": "28px"
            },
            style_header={
                "backgroundColor": "#1E293B",
                "color": "#F8FAFC",
                "fontWeight": "bold"
            },
            style_cell={
                "backgroundColor": "#0F172A",
                "color": "#CBD5E1",
                "padding": "10px",
                "border": "1px solid #334155"
            }
        )
    ])


def layout_avaliacao_motor_preditivo():
    if not SKLEARN_DISPONIVEL:
        return html.Section([
            html.H2("Avaliação do Motor Preditivo"),
            html.P(
                "O pacote scikit-learn não está disponível.",
                style={"color": "#FBBF24"}
            )
        ])

    motor = obter_motor_preditivo()
    resultados = motor["resultados"].copy().round(3)

    X_test = motor["X_test"]
    y_test = motor["y_test"]

    y_pred_teste = motor["modelo"].predict(X_test)
    y_pred_teste = np.clip(y_pred_teste, 0.0, 4.0)

    fig_validacao = criar_grafico_real_vs_previsto(
        y_test,
        y_pred_teste
    )

    return html.Section([
        html.H2(
            "Avaliação do Motor Preditivo",
            style={"color": "#F8FAFC", "marginBottom": "10px"}
        ),
        html.P(
            "Comparação e validação dos modelos de regressão utilizados "
            "para estimar o desempenho acadêmico.",
            style={"color": "#94A3B8", "marginBottom": "20px"}
        ),
        html.Div([
            metric("Modelo Ativo", motor["nome"]),
            metric("Coef. de Determinação (R²)", f"{br(resultados.iloc[0]['R²'], 3)}"),
            metric("Erro médio (MAE)", f"{br(resultados.iloc[0]['MAE'], 3)}")
        ], style={**GRID_3, "marginBottom": "24px"}),
        html.H3(
            "Torneio de Modelos Preditivos",
            style={"color": "#F8FAFC", "marginBottom": "12px"}
        ),
        dash_table.DataTable(
            data=resultados.to_dict("records"),
            columns=[
                {"name": col, "id": col}
                for col in resultados.columns
            ],
            style_table={
                "overflowX": "auto",
                "marginBottom": "28px"
            },
            style_header={
                "backgroundColor": "#1E293B",
                "color": "#F8FAFC",
                "fontWeight": "bold"
            },
            style_cell={
                "backgroundColor": "#0F172A",
                "color": "#CBD5E1",
                "padding": "10px",
                "border": "1px solid #334155"
            }
        ),
        html.Details([
            html.Summary(
                "🔍 Por que comparamos estes três modelos?",
                style={
                    "cursor": "pointer",
                    "fontWeight": "600",
                    "color": "#38BDF8"
                }
            ),
            dcc.Markdown("""
O motor preditivo do ASTRA utiliza uma abordagem de **torneio de algoritmos**:

- **Regressão Ridge:** modelo linear com regularização.
- **Random Forest:** combina múltiplas árvores de decisão para capturar relações não lineares.
- **Gradient Boosting:** constrói árvores sequencialmente, buscando corrigir erros das etapas anteriores.
""", style={
                "color": "#CBD5E1",
                "marginTop": "10px",
                "fontSize": "0.9rem"
            })
        ], style={
            "marginBottom": "20px",
            "padding": "12px",
            "backgroundColor": "#1E293B",
            "borderRadius": "8px",
            "border": "1px solid #334155"
        }),
        graph(criar_grafico_comparacao_modelos(resultados)),
        html.H3(
            "Validação no Conjunto de Teste",
            style={
                "color": "#F8FAFC",
                "marginTop": "24px",
                "marginBottom": "12px"
            }
        ),
        html.P(
            "O gráfico compara os valores reais do GPA com as previsões "
            "do modelo no conjunto de teste. A linha tracejada representa "
            "a previsão ideal.",
            style={
                "color": "#CBD5E1",
                "fontSize": "0.9rem",
                "marginBottom": "16px"
            }
        ),
        graph(fig_validacao)
    ])


# -------------------------------------------------------------------------
# CALLBACK REATIVO DE EXPLORAÇÃO BIVARIADA (DISPERSÃO DE CORRELAÇÕES)
# -------------------------------------------------------------------------
# Recebe exatamente os 11 Inputs (2 seletores de eixo + 9 filtros globais da sidebar)
# e atualiza dinamicamente o diagrama de dispersão na aba "Hábitos e Correlações".
@app.callback(
    Output("grafico-dispersao-correlacao", "figure"),
    Input("correlacao-x", "value"),
    Input("correlacao-y", "value"),
    Input("cursos", "value"),
    Input("anos", "value"),
    Input("generos", "value"),
    Input("idade", "value"),
    Input("trabalho", "value"),
    Input("estresse", "value"),
    Input("frequencia", "value"),
    Input("rendas", "value"),
    Input("metodos", "value"),
)
def atualizar_grafico_dispersao(
    coluna_x,
    coluna_y,
    cursos,
    anos,
    generos,
    idade,
    trabalho,
    estresse,
    frequencia,
    rendas,
    metodos,
):
    data = filtered_data(
        cursos,
        anos,
        generos,
        idade,
        trabalho,
        estresse,
        frequencia,
        rendas,
        metodos,
    )

    if data.empty or coluna_x not in data.columns or coluna_y not in data.columns:
        return {}

    return criar_grafico_dispersao_correlacao(data, coluna_x, coluna_y)


# -------------------------------------------------------------------------
# CALLBACK REATIVO PRINCIPAL DE ROTEAMENTO E RENDERIZAÇÃO DAS 4 ABAS
# -------------------------------------------------------------------------
# Orquestra a atualização do container principal conforme a aba selecionada:
# 1. "tab-geral": indicadores descritivos globais e distribuições demográficas/GPA.
# 2. "tab-correlacoes": matriz de Pearson, dispersão interativa e tabela com ajuste FDR.
# 3. "tab-simulador": clusterização K-Means + PCA, torneio de modelos e simulador de GPA.
# 4. "tab-metodologia": documentação científica, perguntas de pesquisa e dicionário.
@app.callback(
    Output("dashboard-content", "children"),
    Input("main-tabs", "value"),
    Input("cursos", "value"),
    Input("anos", "value"),
    Input("generos", "value"),
    Input("idade", "value"),
    Input("trabalho", "value"),
    Input("estresse", "value"),
    Input("frequencia", "value"),
    Input("rendas", "value"),
    Input("metodos", "value"),
    Input("k-clusters", "value")
)
def renderizar_conteudo_abas(aba_ativa, cursos, anos, generos, idade, trabalho, estresse, frequencia, rendas, metodos, k_clusters):
    data = filtered_data(cursos, anos, generos, idade, trabalho, estresse, frequencia, rendas, metodos)

    if data.empty:
        return html.Div("⚠️ Nenhum registro encontrado para a combinação atual de filtros. Tente flexibilizar os parâmetros na barra lateral.", style={"color": "#FBBF24", "padding": "24px"})
    
    gpa_medio = data["GPA"].mean()
    frequencia_media = data["class_attendance_percent"].mean()
    estudo_medio = data["study_hours_per_day"].mean()
    sono_medio = data["sleep_hours"].mean()
    estresse_medio = data["mental_stress_level"].mean()
    adocao_ia = data["favorite_AI_tool"].fillna("None").ne("None").mean() * 100

    kpis_header = [
        html.P(f"Recorte ativo: {len(data):,} estudantes filtrados (de {len(df_raw):,} no total).".replace(",", "."),
                style={"color": "#c084fc", "marginBottom": "14px"}),
        html.Div([
            metric("Desempenho acadêmico médio (GPA, escala de 0 a 4)", f"{br(gpa_medio, 2)}", f"{br(gpa_medio - 3.0, 2, sinal=True)} em relação à referência 3,0"),
            metric("Frequência média", f"{br(frequencia_media, 1)}%"),
            metric("Estudo diário", f"{br(estudo_medio, 1)} h/dia"),
            metric("Sono diário", f"{br(sono_medio, 1)} h/noite"),
            metric("Estresse mental", f"{br(estresse_medio, 1)} / 10"),
            metric("Adoção de IA", f"{br(adocao_ia, 1)}%"),
        ], style={"display": "grid", "gridTemplateColumns": "repeat(6, minmax(0, 1fr))", "gap": "12px", "marginBottom": "24px"})
    ]

    if aba_ativa == "tab-simulador":
        df_cluster, medias_cluster, ordem_gpa, mapa_nomes, df_metricas_k, silhueta_atual = executar_kmeans(
            data.copy(),
            k_clusters
        )

        ordem_perfis = [
            mapa_nomes[cid]
            for cid in ordem_gpa
        ]

        cores_perfis = [
            ASTRA_COLORS["accent_emerald"],
            ASTRA_COLORS["accent_amber"],
            ASTRA_COLORS["accent_rose"],
            ASTRA_COLORS["accent_cyan"],
            ASTRA_COLORS["accent_indigo"]
        ]

        mapa_cores_perfis = dict(zip(ordem_perfis, cores_perfis))

        secao_perfis = layout_perfis_estudantes(
            df_cluster=df_cluster,
            ordem_perfis=ordem_perfis,
            mapa_cores_perfis=mapa_cores_perfis,
            silhueta_atual=silhueta_atual,
            k_clusters=k_clusters
        )

        return html.Div(
            kpis_header + [
                secao_perfis,
                html.Hr(style={"borderColor": "#334155", "margin": "40px 0"}),
                
                layout_avaliacao_kmeans(df_metricas_k, k_clusters),

                html.Hr(
                    style={
                        "borderColor": "#334155",
                        "margin": "40px 0"
                    }
                ),

                # Avaliação do motor preditivo
                layout_avaliacao_motor_preditivo(),
                html.Hr(style={"borderColor": "#334155", "margin": "40px 0"}),
                layout_simulador_desempenho()
            ]
        )

    if aba_ativa == "tab-avancado":
        return layout_analises_avancadas()

    if aba_ativa == "tab-metodologia":
        return html.Div([
            project_section(),
            methodology_section(),
            dictionary_section()
        ])

    if aba_ativa == "tab-correlacoes":
        return html.Div(
            kpis_header + [
                layout_habitos_correlacoes(data)
            ]
        )

    if aba_ativa == "tab-geral":
        return layout_visao_geral(data)

    return html.Div("Selecione uma aba válida.")


if __name__ == "__main__":
    app.run(debug=False, port=8050)