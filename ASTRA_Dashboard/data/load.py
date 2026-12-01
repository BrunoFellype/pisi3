from pathlib import Path

import pandas as pd

NOME_BASE = "global_university_students_performance_habits_10000"
PASTA_DADOS = Path(__file__).resolve().parent
PASTA_RAIZ_DADOS = PASTA_DADOS.parents[1] / "Data"


def get_Dataset():
    """Carrega a base em Parquet (formato colunar, ~7x menor que o CSV).

    Se o Parquet não existir, usa o CSV original da pasta Data/ como reserva.
    """
    for pasta in (PASTA_DADOS, PASTA_RAIZ_DADOS):
        caminho = pasta / f"{NOME_BASE}.parquet"
        if caminho.exists():
            return pd.read_parquet(caminho)
    for pasta in (PASTA_DADOS, PASTA_RAIZ_DADOS):
        caminho = pasta / f"{NOME_BASE}.csv"
        if caminho.exists():
            return pd.read_csv(caminho)
    raise FileNotFoundError("Base de dados não encontrada (Parquet ou CSV).")
