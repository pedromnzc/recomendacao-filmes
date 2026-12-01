import io
import zipfile

import httpx
import pandas as pd

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

# Baixa o zip do MovieLens (cerca de 1 MB) e lê só os filmes e as avaliações, sem salvar o zip
resposta = httpx.get(URL, timeout=60)
resposta.raise_for_status()
arquivo_zip = zipfile.ZipFile(io.BytesIO(resposta.content))
movies = pd.read_csv(arquivo_zip.open("ml-latest-small/movies.csv"))
ratings = pd.read_csv(arquivo_zip.open("ml-latest-small/ratings.csv"))

filmes = movies.rename(columns={"movieId": "id_filme", "title": "titulo", "genres": "generos"})
avaliacoes = ratings.rename(
    columns={"userId": "id_usuario", "movieId": "id_filme", "rating": "nota", "timestamp": "data"}
)

# O ano vem no fim do título, ex.: "Toy Story (1995)". Separamos em uma coluna própria.
filmes["ano"] = filmes["titulo"].str.extract(r"\((\d{4})\)\s*$")[0]
filmes["titulo"] = filmes["titulo"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()

# Os gêneros já vêm separados por "|" (ex.: "Adventure|Animation|Children"); a API os separa em
# lista. Ficam de fora os filmes sem ano no título e os sem gênero ("(no genres listed)").
filmes = filmes[filmes["ano"].notna() & (filmes["generos"] != "(no genres listed)")].copy()
filmes["ano"] = filmes["ano"].astype(int)

# Alguns filmes aparecem duas vezes no catálogo (mesmo título e ano, ids diferentes).
# Ficamos com o primeiro id e passamos as avaliações do id repetido para ele.
duplicados = filmes.duplicated(subset=["titulo", "ano"], keep=False)
id_principal = filmes[duplicados].groupby(["titulo", "ano"])["id_filme"].transform("min")
avaliacoes["id_filme"] = avaliacoes["id_filme"].replace(
    dict(zip(filmes.loc[duplicados, "id_filme"], id_principal))
)
filmes = filmes.drop_duplicates(subset=["titulo", "ano"], keep="first")

# Só as avaliações de filmes que ficaram no catálogo. Com a junção dos repetidos, um usuário pode
# ter avaliado o mesmo filme duas vezes: fica a avaliação mais recente.
avaliacoes = avaliacoes[avaliacoes["id_filme"].isin(filmes["id_filme"])]
avaliacoes = avaliacoes.sort_values("data").drop_duplicates(
    subset=["id_usuario", "id_filme"], keep="last"
)

# O timestamp (segundos desde 1970) vira data e hora legíveis, usadas na divisão treino/teste
avaliacoes["data"] = pd.to_datetime(avaliacoes["data"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")

# Filmes do mais avaliado para o menos: nos empates de pontuação, a API recomenda o mais popular
total_avaliacoes = filmes["id_filme"].map(avaliacoes["id_filme"].value_counts()).fillna(0)
filmes = filmes.iloc[(-total_avaliacoes).argsort(kind="stable")]

filmes[["id_filme", "titulo", "ano", "generos"]].to_csv("data/filmes.csv", index=False)
avaliacoes.sort_values(["id_usuario", "data"]).to_csv("data/avaliacoes.csv", index=False)
print(f"Filmes: {len(movies):,} lidos | {len(filmes):,} mantidos")
print(f"Avaliações: {len(ratings):,} lidas | {len(avaliacoes):,} mantidas")
