from datetime import datetime
from statistics import mean
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Sistema de Recomendação de Filmes")

# Os filmes já vêm do mais avaliado para o menos: nos empates, o mais popular é recomendado primeiro
filmes = pd.read_csv("data/filmes.csv").set_index("id_filme")
filmes["generos"] = filmes["generos"].str.split("|")
avaliacoes = pd.read_csv("data/avaliacoes.csv")

Modelo = Literal["conteudo", "colaborativo", "conhecimento", "hibrido"]
TAMANHO_LISTA = 10  # filmes recomendados por vez
NOTA_GOSTOU = 4  # a partir desta nota (de 0,5 a 5), o usuário gostou do filme
VIZINHOS = 50  # usuários mais parecidos usados pela filtragem colaborativa
MIN_AVALIACOES = 20  # regra do modelo de conhecimento: só filmes com pelo menos 20 avaliações


class Preferencias(BaseModel):
    generos_favoritos: list[str] = []
    ano_minimo: int | None = None


class NovoFilme(BaseModel):
    titulo: str
    ano: int
    generos: list[str] = Field(min_length=1)


class NovaAvaliacao(BaseModel):
    id_filme: int
    nota: float = Field(ge=0.5, le=5)


# Os usuários do MovieLens não declararam preferências: começam sem gêneros favoritos nem ano mínimo
usuarios = {int(id_usuario): Preferencias() for id_usuario in avaliacoes["id_usuario"].unique()}


# 1. Filtragem baseada em conteúdo: gêneros de que o usuário gosta x gêneros de cada filme
vetorizador = TfidfVectorizer(analyzer=lambda generos: generos)  # cada gênero é um termo
vetores_filmes = vetorizador.fit_transform(filmes["generos"])


def pontuar_conteudo(id_usuario: int, historico: pd.DataFrame) -> pd.Series:
    """Similaridade de cosseno (0 a 1) entre o perfil do usuário e os gêneros de cada filme.
    O perfil junta os gêneros favoritos e os gêneros dos filmes a que ele deu nota 4 ou mais."""
    do_usuario = historico[historico["id_usuario"] == id_usuario]
    filmes_que_gostou = do_usuario.loc[do_usuario["nota"] >= NOTA_GOSTOU, "id_filme"]
    perfil = usuarios[id_usuario].generos_favoritos + filmes.loc[filmes_que_gostou, "generos"].explode().tolist()
    similaridades = cosine_similarity(vetorizador.transform([perfil]), vetores_filmes)[0]
    return pd.Series(similaridades, index=filmes.index)


# 2. Filtragem colaborativa: notas dos usuários que gostaram dos mesmos filmes
def prever_notas(id_usuario: int, historico: pd.DataFrame) -> pd.Series:
    """Nota prevista (0,5 a 5) para cada filme: a média das notas dos 50 usuários que mais gostaram
    dos mesmos filmes que ele. Filme que nenhum deles avaliou recebe a média geral."""
    gostaram = historico[historico["nota"] >= NOTA_GOSTOU]
    filmes_que_gostou = gostaram.loc[gostaram["id_usuario"] == id_usuario, "id_filme"]
    outros = gostaram[gostaram["id_filme"].isin(filmes_que_gostou) & (gostaram["id_usuario"] != id_usuario)]
    vizinhos = outros["id_usuario"].value_counts().head(VIZINHOS).index
    notas = historico[historico["id_usuario"].isin(vizinhos)].groupby("id_filme")["nota"]

    # Média suavizada: soma 5 notas iguais à média geral, para um filme com uma só nota 5 não liderar
    media_geral = historico["nota"].mean()
    previsao = (notas.sum() + 5 * media_geral) / (notas.count() + 5)
    return previsao.reindex(filmes.index, fill_value=media_geral)


# 3. Modelo baseado em conhecimento: regras sobre as preferências declaradas pelo usuário
def pontuar_conhecimento(id_usuario: int, historico: pd.DataFrame) -> pd.Series:
    """Nota média (0 a 1) dos filmes que passam nas regras: pelo menos 20 avaliações, algum dos
    gêneros favoritos e do ano mínimo em diante (as duas últimas só se o usuário declarou)."""
    preferencias = usuarios[id_usuario]
    notas = historico.groupby("id_filme")["nota"].agg(["mean", "count"]).reindex(filmes.index)
    liberado = notas["count"] >= MIN_AVALIACOES
    if preferencias.generos_favoritos:
        tem_favorito = filmes["generos"].map(lambda generos: bool(set(generos) & set(preferencias.generos_favoritos)))
        liberado &= tem_favorito
    if preferencias.ano_minimo:
        liberado &= filmes["ano"] >= preferencias.ano_minimo
    return notas.loc[liberado, "mean"] / 5


# 4. Híbrido: média ponderada dos três modelos, só nos filmes liberados pelas regras
def pontuar_hibrido(id_usuario: int, historico: pd.DataFrame) -> pd.Series:
    conhecimento = pontuar_conhecimento(id_usuario, historico)
    conteudo = pontuar_conteudo(id_usuario, historico)[conhecimento.index]
    colaborativo = prever_notas(id_usuario, historico)[conhecimento.index] / 5  # de 0 a 1
    return 0.4 * conteudo + 0.3 * colaborativo + 0.3 * conhecimento


MODELOS = {
    "conteudo": pontuar_conteudo,
    "colaborativo": prever_notas,
    "conhecimento": pontuar_conhecimento,
    "hibrido": pontuar_hibrido,
}


def recomendar(modelo: Modelo, id_usuario: int, historico: pd.DataFrame) -> pd.DataFrame:
    """Os filmes mais bem pontuados que o usuário ainda não avaliou."""
    pontuacoes = MODELOS[modelo](id_usuario, historico)
    vistos = historico.loc[historico["id_usuario"] == id_usuario, "id_filme"]
    ranking = pontuacoes.drop(vistos, errors="ignore").sort_values(ascending=False, kind="stable")
    ranking = ranking.head(TAMANHO_LISTA)
    return filmes.loc[ranking.index].assign(pontuacao=ranking.round(3))


def verificar_usuario(id_usuario: int):
    if id_usuario not in usuarios:
        raise HTTPException(status_code=404, detail=f"Usuário {id_usuario} não encontrado")


@app.get("/recomendacoes/{id_usuario}")
def recomendacoes(id_usuario: int, modelo: Modelo = "hibrido"):
    """Recomenda 10 filmes ao usuário com o modelo escolhido (o híbrido é o padrão)."""
    verificar_usuario(id_usuario)
    recomendados = recomendar(modelo, id_usuario, avaliacoes)
    return {
        "id_usuario": id_usuario,
        "preferencias": usuarios[id_usuario],
        "modelo": modelo,
        "recomendacoes": recomendados.reset_index().to_dict(orient="records"),
    }


@app.post("/usuarios", status_code=201)
def criar_usuario(preferencias: Preferencias):
    """Cadastra um usuário novo, com gêneros favoritos e ano mínimo opcionais."""
    id_usuario = max(usuarios) + 1
    usuarios[id_usuario] = preferencias
    return {"id_usuario": id_usuario, "preferencias": preferencias}


@app.put("/usuarios/{id_usuario}/preferencias")
def atualizar_preferencias(id_usuario: int, preferencias: Preferencias):
    """Substitui os gêneros favoritos e o ano mínimo do usuário."""
    verificar_usuario(id_usuario)
    usuarios[id_usuario] = preferencias
    return {"id_usuario": id_usuario, "preferencias": preferencias}


@app.post("/usuarios/{id_usuario}/avaliacoes", status_code=201)
def avaliar_filme(id_usuario: int, avaliacao: NovaAvaliacao):
    """Registra a nota do usuário para um filme (se ele já tinha avaliado, a nota é trocada)."""
    global avaliacoes
    verificar_usuario(id_usuario)
    if avaliacao.id_filme not in filmes.index:
        raise HTTPException(status_code=404, detail=f"Filme {avaliacao.id_filme} não encontrado")
    mesmo_filme = (avaliacoes["id_usuario"] == id_usuario) & (avaliacoes["id_filme"] == avaliacao.id_filme)
    data = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    nova = pd.DataFrame([{"id_usuario": id_usuario, **avaliacao.model_dump(), "data": data}])
    avaliacoes = pd.concat([avaliacoes[~mesmo_filme], nova], ignore_index=True)
    return {"id_usuario": id_usuario, "total_avaliacoes": int((avaliacoes["id_usuario"] == id_usuario).sum())}


@app.post("/filmes", status_code=201)
def criar_filme(filme: NovoFilme):
    """Cadastra um filme novo. Ele já entra no modelo de conteúdo, que só depende dos gêneros."""
    global filmes, vetores_filmes
    id_filme = int(filmes.index.max()) + 1
    filmes.loc[id_filme] = filme.model_dump()
    vetores_filmes = vetorizador.fit_transform(filmes["generos"])
    return {"id_filme": id_filme, **filme.model_dump()}


@app.get("/metricas")
def metricas():
    """Avaliação offline: para cada usuário, as 80% avaliações mais antigas são o treino e as 20%
    mais recentes, o teste. Acerto = recomendar um filme que ele avaliou com nota 4 ou mais no
    teste (100 usuários sorteados). O RMSE compara as notas previstas pelo colaborativo com as reais."""
    posicao = avaliacoes.groupby("id_usuario")["data"].rank(method="first", pct=True)
    treino, teste = avaliacoes[posicao <= 0.8], avaliacoes[posicao > 0.8]
    gostou_no_teste = teste[teste["nota"] >= NOTA_GOSTOU].groupby("id_usuario")["id_filme"].agg(set)
    amostra = gostou_no_teste.sample(n=100, random_state=42)

    resultado = {}
    for modelo in MODELOS:
        acertos = [len(set(recomendar(modelo, id_usuario, treino).index) & gostou) for id_usuario, gostou in amostra.items()]
        resultado[modelo] = {
            "precisao_at_10": round(mean(a / TAMANHO_LISTA for a in acertos), 4),
            "recall_at_10": round(mean(a / len(gostou) for a, gostou in zip(acertos, amostra)), 4),
        }

    notas_reais = teste[teste["id_usuario"].isin(amostra.index)]
    notas_previstas = pd.concat(
        notas["id_filme"].map(prever_notas(id_usuario, treino)) for id_usuario, notas in notas_reais.groupby("id_usuario")
    )
    resultado["rmse_colaborativo"] = round(((notas_reais["nota"] - notas_previstas) ** 2).mean() ** 0.5, 4)
    return resultado
