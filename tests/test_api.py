import pytest
from fastapi.testclient import TestClient

import app.main as api

cliente = TestClient(api.app)
MODELOS = ["conteudo", "colaborativo", "conhecimento", "hibrido"]


@pytest.fixture
def estado_isolado(monkeypatch):
    """Cópias dos dados em memória: o que o teste cadastrar some quando ele termina."""
    monkeypatch.setattr(api, "filmes", api.filmes.copy())
    monkeypatch.setattr(api, "avaliacoes", api.avaliacoes.copy())
    monkeypatch.setattr(api, "usuarios", api.usuarios.copy())
    monkeypatch.setattr(api, "vetores_filmes", api.vetores_filmes.copy())


def buscar_recomendacoes(id_usuario, modelo):
    resposta = cliente.get(f"/recomendacoes/{id_usuario}", params={"modelo": modelo})
    assert resposta.status_code == 200
    return resposta.json()["recomendacoes"]


def criar_usuario(**preferencias):
    resposta = cliente.post("/usuarios", json=preferencias)
    assert resposta.status_code == 201
    return resposta.json()["id_usuario"]


@pytest.mark.parametrize("modelo", MODELOS)
def test_recomendacoes(modelo):
    recomendacoes = buscar_recomendacoes(1, modelo)
    assert len(recomendacoes) == 10
    pontuacoes = [recomendacao["pontuacao"] for recomendacao in recomendacoes]
    assert pontuacoes == sorted(pontuacoes, reverse=True)
    recomendados = {recomendacao["id_filme"] for recomendacao in recomendacoes}
    vistos = set(api.avaliacoes.loc[api.avaliacoes["id_usuario"] == 1, "id_filme"])
    assert not recomendados & vistos  # nada que o usuário já avaliou


def test_colaborativo_preve_notas():
    recomendacoes = buscar_recomendacoes(1, "colaborativo")
    assert all(0.5 <= recomendacao["pontuacao"] <= 5 for recomendacao in recomendacoes)
    assert recomendacoes[0]["titulo"] == "Godfather, The"


@pytest.mark.parametrize("modelo", ["conhecimento", "hibrido"])
def test_preferencias_filtram_os_filmes(estado_isolado, modelo):
    preferencias = {"generos_favoritos": ["Sci-Fi"], "ano_minimo": 2010}
    assert cliente.put("/usuarios/1/preferencias", json=preferencias).status_code == 200

    recomendacoes = buscar_recomendacoes(1, modelo)
    assert len(recomendacoes) == 10
    assert all("Sci-Fi" in recomendacao["generos"] for recomendacao in recomendacoes)
    assert all(recomendacao["ano"] >= 2010 for recomendacao in recomendacoes)


def test_usuario_novo_recebe_recomendacoes(estado_isolado):
    id_usuario = criar_usuario(generos_favoritos=["Horror"])
    assert id_usuario == 611  # o MovieLens tem 610 usuários

    # Sem nenhuma avaliação, o conteúdo usa só os gêneros declarados (partida a frio)
    for recomendacao in buscar_recomendacoes(id_usuario, "conteudo"):
        assert "Horror" in recomendacao["generos"]
    for modelo in MODELOS:
        assert len(buscar_recomendacoes(id_usuario, modelo)) == 10


def test_avaliacao_atualiza_o_historico(estado_isolado):
    id_usuario = criar_usuario()
    id_filme = buscar_recomendacoes(id_usuario, "colaborativo")[0]["id_filme"]

    for nota in [3, 4.5]:  # avaliar de novo troca a nota, não duplica
        resposta = cliente.post(f"/usuarios/{id_usuario}/avaliacoes", json={"id_filme": id_filme, "nota": nota})
        assert resposta.status_code == 201
        assert resposta.json()["total_avaliacoes"] == 1

    ids_recomendados = {r["id_filme"] for r in buscar_recomendacoes(id_usuario, "colaborativo")}
    assert id_filme not in ids_recomendados  # filme avaliado sai das recomendações


def test_filme_novo_entra_no_modelo_de_conteudo(estado_isolado):
    generos = ["Film-Noir", "Musical", "Western"]  # combinação que nenhum filme do catálogo tem
    resposta = cliente.post("/filmes", json={"titulo": "Filme Novo", "ano": 2026, "generos": generos})
    assert resposta.status_code == 201
    id_filme = resposta.json()["id_filme"]

    id_usuario = criar_usuario(generos_favoritos=generos)
    primeira_recomendacao = buscar_recomendacoes(id_usuario, "conteudo")[0]
    assert primeira_recomendacao["id_filme"] == id_filme
    assert primeira_recomendacao["pontuacao"] == 1


def test_erros():
    assert cliente.get("/recomendacoes/999999").status_code == 404
    assert cliente.get("/recomendacoes/1", params={"modelo": "outro"}).status_code == 422
    assert cliente.put("/usuarios/999999/preferencias", json={}).status_code == 404
    assert cliente.post("/usuarios/1/avaliacoes", json={"id_filme": 999999, "nota": 4}).status_code == 404
    assert cliente.post("/usuarios/1/avaliacoes", json={"id_filme": 1, "nota": 6}).status_code == 422
    assert cliente.post("/filmes", json={"titulo": "Sem gênero", "ano": 2026, "generos": []}).status_code == 422


def test_metricas():
    corpo = cliente.get("/metricas").json()
    for modelo in MODELOS:
        assert 0 < corpo[modelo]["precisao_at_10"] <= 1
        assert 0 < corpo[modelo]["recall_at_10"] <= 1
    assert 0 < corpo["rmse_colaborativo"] < 1.5
