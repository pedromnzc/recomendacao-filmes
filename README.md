# Sistema de Recomendação de Filmes

API em FastAPI que recomenda filmes do [MovieLens](https://grouplens.org/datasets/movielens/) (versão `ml-latest-small`), conforme o enunciado em `Desenvolvimento de um Sistema de Recomendação.pdf`. Ela combina três modelos de recomendação, permite cadastrar usuários e filmes e atualizar as preferências.

| Endpoint | Método | O que faz |
|----------|--------|-----------|
| `/recomendacoes/{id_usuario}?modelo=hibrido` | GET | 10 filmes para o usuário. `modelo`: `conteudo`, `colaborativo`, `conhecimento` ou `hibrido` (padrão) |
| `/usuarios` | POST | Cadastra um usuário novo, com gêneros favoritos e ano mínimo opcionais |
| `/usuarios/{id_usuario}/preferencias` | PUT | Atualiza os gêneros favoritos e o ano mínimo |
| `/usuarios/{id_usuario}/avaliacoes` | POST | Registra a nota (0,5 a 5) do usuário para um filme |
| `/filmes` | POST | Cadastra um filme novo (título, ano e gêneros) |
| `/metricas` | GET | Precisão@10, Recall@10 e RMSE de cada modelo |

## Como rodar

Todos os comandos são executados **na raiz do projeto**, porque os CSVs são lidos por caminho relativo.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
uvicorn app.main:app --reload
```

- Swagger (documentação interativa): http://127.0.0.1:8000/docs
- Testes automatizados: `pytest -q`

Os dados que a API usa já vêm no repositório, então não é preciso rodar o `app/data.py` (veja [Dados](#dados)).

### Rodando com Docker

Com o Docker Desktop aberto, na raiz do projeto:

```bash
docker compose up --build
```

1. O serviço `tests` instala as dependências e roda o `pytest -v`.
2. Se todos os testes passarem, o serviço `api` sobe a API em http://127.0.0.1:8000/docs. Se algum falhar, a API não sobe.

Para parar: `Ctrl+C` e depois `docker compose down`.

## Dados

O `app/data.py` baixa o zip do MovieLens direto de https://files.grouplens.org/datasets/movielens/ml-latest-small.zip, lê só o `movies.csv` e o `ratings.csv` e salva:

| Arquivo | Conteúdo |
|---------|----------|
| `data/filmes.csv` | 9.699 filmes: título, ano e gêneros, do mais avaliado para o menos |
| `data/avaliacoes.csv` | 100.777 avaliações de 610 usuários: nota (0,5 a 5) e data, de 1996 a 2018 |

Tratamentos feitos no `app/data.py`:
- **Ano:** vem no fim do título (`Toy Story (1995)`). Vira a coluna `ano` e sai do título.
- **Gêneros:** já vêm separados por `|`, o separador padrão do MovieLens (`Adventure|Animation|Children`). A API separa cada filme em uma lista de gêneros.
- **Filmes removidos:** os sem ano no título e os sem gênero (`(no genres listed)`), junto com as avaliações deles.
- **Filmes repetidos:** 5 filmes aparecem duas vezes (mesmo título e ano, ids diferentes). Fica o primeiro id, e as avaliações do id repetido passam para ele.
- **Ordem:** os filmes ficam do mais avaliado para o menos. Assim, quando dois filmes empatam na pontuação, a API recomenda o mais popular.
- **Data:** o timestamp (segundos desde 1970) vira data e hora legíveis, usadas para separar treino e teste.

Para baixar e tratar os dados de novo: `python app/data.py`.

Os 610 usuários do MovieLens não têm cadastro, só avaliações. Por isso eles começam **sem preferências declaradas**; elas são preenchidas por `POST /usuarios` e `PUT /usuarios/{id}/preferencias`.

---

## Modelos

Os quatro modelos ficam em `app/main.py`, nos blocos numerados de 1 a 4. Todos recomendam só filmes que o usuário ainda não avaliou.

### 1. Filtragem baseada em conteúdo

O perfil do usuário junta os gêneros favoritos declarados e os gêneros dos filmes a que ele deu nota 4 ou mais. O perfil e os gêneros de cada filme viram vetores TF-IDF (cada gênero é um termo). A pontuação é a similaridade de cosseno entre eles, de 0 a 1.

### 2. Filtragem colaborativa

- **Vizinhos:** os 50 usuários que mais gostaram (nota 4 ou mais) dos mesmos filmes que o usuário.
- **Nota prevista:** a média das notas que os vizinhos deram ao filme, **suavizada**: somamos 5 notas iguais à média geral (3,5), para um filme com uma só nota 5 não ir para o topo. Se nenhum vizinho avaliou o filme, a previsão é a média geral.

### 3. Modelo baseado em conhecimento

Regras sobre as preferências declaradas pelo usuário:
- **Filme conhecido:** só entram filmes com pelo menos 20 avaliações.
- **Gêneros favoritos:** se o usuário declarou algum, o filme precisa ter pelo menos um deles.
- **Ano mínimo:** se o usuário declarou um, o filme precisa ser desse ano em diante.

Os filmes liberados são ordenados pela nota média, dividida por 5.

### 4. Híbrido

```
pontuação = 0,4 × conteúdo + 0,3 × colaborativo + 0,3 × conhecimento
```

As três partes vão de 0 a 1 (a nota prevista pelo colaborativo é dividida por 5). Só entram os filmes liberados pelas regras do modelo de conhecimento.

### Exemplo

Cadastrando um usuário que gosta de ficção científica e ação, de 2000 em diante:

```bash
curl -X POST "http://127.0.0.1:8000/usuarios" \
     -H "Content-Type: application/json" \
     -d '{"generos_favoritos": ["Sci-Fi", "Action"], "ano_minimo": 2000}'
```

```json
{"id_usuario": 611, "preferencias": {"generos_favoritos": ["Sci-Fi", "Action"], "ano_minimo": 2000}}
```

```bash
curl "http://127.0.0.1:8000/recomendacoes/611"
```

```json
{
  "id_usuario": 611,
  "preferencias": {"generos_favoritos": ["Sci-Fi", "Action"], "ano_minimo": 2000},
  "modelo": "hibrido",
  "recomendacoes": [
    {"id_filme": 168252, "titulo": "Logan", "ano": 2017, "generos": ["Action", "Sci-Fi"], "pontuacao": 0.867},
    {"id_filme": 60040, "titulo": "Incredible Hulk, The", "ano": 2008, "generos": ["Action", "Sci-Fi"], "pontuacao": 0.8}
  ]
}
```

A resposta traz os 10 filmes; o exemplo mostra só os 2 primeiros. Abaixo, os 5 primeiros de cada modelo, com a pontuação:

| # | Conteúdo | Colaborativo | Conhecimento | Híbrido |
|---|----------|--------------|--------------|---------|
| 1 | Terminator 2 (1,0) | Forrest Gump (3,502) | Logan (0,856) | Logan (0,867) |
| 2 | Starship Troopers (1,0) | Shawshank Redemption, The (3,502) | Dark Knight, The (0,848) | Incredible Hulk, The (0,8) |
| 3 | Superman II (1,0) | Pulp Fiction (3,502) | Boondock Saints, The (0,844) | Snowpiercer (0,784) |
| 4 | Incredible Hulk, The (1,0) | Silence of the Lambs, The (3,502) | Eternal Sunshine of the Spotless Mind (0,832) | Equilibrium (0,782) |
| 5 | Running Man, The (1,0) | Matrix, The (3,502) | City of God (0,829) | Guardians of the Galaxy (0,778) |

O usuário novo mostra a **partida a frio** de cada modelo:
- **Conteúdo:** usa só os gêneros declarados. Todos os filmes "Action|Sci-Fi" empatam em 1,0 e ganham os mais avaliados. O ano mínimo não é regra deste modelo, por isso aparecem filmes antigos.
- **Colaborativo:** sem avaliações não há vizinhos, então todos os filmes recebem a média geral (3,502) e a lista vira a dos filmes mais avaliados.
- **Conhecimento:** aplica as regras (Sci-Fi ou Action, de 2000 em diante) e ordena pela nota média.
- **Híbrido:** fica com os filmes das regras que mais combinam com os gêneros favoritos.

### Cadastros e preferências

```bash
# Atualiza as preferências (substitui as anteriores)
curl -X PUT "http://127.0.0.1:8000/usuarios/611/preferencias" \
     -H "Content-Type: application/json" \
     -d '{"generos_favoritos": ["Animation"]}'

# Registra uma avaliação (avaliar o mesmo filme de novo troca a nota)
curl -X POST "http://127.0.0.1:8000/usuarios/611/avaliacoes" \
     -H "Content-Type: application/json" \
     -d '{"id_filme": 1, "nota": 5}'

# Cadastra um filme
curl -X POST "http://127.0.0.1:8000/filmes" \
     -H "Content-Type: application/json" \
     -d '{"titulo": "Duna: Parte Dois", "ano": 2024, "generos": ["Sci-Fi", "Adventure"]}'
```

- **Preferências:** mudam o perfil do modelo de conteúdo e as regras do modelo de conhecimento.
- **Avaliações:** mudam o perfil do conteúdo e os vizinhos do colaborativo, e tiram o filme avaliado das recomendações.
- **Filme novo:** entra na hora no modelo de conteúdo, que só depende dos gêneros. Ele só aparece no conhecimento e no híbrido depois de receber 20 avaliações.

Os cadastros ficam em memória e somem quando a API reinicia.

Erros: `404` se o usuário ou o filme não existe; `422` se o modelo não existe, se a nota está fora de 0,5 a 5 ou se o filme novo não tem gênero.

## Métricas

`GET /metricas` (cerca de 3 s):
- **Divisão temporal por usuário:** para cada usuário, as 80% avaliações mais antigas são o treino e as 20% mais recentes são o teste. Os modelos são testados em 100 usuários sorteados.
- **Acerto:** recomendar um filme que o usuário avaliou com nota 4 ou mais no teste.
- **RMSE:** compara as notas previstas pela filtragem colaborativa com as notas reais do teste.

---

## Relatório

### Arquitetura

```
files.grouplens.org (ml-latest-small.zip) ──► app/data.py ──► data/filmes.csv
                                                         └──► data/avaliacoes.csv
                                                                     │
                                                                     ▼
                                                           app/main.py (FastAPI)
              ┌──────────────────┬──────────────────┬────────────────┼──────────────┐
          Conteúdo          Colaborativo       Conhecimento     Cadastros       Métricas
      (TF-IDF gêneros)   (vizinhos + notas)      (regras)
              └──────────────────┴──► Híbrido ◄─┘
```

O `app/main.py` está nesta ordem:
1. Leitura dos dados, constantes e modelos de entrada (Pydantic).
2. Os três modelos e o híbrido.
3. A função `recomendar`, que ordena as pontuações e tira o que o usuário já avaliou.
4. Os endpoints.

Os testes ficam em `tests/test_api.py`. Os que cadastram usuários, filmes ou avaliações usam a fixture `estado_isolado`, que trabalha numa cópia dos dados para um teste não interferir no outro.

### Métricas comparativas

Resultado de `GET /metricas` (listas de 10 filmes, 100 usuários):

| Modelo | Precisão@10 | Recall@10 |
|--------|------------:|----------:|
| Conteúdo | 0,013 | 0,008 |
| Colaborativo | 0,068 | 0,041 |
| Conhecimento | 0,021 | 0,014 |
| Híbrido | 0,041 | 0,021 |
| *Lista aleatória (referência)* | *0,002* | |

- **RMSE da filtragem colaborativa:** **0,916**. Prever sempre a média geral erraria 1,065.

**Análise:**
- O MovieLens tem preferências reais, e todos os modelos acertam mais que uma lista aleatória. Os números absolutos são baixos porque o acerto só conta se o usuário avaliou o filme no teste, entre quase 10.000 filmes.
- O **colaborativo** é o melhor: os vizinhos capturam o gosto do usuário além do gênero. Também erra 14% menos as notas que prever sempre a média.
- O **híbrido** fica em segundo: as regras e o colaborativo compensam a parte de conteúdo.
- O **conhecimento**, sem preferências declaradas, vira "os de maior nota média" e tende a recomendar clássicos antigos, que pouca gente assiste.
- O **conteúdo** é o mais fraco: só 19 gêneros não bastam para separar um filme bom de um ruim com os mesmos gêneros.

### Pontos fortes e fracos

| Modelo | Pontos fortes | Pontos fracos |
|--------|---------------|---------------|
| Conteúdo | Funciona para usuário novo (gêneros declarados) e para filme novo (sem avaliações). Fácil de explicar. | Só conhece os gêneros: muitos empates e listas parecidas. Não distingue filme bom de ruim. |
| Colaborativo | Melhor acerto e menor erro de nota. Descobre filmes fora dos gêneros de costume. | Não funciona sem histórico (vira "os mais avaliados"). Ignora as preferências declaradas. |
| Conhecimento | Respeita as preferências declaradas. Regras fáceis de conferir e ajustar. | Sem preferências, todos recebem a mesma lista. Filme novo só entra com 20 avaliações. |
| Híbrido | Junta preferências, gêneros e comportamento. Nunca desrespeita as regras. | Pesos escolhidos à mão. Mais lento, porque roda os três modelos. |

### Sugestões de melhorias

1. Aprender os pesos do híbrido com os dados (ex.: mais peso ao colaborativo para quem tem muitas avaliações e mais ao conteúdo para quem é novo).
2. Enriquecer o conteúdo com as tags do MovieLens (`tags.csv`) ou com sinopses.
3. No colaborativo, pesar os vizinhos pela semelhança ou usar fatoração de matrizes (SVD).
4. Guardar usuários, filmes e avaliações em um banco de dados (ex.: PostgreSQL no `docker-compose.yml`), para não perder os cadastros ao reiniciar.
