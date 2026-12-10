# Chatbot RAG da Loja Nexa

> **Demo online:** [https://desafio-santander-fwfd3teanwq7mltdykgmq4.streamlit.app/](https://desafio-santander-fwfd3teanwq7mltdykgmq4.streamlit.app/)
>
> A demo usa a cota gratuita da API Gemini, então tem limites: cada visita aceita algumas perguntas e há um teto de perguntas por minuto e por dia somando todos os visitantes. Se aparecer um aviso de limite, espere um minuto ou volte no dia seguinte.

Projeto introdutório de **Retrieval-Augmented Generation (RAG)** em Python. O chatbot responde perguntas sobre uma loja fictícia usando uma base de conhecimento em texto. O LlamaIndex organiza a leitura e a recuperação dos documentos, o ChromaDB persiste os trechos pesquisáveis e a API Gemini gera a resposta.

O projeto foi inspirado na [Aceleração Santander — RAG com ChromaDB, LlamaIndex e Python](https://www.dio.me/acceleration/santander-rag-com-chromadb-llamaindex-e-python), da DIO. Esta implementação é independente e foi mantida pequena para fins de estudo.

## Funcionalidades

- Indexa arquivos `.txt` e `.md` colocados em `data/`.
- Salva os trechos e embeddings no ChromaDB local, para reutilizá-los em consultas futuras.
- Recebe perguntas pelo terminal ou por uma interface de chat no navegador (Streamlit) e mostra a resposta junto ao nome do arquivo recuperado.
- Inclui uma base fictícia da Loja Nexa com catálogo, atendimento, pagamentos, entregas, trocas, garantia e pedidos demonstrativos.

```text
Documentos em data/ → LlamaIndex → embeddings Gemini → ChromaDB em storage/
Pergunta → busca no ChromaDB → trechos relevantes → Gemini → resposta + fonte
```

## Tecnologias

| Tecnologia | Papel no projeto |
| --- | --- |
| Python | Executa os comandos de indexação e consulta. |
| LlamaIndex | Lê os documentos, cria o índice e monta a consulta RAG. |
| ChromaDB | Armazena localmente os trechos e embeddings. |
| Gemini | Cria embeddings com `gemini-embedding-001` e respostas com `gemini-2.5-flash`. |
| Streamlit | Interface de chat no navegador (`app.py`), usada na demo online. |

## Pré-requisitos

- Python 3.12, versão usada no desenvolvimento.
- Uma [chave da API Gemini](https://ai.google.dev/gemini-api/docs/api-key) com acesso aos modelos acima. O uso da API pode gerar cobrança conforme a conta e o volume de chamadas.

## Instalação

Clone o repositório, entre na pasta que contém `main.py` e crie um ambiente virtual.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS ou Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Abra o arquivo `.env` e substitua `sua_chave_aqui` pela sua chave Gemini:

```dotenv
GEMINI_API_KEY=sua_chave_aqui
```

O `.env` contém um segredo e está ignorado pelo Git. Não coloque a chave no código, em capturas de tela ou em commits. O diretório `storage/` e o ambiente `.venv/` também não entram no repositório.

Se o Cursor ou VS Code marcar os imports como ausentes, use **Python: Select Interpreter** e escolha o Python de `.venv/`.

## Como usar

Na raiz do projeto, execute primeiro a indexação:

```powershell
python main.py indexar
```

Depois, faça uma pergunta:

```powershell
python main.py perguntar "O mouse M200 tem Bluetooth?"
```

Você também pode perguntar sobre frete, descontos, horários de atendimento e os pedidos demonstrativos. O programa exibe os nomes dos arquivos usados como fonte. No macOS ou Linux, substitua `python` por `python3` caso seja esse o comando disponível.

### Interface no navegador

```powershell
streamlit run app.py
```

O navegador abre em `http://localhost:8501`. Se a base ainda não tiver sido indexada, o app indexa a pasta `data/` sozinho na primeira vez. Cada pergunta é respondida de forma independente, com as fontes logo abaixo da resposta.

Se você indexou a base com uma versão antiga do ChromaDB e aparecer erro ao abrir a coleção, apague a pasta `storage/` e rode `python main.py indexar` de novo.

Para mudar a base, adicione, edite ou remova arquivos `.txt` e `.md` em `data/` e execute `indexar` novamente. Esse comando **recria a coleção** do ChromaDB com o conteúdo atual da pasta. O comando `perguntar` usa os vetores já salvos e não reindexa os documentos a cada pergunta.

## Deploy público

O app não precisa de banco externo: o ChromaDB roda dentro do próprio app. Como `storage/` não vai para o Git, o servidor gera os embeddings da pasta `data/` uma vez, no primeiro acesso (leva alguns segundos), e reaproveita o índice enquanto estiver de pé.

### Opção 1: Streamlit Community Cloud (grátis, recomendado)

1. Deixe o repositório público no GitHub (ou dê acesso ao Streamlit ao repositório privado).
2. Em [share.streamlit.io](https://share.streamlit.io), clique em **Create app** e escolha este repositório, a branch `main` e o arquivo `app.py`.
3. Em **Advanced settings**, escolha Python 3.12 e cole em **Secrets**:

   ```toml
   GEMINI_API_KEY = "sua_chave_aqui"
   ```

4. Clique em **Deploy** e troque o link no topo deste README pelo endereço gerado.

Apps sem acesso por alguns dias entram em modo de espera; o primeiro visitante clica em um botão para acordá-lo.

### Opção 2: VPS com Docker

```bash
docker build -t loja-nexa .
docker run -d --name loja-nexa --restart unless-stopped \
  -p 8501:8501 -e GEMINI_API_KEY=sua_chave_aqui loja-nexa
```

O app fica em `http://IP_DA_VPS:8501`. Para usar um domínio com HTTPS, coloque um proxy reverso na frente (por exemplo Caddy: `seu-dominio.com { reverse_proxy localhost:8501 }`).

### Proteções para uso público

Todos os limites podem ser trocados por variável de ambiente ou em *secrets* (veja `.streamlit/secrets.toml.example`).

| Proteção | Padrão | Variável |
| --- | --- | --- |
| Perguntas por visita (aba do navegador) | 5 | `MAX_PERGUNTAS_SESSAO` |
| Perguntas por minuto, somando todos os visitantes | 3 | `MAX_PERGUNTAS_MINUTO` |
| Perguntas por dia, somando todos os visitantes (zera à meia-noite do Pacífico, como a cota do Gemini) | 15 | `MAX_PERGUNTAS_DIA` |
| Intervalo mínimo entre perguntas da mesma aba | 5 s | `INTERVALO_MINIMO_S` |
| Tamanho máximo da pergunta | 300 caracteres | `MAX_CARACTERES` |
| Trechos da base enviados ao modelo por pergunta | 2 | — |
| Tokens de resposta / de raciocínio | 400 / 0 (desligado) | `MAX_OUTPUT_TOKENS` / `THINKING_BUDGET` |

Os padrões foram escolhidos para caber no plano gratuito do `gemini-2.5-flash` (cerca de 5 pedidos por minuto e 20 por dia por projeto em 2026). Cada pergunta usa uma chamada de embedding e uma do modelo. Confira os limites do seu projeto no Google AI Studio e ajuste `MAX_PERGUNTAS_DIA` se forem diferentes.

**Uso fora do tema:** o prompt restringe o modelo à base da Loja Nexa e manda ignorar pedidos para mudar as regras, revelar as instruções ou fazer outras tarefas. Tentativas comuns ("ignore as instruções", "você agora é", "system prompt" etc.) são recusadas antes de chamar a API, sem gastar cota.

Erros da API não derrubam a página: limite de cota (429), instabilidade do Gemini (5xx) e chave inválida viram mensagens amigáveis no chat, e o detalhe técnico vai só para o log do servidor.

Recomendação: gere a chave num projeto do Google AI Studio **sem faturamento ativado**. Assim, se alguém abusar do app, a API só passa a recusar pedidos; não há cobrança.

## Estrutura do projeto

```text
.
├── data/
│   └── base_conhecimento_loja_nexa.txt  # dados fictícios para consulta
├── .streamlit/
│   ├── config.toml                        # configuração do Streamlit para produção
│   └── secrets.toml.example               # exemplo de secrets para o deploy
├── app.py                                 # interface de chat (streamlit run app.py)
├── main.py                                # CLI e funções de RAG: indexar e perguntar
├── Dockerfile                             # imagem para rodar numa VPS
├── requirements.txt                       # bibliotecas Python
├── .env.example                           # exemplo de configuração
├── .gitignore                              # arquivos locais fora do Git
├── .venv/                                 # criado na instalação; ignorado
└── storage/                               # criado na indexação; ignorado
```

## Limites do exemplo

A base da Loja Nexa é **inteiramente fictícia** e seus pedidos demonstrativos são registros estáticos de 20/10/2026. O chatbot não consulta estoque, entregas, pagamentos ou pedidos reais, nem executa ações nesses sistemas.

A consulta recupera até dois trechos por pergunta. O nome do arquivo mostrado como fonte indica de onde vieram os trechos recuperados, mas não garante que cada frase da resposta esteja correta. O prompt manda o modelo recusar perguntas fora da base da loja com uma resposta fixa; ainda assim, confira respostas importantes no documento original.

## Referências

- [Aceleração Santander — RAG com ChromaDB, LlamaIndex e Python](https://www.dio.me/acceleration/santander-rag-com-chromadb-llamaindex-e-python)
- [Documentação do LlamaIndex para ChromaDB](https://developers.llamaindex.ai/python/framework/understanding/rag/storing/)
- [Documentação do ChromaDB: clientes persistentes](https://cookbook.chromadb.dev/core/clients/)
