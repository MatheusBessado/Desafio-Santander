"""Interface web do chatbot RAG da Loja Nexa, feita com Streamlit.

Uso:
    streamlit run app.py

Usa as mesmas funções do terminal (main.py): LlamaIndex recupera os trechos no
ChromaDB e o Gemini escreve a resposta, mostrando os arquivos usados como fonte.
Se a base ainda não foi indexada (por exemplo, no primeiro deploy), o app indexa
a pasta data/ sozinho ao iniciar.
"""

import logging
import os
import threading
import time
from collections import deque

import streamlit as st


def _carregar_segredos() -> None:
    """No Streamlit Community Cloud a chave fica em st.secrets, não num .env.

    Copiamos para variáveis de ambiente ANTES de importar main.py, que lê os
    limites no import. Sem secrets.toml, st.secrets lança erro: aí só seguimos.
    """
    try:
        segredos = dict(st.secrets)
    except Exception:
        return
    for nome, valor in segredos.items():
        if isinstance(valor, (str, int, float)) and nome not in os.environ:
            os.environ[nome] = str(valor)


_carregar_segredos()

from google.genai import errors  # noqa: E402

import main as rag  # noqa: E402

log = logging.getLogger("loja_nexa.app")

EXEMPLOS = [
    "O mouse M200 tem Bluetooth?",
    "Qual o prazo de entrega para São Paulo capital?",
    "Qual o status do pedido DEMO-1002?",
    "Como funciona a troca de um produto?",
]

# --- Limites para o app público ----------------------------------------------
# Todos podem ser trocados por variável de ambiente ou em st.secrets.
MAX_CARACTERES = rag._int_env("MAX_CARACTERES", 500)             # tamanho máximo da pergunta
MAX_PERGUNTAS_SESSAO = rag._int_env("MAX_PERGUNTAS_SESSAO", 15)  # por aba do navegador
MAX_PERGUNTAS_MINUTO = rag._int_env("MAX_PERGUNTAS_MINUTO", 5)   # somando todos os visitantes
INTERVALO_MINIMO_S = rag._int_env("INTERVALO_MINIMO_S", 3)       # entre perguntas da mesma aba


class LimiteGlobal:
    """Janela deslizante de 60 s compartilhada por todas as sessões do app.

    A cota gratuita da API é contada por minuto. Isso evita que vários
    visitantes ao mesmo tempo (ou um script) estourem a cota para todo mundo.
    """

    def __init__(self, por_minuto: int):
        self.por_minuto = por_minuto
        self.horarios: deque[float] = deque()
        self.trava = threading.Lock()

    def tentar(self) -> float:
        """Reserva uma vaga. Devolve 0 se conseguiu, ou quantos segundos esperar."""
        agora = time.monotonic()
        with self.trava:
            while self.horarios and agora - self.horarios[0] >= 60:
                self.horarios.popleft()
            if len(self.horarios) < self.por_minuto:
                self.horarios.append(agora)
                return 0
            return 60 - (agora - self.horarios[0])


@st.cache_resource
def limite_global() -> LimiteGlobal:
    return LimiteGlobal(MAX_PERGUNTAS_MINUTO)


@st.cache_resource(show_spinner="Preparando a base de conhecimento...")
def motor_rag(chave: str):
    """Um único motor para todas as sessões. Indexa data/ se o ChromaDB estiver vazio.

    No Streamlit Cloud a pasta storage/ não vem do Git (está no .gitignore), então
    o primeiro acesso gera os embeddings uma vez; depois o índice fica salvo no
    disco do servidor enquanto ele estiver de pé.
    """
    if not rag.base_indexada():
        try:
            rag.indexar(chave)
        except Exception:
            # Não deixa uma coleção pela metade, que seria tratada como pronta depois.
            db = rag.cliente_chroma()
            if any(c.name == rag.COLLECTION for c in db.list_collections()):
                db.delete_collection(rag.COLLECTION)
            raise
    return rag.criar_motor(chave)


def mensagem_de_erro(erro: Exception) -> str:
    """Traduz falhas da API numa mensagem amigável, sem expor detalhes internos."""
    codigo = getattr(erro, "code", None) if isinstance(erro, errors.APIError) else None
    if codigo == 429:
        return (
            "O limite gratuito de uso da API do Gemini foi atingido por agora. "
            "Espere um minuto e tente de novo."
        )
    if codigo in (500, 502, 503, 504):
        return "O Gemini está sobrecarregado neste momento. Tente de novo em alguns segundos."
    if codigo in (400, 401, 403):
        return "O app não conseguiu se autenticar no Gemini. Avise o responsável pelo projeto."
    if codigo:
        return f"Não consegui falar com o Gemini agora (erro {codigo}). Tente de novo em instantes."
    return "Algo deu errado ao gerar a resposta. Tente de novo."


def bloqueio(pergunta: str) -> str | None:
    """Confere os limites antes de gastar uma chamada à API."""
    if len(pergunta) > MAX_CARACTERES:
        return f"A pergunta passou de {MAX_CARACTERES} caracteres. Resuma e tente de novo."
    if st.session_state.perguntas_feitas >= MAX_PERGUNTAS_SESSAO:
        return (
            f"Esta demonstração aceita {MAX_PERGUNTAS_SESSAO} perguntas por visita. "
            "Obrigado por testar!"
        )
    if time.monotonic() - st.session_state.ultima_pergunta < INTERVALO_MINIMO_S:
        return "Calma, uma pergunta por vez. Tente de novo em alguns segundos."
    espera = limite_global().tentar()
    if espera:
        return (
            "Muita gente testando ao mesmo tempo agora. "
            f"Tente de novo em uns {int(espera) + 1} segundos."
        )
    return None


def mostrar_fontes(fontes: list[str]) -> None:
    if fontes:
        st.caption("Fontes: " + ", ".join(fontes))


def responder(motor, pergunta: str) -> None:
    pergunta = pergunta.strip()
    if not pergunta:
        return
    motivo = bloqueio(pergunta)
    if motivo:
        st.toast(motivo)  # não entra no histórico nem conta como pergunta
        return

    st.session_state.perguntas_feitas += 1
    st.session_state.ultima_pergunta = time.monotonic()
    st.session_state.mensagens.append({"papel": "user", "texto": pergunta, "fontes": []})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        with st.spinner("Buscando na base da loja..."):
            try:
                resposta = rag.consultar(motor, pergunta)
            except Exception as erro:  # nunca deixa a página quebrar
                log.warning("Falha ao responder: %r", erro)
                resposta = rag.Resposta(texto=mensagem_de_erro(erro))
        st.markdown(resposta.texto or "_Não houve resposta._")
        mostrar_fontes(resposta.fontes)

    st.session_state.mensagens.append(
        {"papel": "assistant", "texto": resposta.texto, "fontes": resposta.fontes}
    )


def main() -> None:
    st.set_page_config(page_title="Chatbot RAG Loja Nexa", page_icon="🛒")
    st.session_state.setdefault("mensagens", [])
    st.session_state.setdefault("perguntas_feitas", 0)
    st.session_state.setdefault("ultima_pergunta", 0.0)

    with st.sidebar:
        st.header("Loja Nexa Tech")
        st.caption(
            "Chatbot RAG: LlamaIndex + ChromaDB + Gemini. "
            "Responde com base nos dados fictícios da pasta data/."
        )
        if st.button("Limpar conversa", width="stretch"):
            st.session_state.mensagens = []  # o contador de perguntas não zera
            st.rerun()
        st.subheader("Experimente perguntar")
        exemplo = None
        for texto in EXEMPLOS:
            if st.button(texto, width="stretch"):
                exemplo = texto
        st.divider()
        restantes = max(MAX_PERGUNTAS_SESSAO - st.session_state.perguntas_feitas, 0)
        st.caption(f"Perguntas restantes nesta visita: {restantes}")
        st.caption(f"Modelos: {rag.LLM_MODEL} e {rag.EMBEDDING_MODEL}")
        st.caption("Cada pergunta é respondida de forma independente (sem memória da conversa).")

    st.title("Chatbot RAG da Loja Nexa")

    chave = rag.configurar_api(obrigatoria=False)
    if not chave:
        st.error(
            "Configure GEMINI_API_KEY (no .env localmente, ou em Secrets / variável "
            "de ambiente no servidor) e reinicie o app."
        )
        st.stop()

    try:
        motor = motor_rag(chave)
    except Exception as erro:
        log.warning("Falha ao preparar a base: %r", erro)
        st.error("Não consegui preparar a base agora. " + mensagem_de_erro(erro))
        if st.button("Tentar de novo"):
            st.rerun()
        st.stop()

    for msg in st.session_state.mensagens:
        with st.chat_message(msg["papel"]):
            st.markdown(msg["texto"])
            mostrar_fontes(msg["fontes"])

    pergunta = st.chat_input(
        "Pergunte sobre produtos, frete, pagamentos ou pedidos",
        max_chars=MAX_CARACTERES,
    )
    if pergunta or exemplo:
        responder(motor, pergunta or exemplo)


main()
