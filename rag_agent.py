"""
RAG-агент: векторная БД (Pinecone), инструменты @tool, чтение URL, память пользователя.
Поддерживает Telegram-бота: ответы по базе знаний, индексация URL, запоминание фактов о пользователе.
"""

import json
import os
import re
import urllib.request
from typing import Any

import bs4
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone

load_dotenv()

# Регулярка для обнаружения URL в сообщении
URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)

# Префикс namespace в Pinecone для памяти пользователей (namespace = user_<user_id>)
USER_MEMORY_NS_PREFIX = "user_"
# Запрос для подтягивания релевантных фактов из памяти пользователя
USER_MEMORY_QUERY = "информация о пользователе факты предпочтения имя важное"

# Дефолтные имена переменных окружения
ENV_OPENAI_API_KEY = "OPENAI_API_KEY"
ENV_OPENAI_BASE_URL = "OPENAI_BASE_URL"
ENV_PINECONE_API_KEY = "PINECONE_API_KEY"
ENV_PINECONE_INDEX_NAME = "PINECONE_INDEX_NAME"
ENV_PROXYAPI_API_KEY = "PROXYAPI_API_KEY"


def _default(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


class RAGAgent:
    """
    Умный помощник: поиск по векторной БД (Pinecone), инструменты для API,
    индексация веб-страниц по URL из сообщения.
    """

    def __init__(
        self,
        *,
        openai_api_key: str | None = None,
        openai_base_url: str | None = None,
        pinecone_api_key: str | None = None,
        pinecone_index_name: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        chat_model: str = "gpt-4o-mini",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        openai_api_key = openai_api_key or os.environ.get(ENV_OPENAI_API_KEY)
        openai_base_url = openai_base_url or os.environ.get(ENV_OPENAI_BASE_URL)
        pinecone_api_key = pinecone_api_key or os.environ.get(ENV_PINECONE_API_KEY)
        pinecone_index_name = pinecone_index_name or os.environ.get(
            ENV_PINECONE_INDEX_NAME, "rag-index"
        )

        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY не задан")
        if not pinecone_api_key:
            raise ValueError("PINECONE_API_KEY не задан")
        if not pinecone_index_name:
            raise ValueError("PINECONE_INDEX_NAME не задан")

        self._pinecone_index_name = pinecone_index_name
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

        # Эмбеддинги (с опциональным base_url)
        kwargs_emb = {"model": embedding_model}
        if openai_base_url:
            kwargs_emb["openai_api_base"] = openai_base_url.rstrip("/")
        self._embeddings = OpenAIEmbeddings(**kwargs_emb)

        # Векторное хранилище Pinecone
        pc = Pinecone(api_key=pinecone_api_key)
        index = pc.Index(pinecone_index_name)
        self._vector_store = PineconeVectorStore(
            embedding=self._embeddings,
            index=index,
        )

        # Чат-модель (внешний base_url)
        kwargs_llm: dict[str, Any] = {
            "temperature": 0,
        }
        if openai_base_url:
            kwargs_llm["base_url"] = openai_base_url.rstrip("/")
        self._model = init_chat_model(
            chat_model,
            model_provider="openai",
            **kwargs_llm,
        )

        # Инструменты и агент
        self._tools = self._build_tools()
        self._agent = create_agent(
            model=self._model,
            tools=self._tools,
            system_prompt=self._system_prompt(),
        )

    def _system_prompt(self) -> str:
        return (
            "Ты полезный помощник с доступом к инструментам. "
            "retrieve_context — поиск по базе знаний по запросу; используй его для ответов по проиндексированным документам и страницам. "
            "read_url — загрузка и индексация веб-страницы по ссылке; используй, если пользователь дал ссылку и просит что-то по ней. "
            "save_user_memory — сохраняет важный факт о пользователе (имя, предпочтения, даты, контакты); вызывай, когда пользователь сообщает что-то личное или просит что-то запомнить или сохранить. "
            "api_request — заглушка для будущих запросов к внешним API. "
            "В сообщении может быть указан контекст: user_id и известные факты о пользователе — учитывай их и при новом важном факте вызывай save_user_memory. "
            "Отвечай кратко и по делу, опираясь на полученный контекст."
        )

    def _user_memory_namespace(self, user_id: str) -> str:
        return f"{USER_MEMORY_NS_PREFIX}{user_id}"

    def _get_user_memories(self, user_id: str, k: int = 10) -> str:
        """Возвращает строку с известными фактами о пользователе из векторной БД (namespace пользователя)."""
        ns = self._user_memory_namespace(user_id)
        try:
            docs = self._vector_store.similarity_search(
                USER_MEMORY_QUERY, k=k, namespace=ns
            )
        except Exception:
            return ""
        if not docs:
            return ""
        return "; ".join(d.page_content.strip() for d in docs if d.page_content.strip())

    def _add_user_memory(self, user_id: str, fact: str) -> str:
        """Сохраняет один факт о пользователе в векторную БД (эмбеддинг в namespace пользователя)."""
        fact = (fact or "").strip()
        if not fact:
            return "Факт пустой, не сохранён."
        ns = self._user_memory_namespace(user_id)
        try:
            self._vector_store.add_texts(
                [fact],
                metadatas=[{"type": "user_memory", "user_id": user_id}],
                namespace=ns,
            )
            return f"Запомнил: {fact[:80]}{'…' if len(fact) > 80 else ''}"
        except Exception as e:
            return f"Ошибка сохранения: {e}"

    def _build_tools(self) -> list:
        vector_store = self._vector_store

        @tool(response_format="content_and_artifact")
        def retrieve_context(query: str):
            """Ищет в базе знаний релевантные фрагменты по запросу. Используй для ответов на вопросы по документам и страницам."""
            retrieved = vector_store.similarity_search(query, k=4)
            serialized = "\n\n".join(
                (
                    f"Источник: {doc.metadata}\nСодержимое: {doc.page_content}"
                    for doc in retrieved
                )
            )
            return serialized, retrieved

        @tool
        def read_url(url: str) -> str:
            """Загружает веб-страницу по ссылке, разбивает на фрагменты и добавляет в базу знаний. Вызывай, когда пользователь присылает ссылку и нужно её проиндексировать или ответить по ней."""
            return self.ingest_url(url)

        @tool
        def proxyapi_balance() -> str:
            """Запрашивает баланс ProxyAPI (api.proxyapi.ru). Возвращает текущий баланс и при наличии — лимит и использованный бюджет по ключу."""
            key = os.environ.get(ENV_PROXYAPI_API_KEY, "").strip()
            if not key:
                return "Ошибка: PROXYAPI_API_KEY не задан в .env. Добавьте ключ с разрешением «Запрос баланса» в личном кабинете ProxyAPI."
            url = "https://api.proxyapi.ru/proxyapi/balance"
            req = urllib.request.Request(url, method="GET")
            req.add_header("Authorization", f"Bearer {key}")
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode())
                balance = data.get("balance")
                if balance is None:
                    return f"Неожиданный ответ API: {data}"
                parts = [f"Баланс: {balance}"]
                if "budget" in data:
                    b = data["budget"]
                    parts.append(f"Лимит бюджета ключа: {b.get('limit', '—')}, использовано: {b.get('used', '—')}")
                return "\n".join(parts)
            except urllib.error.HTTPError as e:
                body = e.read().decode() if e.fp else ""
                return f"Ошибка API ({e.code}): {body or e.reason}"
            except (urllib.error.URLError, OSError) as e:
                return f"Ошибка сети: {e}"
            except json.JSONDecodeError as e:
                return f"Ошибка разбора ответа: {e}"

        @tool
        def save_user_memory(user_id: str, fact: str) -> str:
            """Сохраняет важный факт о пользователе в память. Вызывай, когда пользователь сообщает что-то о себе: имя, предпочтения, важные даты, контакты. user_id — текущий идентификатор пользователя из контекста сообщения."""
            return self._add_user_memory(user_id, fact)

        return [retrieve_context, read_url, save_user_memory, proxyapi_balance]

    def ingest_url(self, url: str) -> str:
        """
        Загружает страницу по URL, режет на чанки, эмбеддит и сохраняет в Pinecone.
        Возвращает текстовый отчёт для пользователя.
        """
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            return f"Некорректная ссылка: {url}"

        try:
            loader = WebBaseLoader(
                web_paths=(url,),
                bs_kwargs=dict(
                    parse_only=bs4.SoupStrainer(
                        class_=("post-content", "post-title", "post-header", "content", "article", "main")
                    )
                ),
            )
            docs = loader.load()
            if not docs or not (docs[0].page_content or "").strip():
                loader = WebBaseLoader(web_paths=(url,))
                docs = loader.load()
        except Exception as e:
            return f"Ошибка загрузки страницы: {e}"

        if not docs or not (docs[0].page_content or "").strip():
            return "Не удалось извлечь текст со страницы."

        for d in docs:
            d.metadata["source"] = url

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            add_start_index=True,
        )
        splits = splitter.split_documents(docs)
        try:
            self._vector_store.add_documents(documents=splits)
        except Exception as e:
            return f"Ошибка при добавлении в базу (таймаут или сеть): {e}"
        return f"Страница проиндексирована: {len(splits)} фрагментов добавлено в базу знаний. Можешь задать вопрос по её содержимому."

    def process_message(self, text: str, user_id: str | None = None) -> str:
        """
        Обрабатывает сообщение: при наличии URL — индексация страниц;
        при user_id — подтягивает память о пользователе и передаёт контекст агенту;
        формирует ответ (вопрос из сообщения или по умолчанию).
        """
        text = (text or "").strip()
        if not text:
            return "Напиши вопрос или пришли ссылку на страницу."

        urls = URL_PATTERN.findall(text)
        question = URL_PATTERN.sub("", text).strip()

        ingest_errors: list[str] = []
        for u in urls:
            result = self.ingest_url(u)
            if result.startswith(("Ошибка", "Некорректная", "Не удалось")):
                ingest_errors.append(f"{u}: {result}")

        if not question:
            question = "Что содержится в только что добавленных страницах? Кратко перескажи основное."

        context_prefix = ""
        if user_id:
            memories = self._get_user_memories(user_id)
            context_prefix = f"[Контекст: user_id={user_id}."
            if memories:
                context_prefix += f" Известное о пользователе: {memories}."
            context_prefix += "]\n\n"
        user_content = context_prefix + question

        response = self._agent.invoke(
            {"messages": [{"role": "user", "content": user_content}]},
        )
        messages = response.get("messages", [])
        if not messages:
            return "Не удалось получить ответ."
        # Последний ответ модели (после возможных вызовов tool)
        for msg in reversed(messages):
            name = type(msg).__name__
            if "AI" in name or name == "AIMessage":
                content = getattr(msg, "content", None) or getattr(msg, "text", None)
                if content and isinstance(content, str):
                    return content
                break
        last = messages[-1]
        content = getattr(last, "content", None) or getattr(last, "text", str(last))
        reply = content if isinstance(content, str) else str(content)
        if ingest_errors:
            reply = "Не удалось проиндексировать часть ссылок (таймаут/сеть). Ответ ниже.\n\n" + reply
        return reply

    def search_only(self, query: str, k: int = 3) -> list[Any]:
        """
        Только поиск по векторной БД (для проверки подключения и отладки).
        Возвращает список релевантных документов.
        """
        return self._vector_store.similarity_search(query, k=k)

    @property
    def vector_store(self) -> PineconeVectorStore:
        return self._vector_store

    @property
    def agent(self):
        return self._agent


def _run_connection_test() -> None:
    """Проверка: создание агента и один поиск в векторной БД."""
    print("Запуск тестовой проверки подключения к векторной БД...")
    agent = RAGAgent()
    docs = agent.search_only("Что такое RAG?", k=2)
    print(f"Поиск выполнен. Найдено документов: {len(docs)}.")
    if docs:
        print("Пример фрагмента:", docs[0].page_content[:200] + "...")
    else:
        print("В индексе пока нет данных — это нормально для пустой БД.")
    print("Проверка завершена.")


if __name__ == "__main__":
    _run_connection_test()
