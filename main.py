"""
Точка входа: тестовая проверка подключения к векторной БД Pinecone.
При запуске выполняется один поиск по индексу — достаточно для проверки соединения.
"""

from rag_agent import RAGAgent


def main() -> None:
    agent = RAGAgent()
    docs = agent.search_only("Что такое RAG?", k=2)
    print(f"Проверка подключения: поиск выполнен, найдено документов: {len(docs)}.")
    if docs:
        print("Пример:", docs[0].page_content[:150] + "...")
    else:
        print("Индекс пуст — это нормально для новой БД.")


if __name__ == "__main__":
    main()
