"""
Telegram-бот для RAG-агента: ответы по базе знаний, индексация URL, память о пользователе.
Запуск: python telegram_bot.py (требуется TELEGRAM_BOT_TOKEN в .env).
"""

import os
import logging

import telebot
from dotenv import load_dotenv

from rag_agent import RAGAgent, URL_PATTERN

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
if not TELEGRAM_BOT_TOKEN:
    raise ValueError("Задайте TELEGRAM_BOT_TOKEN в .env")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)
rag: RAGAgent | None = None


def get_rag() -> RAGAgent:
    """Ленивая инициализация RAG-агента (один экземпляр на бота)."""
    global rag
    if rag is None:
        rag = RAGAgent()
    return rag


@bot.message_handler(commands=["start"])
def cmd_start(message: telebot.types.Message) -> None:
    bot.reply_to(
        message,
        "Привет! Я умный помощник с доступом к базе знаний.\n\n"
        "• Задавай вопросы — я ищу ответы в проиндексированных документах.\n"
        "• Пришли ссылку (URL) — я добавлю страницу в базу и смогу по ней отвечать.\n"
        "• Можешь отправить и ссылку, и вопрос в одном сообщении.\n"
        "• Я запоминаю важное о тебе (имя, предпочтения) и буду это учитывать.\n\n"
        "Команды: /help, /add_url <ссылка>",
    )


@bot.message_handler(commands=["help"])
def cmd_help(message: telebot.types.Message) -> None:
    bot.reply_to(
        message,
        "Команды:\n"
        "/start — приветствие и краткое описание\n"
        "/help — эта справка\n"
        "/add_url <URL> — только добавить страницу в базу (без вопроса)\n\n"
        "В обычном сообщении: напиши вопрос и/или вставь ссылку — я обработаю и отвечу.",
    )


@bot.message_handler(commands=["add_url"])
def cmd_add_url(message: telebot.types.Message) -> None:
    text = (message.text or "").strip()
    parts = text.split(maxsplit=1)
    rest = parts[1].strip() if len(parts) > 1 else ""
    urls = URL_PATTERN.findall(rest) if rest else []
    if not urls:
        bot.reply_to(message, "Укажи ссылку: /add_url https://example.com")
        return
    url = urls[0]
    try:
        agent = get_rag()
        result = agent.ingest_url(url)
        bot.reply_to(message, result)
    except Exception as e:
        logger.exception("add_url")
        bot.reply_to(message, f"Ошибка: {e}")


@bot.message_handler(func=lambda m: True, content_types=["text"])
def on_text(message: telebot.types.Message) -> None:
    text = (message.text or "").strip()
    if not text:
        return
    user_id = str(message.from_user.id) if message.from_user else None
    try:
        agent = get_rag()
        reply = agent.process_message(text, user_id=user_id)
        # Telegram лимит ~4096 символов на сообщение
        if len(reply) > 4000:
            reply = reply[:3997] + "..."
        bot.reply_to(message, reply)
    except Exception as e:
        logger.exception("process_message")
        bot.reply_to(message, f"Произошла ошибка: {e}")


def main() -> None:
    logger.info("Запуск бота...")
    bot.infinity_polling()


if __name__ == "__main__":
    main()
