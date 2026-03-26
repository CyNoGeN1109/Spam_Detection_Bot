from __future__ import annotations

import logging
import os

from telegram import Update
from telegram.constants import ParseMode
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest

from spam_inference import Prediction, SpamModel, get_default_model_path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("spam-telegram-bot")


def _load_env_file_if_present() -> None:
    """
    Minimal `.env` loader to avoid extra dependencies.

    Only sets variables that are missing from the current environment.
    """
    project_root = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(project_root, ".env")

    if not os.path.exists(env_path):
        return

    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue

                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")

                if key and key not in os.environ:
                    os.environ[key] = value
    except Exception as exc:
        logger.warning("Failed to load .env file: %s", exc)


def _disable_proxy_env() -> None:
    # If the host environment injects proxy vars, `httpx` may attempt to route Telegram traffic
    # through a proxy that blocks it. Clearing these vars keeps the bot simple to run.
    for key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ):
        os.environ.pop(key, None)


def format_prediction(pred: Prediction) -> str:
    return (
        f"Prediction: *{pred.label}*\n"
        f"Spam probability: {pred.spam_probability:.2f}\n"
        f"Not-spam probability: {pred.not_spam_probability:.2f}"
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Send me an SMS message and I will classify it as Spam or Not-Spam."
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Usage: just send an SMS message.\n"
        "The bot will return Spam/Not-Spam and probabilities."
    )


async def classify_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.message is None or update.message.text is None:
        return

    message_text = update.message.text.strip()
    if not message_text:
        await update.message.reply_text("Please send a non-empty message.")
        return

    # Cache model in application state to avoid reloading.
    model: SpamModel = context.application.bot_data["model"]

    try:
        pred = model.predict(message_text)
        await update.message.reply_text(
            format_prediction(pred),
            parse_mode=ParseMode.MARKDOWN,
        )
    except Exception as exc:
        logger.exception("Prediction failed: %s", exc)
        await update.message.reply_text("Sorry—something went wrong while classifying that message.")


def main() -> None:
    _load_env_file_if_present()
    _disable_proxy_env()

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN env var.")
    if ":" not in token:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN looks incomplete. It should be the full token like '<bot_id>:<token>'."
        )

    model_path = os.environ.get("MODEL_PATH", get_default_model_path())
    model = SpamModel(model_path)

    # Some environments (and some `python-telegram-bot` / `httpx` combos)
    # may not support passing through `HTTPXRequest` fields cleanly.
    # We already clear proxy env vars above; so if `HTTPXRequest(...)`
    # raises, we fall back to the default request builder.
    try:
        request = HTTPXRequest(proxy=None)
        application = Application.builder().token(token).request(request).build()
    except TypeError as exc:
        logger.warning(
            "HTTPXRequest init failed (%s); falling back to default Telegram request.",
            exc,
        )
        application = Application.builder().token(token).build()
    application.bot_data["model"] = model

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("help", help_cmd))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, classify_message))

    logger.info("Bot started.")
    application.run_polling()


if __name__ == "__main__":
    main()

