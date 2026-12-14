import asyncio
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes
from em_predict import predict

BOT_TOKEN = "9002678978:AAGN_S6oxCVA0nwP9-kIiR0ZB76Fxlq-Oc0"

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    message = update.message
    user = update.effective_user

    # Safety guard: ignore empty updates, edited messages, or any bot messages
    if not message or not message.text or not user or user.is_bot:
        return

    # Run PyTorch inference off the main async loop
    prob = await asyncio.to_thread(predict, message.text)
    label = "Important" if prob >= 0.5 else "Not Important"

    # Replies directly to the specific message (keeps group chats organized)
    await message.reply_text(f"{label} ({prob:.1%})")

if __name__ == "__main__":
    app = ApplicationBuilder().token(BOT_TOKEN).build()

    # filters.TEXT & ~filters.COMMAND reads every normal message (no / needed)
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    print("Bot is running in DMs and groups...")
    app.run_polling()
