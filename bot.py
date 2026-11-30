import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

from aiohttp import web
from aiogram import Bot, Dispatcher, F, types
from aiogram.filters import CommandStart
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
from aiogram.client.session.aiohttp import AiohttpSession

BOT_TOKEN = os.getenv("BOT_TOKEN")
PORT = int(os.getenv("PORT", "8080"))
# Telegram Bot API's hosted file download limit is typically 20 MB.
MAX_FILE_SIZE = 19 * 1024 * 1024
MAX_VIDEO_SECONDS = 15 * 60
CLIP_LENGTHS = (15, 30, 60)
TMP_ROOT = os.getenv("TMPDIR", "/tmp")

if not BOT_TOKEN:
    raise RuntimeError("Не задана переменная окружения BOT_TOKEN в Render!")
if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
    raise RuntimeError("Не найдены ffmpeg/ffprobe. Добавьте их в Render через Dockerfile.")

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("clipbot")
session = AiohttpSession()
bot = Bot(BOT_TOKEN, session=session)
dp = Dispatcher()

pending_videos: dict[int, dict] = {}
user_locks: dict[int, asyncio.Lock] = {}


def main_keyboard():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🎬 Отправить видео", callback_data="help_video")]
    ])


def duration_keyboard():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text=f"✂️ {seconds} секунд", callback_data=f"clip:{seconds}")]
        for seconds in CLIP_LENGTHS
    ])


def retry_keyboard():
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🔁 Обработать другое видео", callback_data="retry_clip")]
    ])


def run_cmd(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=True)


def probe_video(path: str) -> tuple[float, int, int]:
    import json
    result = run_cmd([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path
    ], timeout=30)
    metadata = json.loads(result.stdout)
    stream = next((s for s in metadata.get("streams", []) if s.get("codec_type") == "video"), None)
    if not stream:
        raise ValueError("В файле не найден видеопоток.")
    duration = float(metadata.get("format", {}).get("duration", 0))
    if duration <= 0:
        raise ValueError("Не удалось определить длительность видео.")
    return duration, int(stream["width"]), int(stream["height"])


def activity_scores(path: str, duration: float) -> list[float]:
    """Heuristic activity score per second: audio RMS plus detected scene changes."""
    total = max(1, int(duration) + 1)
    audio_scores = [0.0] * total
    # Decode mono low-rate audio and calculate RMS in one-second windows.
    try:
        raw = subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
            "-vn", "-ac", "1", "-ar", "8000", "-f", "s16le", "-",
        ], capture_output=True, timeout=120, check=True).stdout
        import array, math, sys
        samples = array.array("h")
        usable = len(raw) - (len(raw) % 2)
        samples.frombytes(raw[:usable])
        if sys.byteorder != "little":
            samples.byteswap()
        per_second = 8000
        for i in range(total):
            chunk = samples[i * per_second:(i + 1) * per_second]
            if chunk:
                rms = math.sqrt(sum(value * value for value in chunk) / len(chunk))
                audio_scores[i] = min(rms / 6000.0, 1.0)
    except Exception as exc:
        log.info("Audio scoring unavailable: %s", exc)

    visual_scores = [0.0] * total
    # Scene-change detector is a rough visual activity signal, not semantic understanding.
    try:
        proc = subprocess.run([
            "ffmpeg", "-hide_banner", "-i", path, "-an", "-vf",
            "scale=160:-1,fps=2,select=gt(scene\\,0.08),showinfo", "-f", "null", "-",
        ], capture_output=True, text=True, timeout=180, check=True)
        import re
        for match in re.finditer(r"pts_time:([0-9.]+)", proc.stderr):
            second = min(int(float(match.group(1))), total - 1)
            visual_scores[second] = min(1.0, visual_scores[second] + 0.5)
    except Exception as exc:
        log.info("Visual scoring unavailable: %s", exc)

    return [0.7 * audio_scores[i] + 0.3 * visual_scores[i] for i in range(total)]


def select_start(scores: list[float], clip_len: int, duration: float) -> int:
    max_start = max(0, int(duration) - clip_len)
    best_start, best_score = 0, float("-inf")
    for start in range(max_start + 1):
        score = sum(scores[start:min(start + clip_len, len(scores))])
        if score > best_score:
            best_start, best_score = start, score
    return best_start


async def process_and_send(chat_id: int, user_id: int, source_path: str, clip_len: int):
    duration, _, _ = await asyncio.to_thread(probe_video, source_path)
    length = min(clip_len, int(duration))
    if length <= 0:
        raise ValueError("Видео слишком короткое для обрезки.")

    scores = await asyncio.to_thread(activity_scores, source_path, duration)
    start = select_start(scores, length, duration)
    output_path = os.path.join(tempfile.mkdtemp(prefix="clipout_", dir=TMP_ROOT), "clip.mp4")
    try:
        await asyncio.to_thread(run_cmd, [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(start), "-i", source_path, "-t", str(length),
            "-vf", "scale='min(720,iw)':-2", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "27", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", output_path,
        ], 240)
        if os.path.getsize(output_path) > MAX_FILE_SIZE:
            raise ValueError("Готовый фрагмент превышает лимит отправки Telegram (около 20 МБ).")
        caption = (
            f"Готово: {length} сек., примерно с {start // 60:02d}:{start % 60:02d}.\n"
            "Фрагмент выбран по активности звука и смене кадров, не по смыслу видео."
        )
        # FSInputFile streams the output instead of reading it all into memory.
        from aiogram.types import FSInputFile
        await bot.send_video(chat_id, FSInputFile(output_path), caption=caption, reply_markup=retry_keyboard())
    finally:
        shutil.rmtree(os.path.dirname(output_path), ignore_errors=True)


@dp.message(CommandStart())
async def start(message: types.Message):
    await message.answer(
        "Привет! Пришли видео — предложу вырезать активный фрагмент.\n"
        "После загрузки выбери длительность 15, 30 или 60 секунд.\n"
        "Выбор делается автоматически по звуку и сменам кадров, а не по смыслу.",
        reply_markup=main_keyboard(),
    )


@dp.callback_query(F.data == "help_video")
async def help_video(callback: types.CallbackQuery):
    await callback.message.answer("Отправь видео сюда как видеофайл, не ссылкой.")
    await callback.answer()


@dp.message(F.video | F.document)
async def video_received(message: types.Message):
    item = message.video or message.document
    if message.document and not (message.document.mime_type or "").startswith("video/"):
        await message.answer("Пожалуйста, отправь именно видеофайл.")
        return
    size = item.file_size or 0
    if size > MAX_FILE_SIZE:
        await message.answer("Файл слишком большой. Максимальный размер — около 19 МБ для этого варианта бота.")
        return
    duration = getattr(item, "duration", None)
    if duration and duration > MAX_VIDEO_SECONDS:
        await message.answer("Видео должно быть не длиннее 15 минут.")
        return

    temp_dir = tempfile.mkdtemp(prefix=f"clip_{message.from_user.id}_", dir=TMP_ROOT)
    source_path = os.path.join(temp_dir, "source_video")
    try:
        telegram_file = await bot.get_file(item.file_id)
        await bot.download_file(telegram_file.file_path, destination=source_path)
        real_duration, _, _ = await asyncio.to_thread(probe_video, source_path)
        if real_duration > MAX_VIDEO_SECONDS:
            raise ValueError("Видео должно быть не длиннее 15 минут.")

        old = pending_videos.pop(message.from_user.id, None)
        if old:
            shutil.rmtree(old["dir"], ignore_errors=True)
        pending_videos[message.from_user.id] = {
            "path": source_path,
            "dir": temp_dir,
            "chat_id": message.chat.id,
        }
        await message.answer("Видео получил! На сколько секунд вырезать фрагмент?", reply_markup=duration_keyboard())
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        log.exception("Video download/probe failed")
        await message.answer(f"Не удалось принять видео: {exc}")


@dp.callback_query(F.data.startswith("clip:"))
async def clip_selected(callback: types.CallbackQuery):
    if not callback.message:
        await callback.answer()
        return
    try:
        seconds = int(callback.data.split(":", 1)[1])
    except (ValueError, IndexError):
        await callback.answer("Некорректная длительность.", show_alert=True)
        return
    if seconds not in CLIP_LENGTHS:
        await callback.answer("Некорректная длительность.", show_alert=True)
        return
    job = pending_videos.get(callback.from_user.id)
    if not job or job["chat_id"] != callback.message.chat.id:
        await callback.answer("Сначала отправь видео ещё раз.", show_alert=True)
        return

    lock = user_locks.setdefault(callback.from_user.id, asyncio.Lock())
    if lock.locked():
        await callback.answer("Видео уже обрабатывается.", show_alert=True)
        return
    await callback.answer("Начинаю обработку…")
    async with lock:
        status = await callback.message.answer("⏳ Анализирую видео и готовлю фрагмент…")
        try:
            await process_and_send(callback.message.chat.id, callback.from_user.id, job["path"], seconds)
            await status.delete()
            # Remove source after successful result; another moment requires re-upload.
            pending_videos.pop(callback.from_user.id, None)
            shutil.rmtree(job["dir"], ignore_errors=True)
        except Exception as exc:
            log.exception("Clip processing failed")
            await status.edit_text(f"Не удалось обработать видео: {exc}")


@dp.callback_query(F.data == "retry_clip")
async def retry_clip(callback: types.CallbackQuery):
    await callback.message.answer("Чтобы получить другой фрагмент, отправь исходное видео заново.")
    await callback.answer()


async def health(request: web.Request):
    return web.Response(text="Video clip bot is running")


async def main():
    # Render Web Service: bind to the injected PORT and run web health endpoint + Telegram polling.
    app = web.Application()
    app.router.add_get("/", health)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", PORT).start()
    log.info("HTTP health server listening on port %s", PORT)
    try:
        await dp.start_polling(bot)
    finally:
        await runner.cleanup()
        for job in pending_videos.values():
            shutil.rmtree(job.get("dir", ""), ignore_errors=True)
        pending_videos.clear()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
