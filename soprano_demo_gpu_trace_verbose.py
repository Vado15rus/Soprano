import logging
import time
import torch
from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer, util
from keybert import KeyBERT

# ======================
# НАСТРОЙКА ЛОГОВ
# ======================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
log = logging.getLogger("SOPRANO")

# ======================
# ПРОВЕРКА GPU
# ======================
device = "cuda" if torch.cuda.is_available() else "cpu"
log.info(f"Используем устройство: {device}")

# ======================
# ЗАГРУЗКА МОДЕЛЕЙ
# ======================
start = time.time()
log.info("Загружаем Whisper модель...")
whisper = WhisperModel(
    "small",
    device=device,
    compute_type="float16" if device == "cuda" else "int8"
)
log.info(f"Whisper загружен за {time.time() - start:.2f} сек")

log.info("Загружаем SentenceTransformer...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
log.info("Загружаем KeyBERT...")
kw_model = KeyBERT(model=embedder)

# ======================
# ШАБЛОНЫ ОПЕРАТОРА
# ======================
OPERATOR_TEMPLATES = {
    "OP_01": ["здравствуйте", "приветств"],
    "OP_02": ["чем могу помочь", "помочь"],
    "OP_03": ["оставайтесь на линии", "оставайтесь"],
}

# ======================
# ОБРАБОТКА
# ======================
def soprano_process(audio_path):
    log.info(f"Начинаем обработку файла: {audio_path}")

    total_audio_sec = 0
    sent_to_asr_sec = 0
    result = []
    prev_client_emb = None

    log.info("Запускаем транскрипцию Whisper...")
    t0 = time.time()
    segments, _ = whisper.transcribe(audio_path, beam_size=1)
    log.info(f"Транскрипция завершена за {time.time() - t0:.2f} сек")

    for i, seg in enumerate(segments):
        seg_start = time.time()
        text = seg.text.lower().strip()
        duration = seg.end - seg.start
        total_audio_sec += duration

        log.info(f"\n[SEG {i}] Исходный текст ({duration:.2f}s): {text}")

        # --- Проверка операторских шаблонов ---
        matched_template = None
        for tid, keys in OPERATOR_TEMPLATES.items():
            if any(k in text for k in keys):
                matched_template = tid
                break

        if matched_template:
            log.info(f"[SEG {i}] → Заменено на шаблон {matched_template}")
            result.append({"type": "operator_template", "value": matched_template})
            continue

        # --- Проверка повтора клиента ---
        client_emb = embedder.encode(text, convert_to_tensor=True)
        if prev_client_emb is not None:
            sim = util.cos_sim(prev_client_emb, client_emb)
            log.info(f"[SEG {i}] similarity с предыдущим клиентом: {float(sim):.2f}")
            if sim > 0.85:
                log.info(f"[SEG {i}] → Повтор вопроса клиента")
                result.append({"type": "client_repeat", "value": "REPEAT_QUESTION"})
                continue

        # --- Сжатие длинных реплик ---
        if len(text.split()) > 12:
            keywords = kw_model.extract_keywords(text, top_n=3)
            log.info(f"[SEG {i}] → Длинная реплика, ключевые слова: {[k[0] for k in keywords]}")
            result.append({
                "type": "client_keywords",
                "value": [k[0] for k in keywords]
            })
        else:
            log.info(f"[SEG {i}] → Короткая реплика клиента")
            result.append({"type": "client_text", "value": text})
            sent_to_asr_sec += duration

        prev_client_emb = client_emb
        log.info(f"[SEG {i}] обработан за {time.time() - seg_start:.2f} сек")

    compression = 1 - (sent_to_asr_sec / total_audio_sec)
    log.info("Обработка завершена")
    return result, compression

# ======================
# ЗАПУСК
# ======================
if __name__ == "__main__":
    audio = "call.mp3"
    log.info("=== SOPRANO START ===")
    data, compression = soprano_process(audio)
    log.info("=== SOPRANO RESULT ===")
    for d in data:
        log.info(d)
    log.info(f"💰 Экономия ASR: {compression * 100:.1f}%")
