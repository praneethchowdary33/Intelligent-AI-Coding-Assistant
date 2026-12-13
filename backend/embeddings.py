import logging
import threading
import time

logger = logging.getLogger(__name__)
_models = {}
_model_lock = threading.Lock()


def get_embedding_model(model_name: str):
    with _model_lock:
        model = _models.get(model_name)
        if model is not None:
            return model
        started = time.perf_counter()
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        except Exception as exc:
            logger.exception(
                "embedding.model_load failed model=%s duration_ms=%.2f",
                model_name,
                (time.perf_counter() - started) * 1000,
            )
            raise RuntimeError(
                "Sentence Transformers could not be initialized. "
                f"Install the embedding dependency and verify model access: {exc}"
            ) from exc
        _models[model_name] = model
        logger.info(
            "embedding.model_load model=%s duration_ms=%.2f",
            model_name,
            (time.perf_counter() - started) * 1000,
        )
        return model


def embed_texts(texts, model_name):
    if not texts:
        return []
    model = get_embedding_model(model_name)
    started = time.perf_counter()
    succeeded = False
    try:
        embeddings = model.encode(texts, convert_to_numpy=True).tolist()
        succeeded = True
        return embeddings
    except Exception:
        logger.exception(
            "embedding.encode failed model=%s texts=%d",
            model_name,
            len(texts),
        )
        raise
    finally:
        logger.info(
            "embedding.encode model=%s texts=%d succeeded=%s duration_ms=%.2f",
            model_name,
            len(texts),
            succeeded,
            (time.perf_counter() - started) * 1000,
        )
