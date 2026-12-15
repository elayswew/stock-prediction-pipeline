import functools
import logging
import time

log = logging.getLogger(__name__)


def retry(max_attempts: int = 3, base_delay: float = 2.0, exceptions=(Exception,), sleep=time.sleep):
    """Retry a function with exponential backoff (base_delay, 2x, 4x, ...)."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_attempts:
                        log.error("%s failed after %d attempts: %s", func.__name__, attempt, exc)
                        raise
                    delay = base_delay * 2 ** (attempt - 1)
                    log.warning("%s attempt %d/%d failed (%s); retrying in %.1fs",
                                func.__name__, attempt, max_attempts, exc, delay)
                    sleep(delay)

        return wrapper

    return decorator
