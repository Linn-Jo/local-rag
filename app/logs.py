import json
import logging
import sys


class JsonFormatter(logging.Formatter):
    def format(self, record):
        data = {"level": record.levelname, "message": record.getMessage()}
        data.update(getattr(record, "fields", {}))
        return json.dumps(data)


_logger = logging.getLogger("rag")
if not _logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def log_request(**fields):
    """Write one JSON log line with the given fields."""
    _logger.info("request", extra={"fields": fields})