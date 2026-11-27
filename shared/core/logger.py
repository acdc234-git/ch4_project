"""전역 로거.

force=True 를 주는 이유: uvicorn 이 먼저 로깅을 설정해 두면
basicConfig 가 조용히 무시된다. 강제로 덮어써야 우리 포맷이 적용된다.
"""
import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
