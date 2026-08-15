"""最小化 log_config，供 run_alphas191 使用"""
import logging

def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('%(name)s - %(message)s'))
        logger.addHandler(h)
    return logger
