"""
Configuration for the application.
"""

from os import getenv

from dotenv import load_dotenv


load_dotenv()


HF_MODEL_NAME = getenv("HF_MODEL_NAME", "jacob-ml/reward-predictor")
MAX_PAYLOAD_TEXT_LENGTH = int(getenv("MAX_PAYLOAD_TEXT_LENGTH", 8000))

MAX_REQUESTS_PER_HOUR = int(getenv("MAX_REQ_PER_HOUR", 60))

MAX_BATCH_SIZE = int(getenv("MAX_BATCH_SIZE", 16))
