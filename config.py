import os
LLM = os.getenv("LLM", "qwen2.5:3b")
VLM = os.getenv("VLM", "aucun")
EMB_DEVICE = os.getenv("EMB_DEVICE", "cpu")
