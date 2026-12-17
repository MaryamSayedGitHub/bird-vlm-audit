"""Qwen3-VL-2B, the current model, used as the reference. Loading and answering are in my_vlm.py; here is only what differs per model."""
import my_vlm

NAME = "qwen3_vl_2b"
MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
# the language part only, as in train.py
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_processor():
    return my_vlm.load_processor(MODEL, REVISION)


def load(adapter: str | None = None):
    return my_vlm.load(adapter, MODEL, REVISION)


def generate(proc, model, images, text: str, max_new_tokens: int = 40) -> list[dict]:
    """The stop token is set here, because some models have no generation_config.json."""
    return my_vlm.generate(proc, model, images, text, max_new_tokens, repetition_penalty=1.0,
                           eos_token_id=proc.tokenizer.eos_token_id, pad_token_id=proc.tokenizer.pad_token_id)
