"""MiniCPM-V-4.7-1B. Loading and answering are in my_vlm.py; here is only what differs per model."""
import my_vlm

NAME = "minicpm_v4_7_1b"
MODEL = "openbmb/MiniCPM-V-4.7-1B"
REVISION = "ad9bf379feb71204c888b22923d63322452407f9"
# The language part only. 18 of its 24 layers use linear attention: in_proj_qkv, in_proj_z and out_proj.
# in_proj_a and in_proj_b are left out: they have one output per head, so rank 16 brings nothing.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)"


def load_processor():
    return my_vlm.load_processor(MODEL, REVISION)


def load(adapter: str | None = None):
    return my_vlm.load(adapter, MODEL, REVISION)


def generate(proc, model, images, text: str, max_new_tokens: int = 40) -> list[dict]:
    """The stop token is set here, because some models have no generation_config.json."""
    return my_vlm.generate(proc, model, images, text, max_new_tokens, repetition_penalty=1.0,
                           eos_token_id=proc.tokenizer.eos_token_id, pad_token_id=proc.tokenizer.pad_token_id)
