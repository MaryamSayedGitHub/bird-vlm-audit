"""The fine-tuned VLM of this project. Everything that touches the model is here.

prompt_short()      the question, with the list of 25 species
load()              Qwen3-VL-2B in 4-bit, with an optional LoRA adapter
training_example()  one photo with its answer; only the answer counts in the loss
generate()          the answer for a batch of photos, with token_prob
token_prob          how sure the model is: the probability of the tokens that spell the species name
"""
import json
import math
import re

import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from paths import DATA

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"  # fixed, so that a later upload cannot change the results
SPECIES = re.compile(r'"species"\s*:\s*"([^"]*)"')


def prompt_short() -> str:
    taxa = pd.read_csv(DATA / "taxonomy.csv")
    names = "\n".join(f"- {t.scientific_name} ({t.common_name})" for t in taxa.itertuples())
    return ("Identify the bird species in this photo. Choose only from this list:\n"
            f"{names}\n"
            'Answer with JSON only: {"species": "<scientific name from the list, or empty string if you are not sure>"}')


def load_processor(name: str = MODEL, revision: str = REVISION):
    proc = AutoProcessor.from_pretrained(name, revision=revision)
    proc.tokenizer.padding_side = "left"  # in a batch, every answer must start right after its prompt
    return proc


def load(adapter: str | None = None, name: str = MODEL, revision: str = REVISION):
    """Return (processor, model). 4-bit weights keep the model small enough for an 8 GB GPU."""
    four_bit = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForImageTextToText.from_pretrained(
        name, revision=revision, quantization_config=four_bit, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return load_processor(name, revision), model.eval()


def question(image, text: str) -> dict:
    """The user turn: one photo and the prompt."""
    return {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}


def enlarge(image, scale: float):
    """A larger photo is cut into more pieces, so the model sees finer detail. It must be the same in training and in use."""
    return image if scale == 1 else image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BICUBIC)


def tokenize(proc, chats: list, **options):
    return proc.apply_chat_template(chats, tokenize=True, return_dict=True, return_tensors="pt", **options)


def training_example(proc, image, species: str, text: str):
    """Model inputs for one photo. Label -100 means "ignore": the prompt is not learned, only the answer."""
    ask = question(image, text)
    answer = {"role": "assistant", "content": [{"type": "text", "text": json.dumps({"species": species})}]}
    batch = tokenize(proc, [[ask, answer]])
    prompt_ids = tokenize(proc, [[ask]], add_generation_prompt=True)["input_ids"]
    n = prompt_ids.shape[1]
    if not torch.equal(batch["input_ids"][:, :n], prompt_ids):
        raise RuntimeError("the prompt is not the start of the full text, so the wrong tokens would be ignored")
    batch["labels"] = batch["input_ids"].masked_fill(torch.arange(batch["input_ids"].shape[1]) < n, -100)
    return batch


def read_answer(tokenizer, tokens: list[int], log_probs: list[float]) -> dict:
    """Species name and token_prob of one answer. No name in the answer gives "" and 0.0."""
    ends = [len(tokenizer.decode(tokens[:i + 1], skip_special_tokens=True)) for i in range(len(tokens))]
    raw = tokenizer.decode(tokens, skip_special_tokens=True)
    found = SPECIES.search(raw)
    if not found or not found.group(1):
        return {"species": "", "token_prob": 0.0, "raw": raw}
    first, last = found.span(1)  # where the name starts and ends in the text
    starts = [0] + ends[:-1]
    name_log_probs = [lp for lp, s, e in zip(log_probs, starts, ends) if e > first and s < last]
    # probability of the name = product of its token probabilities = exp(sum of the logs)
    return {"species": normalise(found.group(1)), "token_prob": math.exp(sum(name_log_probs)), "raw": raw}


def normalise(name: str) -> str:
    """'Larus delawarensis (Ring-billed Gull)' -> 'Larus delawarensis'."""
    return str(name).split(" (")[0].strip()


@torch.no_grad()
def generate(proc, model, images: list, text: str, max_new_tokens: int = 40, **options) -> list[dict]:
    """One {"species", "token_prob", "raw"} per photo. Greedy: always take the most likely next token."""
    batch = tokenize(proc, [[question(im, text)] for im in images], add_generation_prompt=True, padding=True).to(model.device)
    out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                         output_scores=True, return_dict_in_generate=True, **options)
    new = out.sequences[:, batch["input_ids"].shape[1]:]                    # photos x steps
    log_probs = torch.stack(out.scores, dim=1).float().log_softmax(dim=-1)  # photos x steps x vocabulary
    log_probs = log_probs.gather(2, new.unsqueeze(2)).squeeze(2)            # keep only the chosen token of each step
    end = proc.tokenizer.eos_token_id
    answers = []
    for tokens, lps in zip(new.tolist(), log_probs.tolist()):
        n = tokens.index(end) if end in tokens else len(tokens)  # shorter answers are padded after the end token
        answers.append(read_answer(proc.tokenizer, tokens[:n], lps[:n]))
    return answers
