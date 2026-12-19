from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DEFAULT_PROMPT_TEMPLATE = (
    "Classify the question for an Adaptive RAG system.\n"
    "A = No retrieval needed.\n"
    "B = One focused retrieval needed.\n"
    "C = Multiple retrieval steps or sources needed.\n"
    "Return exactly one letter: A, B, or C.\n"
    "Question: {q}\n"
    "Answer:"
)

LABELS = ("A", "B", "C")


@dataclass
class ClassifierPrediction:
    label: str
    confidence: float
    probs: dict[str, float]
    raw_label: str
    escalated_by_threshold: bool


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # CPU is fast and numerically stable for FLAN-T5-small (77M)
        return torch.device("cpu")
    return torch.device(device)


class FlanT5Classifier:
    """Fine-tuned FLAN-T5-small router scoring first-decoder logits over A, B, C."""

    def __init__(
        self,
        model_dir: str | Path,
        prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
        max_length: int = 256,
        confidence_threshold: float = 0.6,
        device: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir)
        # Strip only trailing newline if YAML block added one
        self.prompt_template = prompt_template.rstrip("\n")
        self.max_length = max_length
        self.confidence_threshold = confidence_threshold
        self.device = _resolve_device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(self.model_dir))
        self.model.to(self.device)
        self.model.eval()

        # Verify single-token IDs for A, B, C
        self.label_token_ids: dict[str, int] = {}
        for lbl in LABELS:
            ids = self.tokenizer.encode(lbl, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Tokenizer returned empty IDs for label {lbl!r}")
            self.label_token_ids[lbl] = ids[0]

        self.decoder_start_token_id = (
            self.model.config.decoder_start_token_id
            if self.model.config.decoder_start_token_id is not None
            else self.tokenizer.pad_token_id
        )

    def format_prompt(self, question: str) -> str:
        return self.prompt_template.format(q=question.strip())

    @torch.inference_mode()
    def predict(self, question: str) -> ClassifierPrediction:
        prompt = self.format_prompt(question)
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        decoder_input_ids = torch.tensor(
            [[self.decoder_start_token_id]],
            dtype=torch.long,
            device=self.device,
        )

        outputs = self.model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            decoder_input_ids=decoder_input_ids,
        )
        first_step_logits = outputs.logits[0, 0]

        abc_logits = torch.tensor(
            [first_step_logits[self.label_token_ids[lbl]] for lbl in LABELS],
            dtype=torch.float32,
        )
        abc_probs = torch.softmax(abc_logits, dim=-1).tolist()
        probs = {lbl: float(p) for lbl, p in zip(LABELS, abc_probs)}

        raw_label = max(probs, key=probs.get)
        confidence = probs[raw_label]

        # If uncertain, route to the MORE thorough strategy
        escalated = False
        final_label = raw_label
        if confidence < self.confidence_threshold:
            escalated = True
            if raw_label == "A":
                final_label = "B"
            elif raw_label == "B":
                final_label = "C"
            else:
                final_label = "C"

        return ClassifierPrediction(
            label=final_label,
            confidence=confidence,
            probs=probs,
            raw_label=raw_label,
            escalated_by_threshold=escalated,
        )
