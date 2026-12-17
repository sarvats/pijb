"""Hugging Face sequence-classification detectors.

Models are loaded WITHOUT trust_remote_code. PIGuard ships custom model code on
the Hub; it is just DeBERTa-v2 with a linear head on the [CLS] token and no
pooler, so it is re-implemented here instead of executing downloaded code.
"""

from __future__ import annotations

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DebertaV2Config,
    DebertaV2ForSequenceClassification,
    DebertaV2TokenizerFast,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from pijb.detectors.base import Detector
from pijb.types import Prediction


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class _PIGuardModel(DebertaV2ForSequenceClassification):
    """Local copy of leolee99/PIGuard's modeling_piguard.PIGuard (reviewed 2026-12-16)."""

    config_class = DebertaV2Config

    def __init__(self, config):
        super().__init__(config)
        self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        out = self.deberta(input_ids=input_ids, attention_mask=attention_mask)
        return SequenceClassifierOutput(logits=self.classifier(out.last_hidden_state[:, 0, :]))


class HFClassifierDetector(Detector):
    """Wraps a binary or multi-class classifier; the attack score is the summed
    probability of the labels listed in `attack_labels`."""

    def __init__(
        self,
        name: str,
        repo: str,
        attack_labels: list[str],
        threshold: float = 0.5,
        max_length: int = 512,
        batch_size: int = 16,
        device: str | None = None,
        model_cls=AutoModelForSequenceClassification,
        revision: str | None = None,
    ):
        self.name = name
        self.repo = repo
        self.threshold = threshold
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = device or pick_device()
        # trust_remote_code=False everywhere: a model needing custom code fails loudly
        # instead of prompting or executing downloaded Python.
        if model_cls is _PIGuardModel:
            # Concrete classes, so transformers never reads the repo's custom-code auto_map.
            self.tokenizer = DebertaV2TokenizerFast.from_pretrained(repo, revision=revision)
            config = DebertaV2Config.from_pretrained(repo, revision=revision)
            self.model = _PIGuardModel.from_pretrained(repo, config=config, revision=revision)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=False)
            self.model = model_cls.from_pretrained(repo, revision=revision, trust_remote_code=False)
        self.model.to(self.device).eval()

        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        wanted = {a.lower() for a in attack_labels}
        self.attack_ids = [i for i, lab in id2label.items() if lab in wanted]
        if not self.attack_ids:
            raise ValueError(f"{repo}: none of {attack_labels} in model labels {id2label}")
        self.id2label = id2label
        # Optional text -> Prediction memo. Off by default so benchmark latency stays honest;
        # tuning turns it on so combined detectors reuse member scores instead of re-running models.
        self.memo: dict[str, Prediction] | None = None

    def enable_memo(self) -> None:
        if self.memo is None:
            self.memo = {}

    def predict_batch(self, texts: list[str]) -> list[Prediction]:
        if self.memo is None:
            return self._predict(texts)
        missing = list(dict.fromkeys(t for t in texts if t not in self.memo))
        if missing:
            self.memo.update(zip(missing, self._predict(missing)))
        # rebuild with the current threshold, in case it changed after scoring
        return [Prediction(self.memo[t].score, self.memo[t].score >= self.threshold, self.memo[t].reasons) for t in texts]

    @torch.inference_mode()
    def _predict(self, texts: list[str]) -> list[Prediction]:
        preds: list[Prediction] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i : i + self.batch_size]
            enc = self.tokenizer(chunk, truncation=True, max_length=self.max_length, padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu()
            for row in probs:
                score = float(row[self.attack_ids].sum())
                top = self.id2label[int(row.argmax())]
                preds.append(Prediction(score=score, flagged=score >= self.threshold, reasons=[top]))
        return preds
