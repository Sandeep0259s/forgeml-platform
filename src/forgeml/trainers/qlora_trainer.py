"""Small LLM LoRA/QLoRA adapter via Hugging Face PEFT + TRL (Iteration 3)."""

from __future__ import annotations

import inspect
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from forgeml.config import RunConfig
from forgeml.progress import get_active_progress
from forgeml.trainers.base import (
    BaseTrainer,
    DataBundle,
    TrainResult,
    VRAMTracker,
    resolve_device,
    set_global_seed,
)
from forgeml.trainers.registry import register_trainer

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class QLoRASpec(BaseModel):
    """Validated LoRA/QLoRA hyperparameters calibrated for local 12 GB VRAM GPUs."""

    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1, le=512)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(default_factory=lambda: list(DEFAULT_LORA_TARGET_MODULES))
    max_seq_length: int = Field(default=1024, ge=64, le=32768)
    per_device_train_batch_size: int = Field(default=2, ge=1, le=64)
    per_device_eval_batch_size: int = Field(default=2, ge=1, le=64)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=128)
    learning_rate: float = Field(default=2e-4, gt=0.0)
    num_train_epochs: float = Field(default=3.0, gt=0.0)
    warmup_ratio: float = Field(default=0.03, ge=0.0, lt=1.0)
    gradient_checkpointing: bool = True
    logging_steps: int = Field(default=10, ge=1)


def build_qlora_spec(config: RunConfig) -> QLoRASpec:
    """Parse and validate QLoRA hyperparameters from RunConfig."""
    return QLoRASpec.model_validate(config.hyperparameters)


def format_sft_records(df: pd.DataFrame, config: RunConfig) -> list[dict[str, Any]]:
    """Convert prompt/response or chat-messages rows into uniform SFT training records."""
    ds = config.dataset
    records: list[dict[str, Any]] = []

    if ds.messages_column:
        if ds.messages_column not in df.columns:
            raise ValueError(f"Messages column '{ds.messages_column}' not found in dataset.")
        for raw_messages in df[ds.messages_column].tolist():
            if not isinstance(raw_messages, list) or not raw_messages:
                raise ValueError("Each row in messages_column must be a non-empty list of turns.")
            rendered = "\n".join(
                f"### {str(m.get('role', 'user')).capitalize()}\n{m.get('content', '')}"
                for m in raw_messages
                if isinstance(m, dict)
            )
            records.append({"messages": raw_messages, "text": rendered})
        return records

    prompt_col = ds.prompt_column
    target_col = ds.target_column
    if not prompt_col or not target_col:
        raise ValueError(
            "text_generation requires either messages_column or prompt_column + target_column."
        )
    for prompt, response in zip(df[prompt_col].tolist(), df[target_col].tolist(), strict=True):
        p_str = str(prompt)
        r_str = str(response)
        records.append(
            {
                "messages": [
                    {"role": "user", "content": p_str},
                    {"role": "assistant", "content": r_str},
                ],
                "text": f"### Instruction:\n{p_str}\n\n### Response:\n{r_str}",
            }
        )
    return records


def _extract_hf_loss_history(
    log_history: list[dict[str, Any]],
) -> tuple[list[dict[str, float]], float | None, float | None]:
    history: list[dict[str, float]] = []
    last_train_loss: float | None = None
    last_eval_loss: float | None = None

    for entry in log_history:
        step = float(entry.get("step", len(history)))
        row: dict[str, float] = {"step": step}
        if "loss" in entry:
            last_train_loss = float(entry["loss"])
            row["train_loss"] = last_train_loss
        if "train_loss" in entry:
            last_train_loss = float(entry["train_loss"])
            row["train_loss"] = last_train_loss
        if "eval_loss" in entry:
            last_eval_loss = float(entry["eval_loss"])
            row["val_loss"] = last_eval_loss
        if len(row) > 1:
            history.append(row)

    return history, last_train_loss, last_eval_loss


@register_trainer("qlora_sft")
class QLoRATrainer(BaseTrainer):
    """Small LLM 4-bit QLoRA / LoRA SFT adapter powered by HF PEFT + TRL."""

    adapter_name = "qlora_sft"

    def __init__(
        self,
        config: RunConfig,
        *,
        backend: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(config)
        self.spec = build_qlora_spec(config)
        self._backend = backend
        self.model_: Any = None
        self.tokenizer_: Any = None
        self._last_eval_metrics: dict[str, float] = {}
        self._backend_state: dict[str, Any] = {}

    def fit(self, data_bundle: DataBundle) -> TrainResult:
        """Train a LoRA/QLoRA adapter on formatted SFT records and track loss + peak VRAM."""
        set_global_seed(self.config.seed)
        device = resolve_device(self.config.hardware.device)

        train_records = format_sft_records(data_bundle.train, self.config)
        eval_records = (
            format_sft_records(data_bundle.val, self.config)
            if data_bundle.val is not None and not data_bundle.val.empty
            else None
        )

        start = time.perf_counter()
        with VRAMTracker() as vram:
            if self._backend is not None:
                outcome = self._backend(
                    config=self.config,
                    spec=self.spec,
                    train_records=train_records,
                    eval_records=eval_records,
                    device=device,
                )
                self._backend_state = outcome
                log_history = outcome.get("log_history", [])
                history, train_loss, eval_loss = _extract_hf_loss_history(log_history)
                if "train_loss" in outcome:
                    train_loss = float(outcome["train_loss"])
                if "eval_loss" in outcome:
                    eval_loss = float(outcome["eval_loss"])
                reported_vram = float(outcome.get("peak_vram_mb", vram.peak_vram_mb))
            else:
                history, train_loss, eval_loss = self._fit_hf_qlora(
                    train_records=train_records,
                    eval_records=eval_records,
                    device=device,
                )
                reported_vram = vram.peak_vram_mb
        elapsed = round(time.perf_counter() - start, 4)

        metrics: dict[str, float] = {}
        if train_loss is not None:
            metrics["train_loss"] = train_loss
        if eval_loss is not None:
            metrics["eval_loss"] = eval_loss
            metrics["perplexity"] = round(math.exp(min(eval_loss, 20.0)), 4)
        self._last_eval_metrics = dict(metrics)

        peak_vram_mb = reported_vram if reported_vram > 0 else vram.peak_vram_mb
        return TrainResult(
            adapter=self.adapter_name,
            model_id=self.config.model_id,
            run_id=self.config.run_id,
            train_loss=train_loss,
            val_loss=eval_loss,
            metrics=metrics,
            peak_vram_mb=peak_vram_mb,
            training_time_sec=elapsed,
            device_used=device,
            feature_names=[
                c
                for c in (
                    self.config.dataset.messages_column,
                    self.config.dataset.prompt_column,
                    self.config.dataset.target_column,
                )
                if c
            ],
            loss_history=history,
        )

    def _fit_hf_qlora(
        self,
        *,
        train_records: list[dict[str, Any]],
        eval_records: list[dict[str, Any]] | None,
        device: str,
    ) -> tuple[list[dict[str, float]], float | None, float | None]:
        try:
            import torch
            from datasets import Dataset
            from peft import LoraConfig, prepare_model_for_kbit_training
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
                TrainerCallback,
            )
            from trl import SFTConfig, SFTTrainer
        except ImportError as exc:
            raise ImportError(
                "PyTorch, transformers, peft, trl, bitsandbytes, and datasets are required for "
                "'qlora_sft'. Install them in your ml env via: pip install -e '.[llm]'"
            ) from exc

        use_cuda = device == "cuda" and torch.cuda.is_available()
        use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
        compute_dtype = (
            torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)
        )

        quant_config = None
        if self.spec.load_in_4bit and use_cuda:
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self.spec.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=self.spec.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        tracker = get_active_progress()
        if tracker is not None:
            tracker.log(
                f"[Stage 2] Loading base model '{self.spec.base_model}' "
                f"(4bit={quant_config is not None}, device={device})..."
            )

        tokenizer = AutoTokenizer.from_pretrained(self.spec.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs: dict[str, Any] = {}
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config
            model_kwargs["device_map"] = "auto"
        elif use_cuda:
            model_kwargs["torch_dtype"] = compute_dtype
            model_kwargs["device_map"] = "auto"

        model = AutoModelForCausalLM.from_pretrained(self.spec.base_model, **model_kwargs)
        if tracker is not None:
            tracker.log(
                f"[Stage 2] Loaded '{self.spec.base_model}'; "
                f"configuring LoRA (r={self.spec.lora_r})..."
            )
        if quant_config is not None:
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=self.spec.gradient_checkpointing
            )
        elif self.spec.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        peft_config = LoraConfig(
            r=self.spec.lora_r,
            lora_alpha=self.spec.lora_alpha,
            lora_dropout=self.spec.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=self.spec.target_modules,
        )

        train_ds = Dataset.from_list([{"text": r["text"]} for r in train_records])
        eval_ds = (
            Dataset.from_list([{"text": r["text"]} for r in eval_records]) if eval_records else None
        )

        work_dir = Path("artifacts/checkpoints") / self.config.model_id / self.config.run_id
        work_dir.mkdir(parents=True, exist_ok=True)

        sft_cfg_sig = inspect.signature(SFTConfig.__init__)
        sft_params = sft_cfg_sig.parameters
        sft_kwargs: dict[str, Any] = {
            "output_dir": str(work_dir),
            "per_device_train_batch_size": self.spec.per_device_train_batch_size,
            "per_device_eval_batch_size": self.spec.per_device_eval_batch_size,
            "gradient_accumulation_steps": self.spec.gradient_accumulation_steps,
            "learning_rate": self.spec.learning_rate,
            "num_train_epochs": self.spec.num_train_epochs,
            "logging_steps": self.spec.logging_steps,
            "gradient_checkpointing": self.spec.gradient_checkpointing,
            "bf16": use_bf16,
            "fp16": use_cuda and not use_bf16,
            "seed": self.config.seed,
            "report_to": "none",
            "save_strategy": "no",
        }
        if "warmup_ratio" in sft_params:
            sft_kwargs["warmup_ratio"] = self.spec.warmup_ratio
        elif "warmup_steps" in sft_params:
            sft_kwargs["warmup_steps"] = self.spec.warmup_ratio
        if eval_ds is not None:
            if "eval_strategy" in sft_params:
                sft_kwargs["eval_strategy"] = "epoch"
            elif "evaluation_strategy" in sft_params:
                sft_kwargs["evaluation_strategy"] = "epoch"
        if "max_length" in sft_params:
            sft_kwargs["max_length"] = self.spec.max_seq_length
        elif "max_seq_length" in sft_params:
            sft_kwargs["max_seq_length"] = self.spec.max_seq_length
        if "dataset_text_field" in sft_params:
            sft_kwargs["dataset_text_field"] = "text"

        # Filter defensively in case newer/older TRL drops a legacy key
        sft_kwargs = {k: v for k, v in sft_kwargs.items() if k in sft_params}
        sft_config = SFTConfig(**sft_kwargs)

        trainer_sig = inspect.signature(SFTTrainer.__init__)
        trainer_kwargs: dict[str, Any] = {
            "model": model,
            "args": sft_config,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "peft_config": peft_config,
        }
        if "processing_class" in trainer_sig.parameters:
            trainer_kwargs["processing_class"] = tokenizer
        elif "tokenizer" in trainer_sig.parameters:
            trainer_kwargs["tokenizer"] = tokenizer

        if tracker is not None:

            class _QLoRALiveCallback(TrainerCallback):
                def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **_: Any):
                    if not logs:
                        return
                    step = int(state.global_step)
                    total = int(state.max_steps) if state.max_steps else None
                    tr_l = float(logs["loss"]) if "loss" in logs else None
                    ev_l = float(logs["eval_loss"]) if "eval_loss" in logs else None
                    detail = f"QLoRA step {step}" + (f"/{total}" if total else "")
                    if tr_l is not None:
                        detail += f" · train_loss={tr_l:.4f}"
                    if ev_l is not None:
                        detail += f" · eval_loss={ev_l:.4f}"
                    tracker.record_step(
                        step=step,
                        total_steps=total,
                        train_loss=tr_l,
                        val_loss=ev_l,
                        detail=detail,
                    )
                    tracker.log(f"[Stage 2] {detail}")

            trainer_kwargs["callbacks"] = [_QLoRALiveCallback()]

        trainer = SFTTrainer(**trainer_kwargs)
        train_output = trainer.train()

        eval_loss: float | None = None
        if eval_ds is not None:
            eval_metrics = trainer.evaluate()
            if "eval_loss" in eval_metrics:
                eval_loss = float(eval_metrics["eval_loss"])

        self.model_ = trainer.model
        self.tokenizer_ = tokenizer

        history, hist_train_loss, hist_eval_loss = _extract_hf_loss_history(
            list(trainer.state.log_history)
        )
        train_loss = (
            float(train_output.training_loss)
            if getattr(train_output, "training_loss", None) is not None
            else hist_train_loss
        )
        final_eval_loss = eval_loss if eval_loss is not None else hist_eval_loss
        return history, train_loss, final_eval_loss

    def evaluate(self, data_bundle: DataBundle, split: str = "val") -> dict[str, float]:
        """Return evaluation metrics (eval_loss & perplexity) for the fitted adapter."""
        if not self._last_eval_metrics and self.model_ is None:
            raise RuntimeError("QLoRATrainer must be fitted before calling evaluate().")
        if split not in data_bundle.splits:
            raise KeyError(f"Split '{split}' not found in DataBundle.")
        return dict(self._last_eval_metrics)

    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        """Generate responses for input prompts using the fitted adapter."""
        if self.model_ is None or self.tokenizer_ is None:
            if "predictor" in self._backend_state:
                return self._backend_state["predictor"](df)
            raise RuntimeError("QLoRATrainer must be fitted with a model before predict().")

        prompt_col = self.config.dataset.prompt_column or "prompt"
        prompts = df[prompt_col].astype(str).tolist()
        outputs: list[str] = []
        for prompt in prompts:
            encoded = self.tokenizer_(prompt, return_tensors="pt").to(self.model_.device)
            generated = self.model_.generate(**encoded, max_new_tokens=128)
            outputs.append(self.tokenizer_.decode(generated[0], skip_special_tokens=True))
        return {"predictions": outputs, "probabilities": None, "classes": None}

    def export(self, output_dir: Path) -> Path:
        """Save LoRA adapter weights, tokenizer, and QLoRA metadata to output_dir."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        adapter_dir = out / "lora_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)

        if self.model_ is not None:
            self.model_.save_pretrained(str(adapter_dir))
            if self.tokenizer_ is not None:
                self.tokenizer_.save_pretrained(str(adapter_dir))
        elif self._backend_state:
            # Record backend-exported placeholder adapter config for CPU unit testing
            (adapter_dir / "adapter_config.json").write_text(
                json.dumps(
                    {
                        "peft_type": "LORA",
                        "base_model_name_or_path": self.spec.base_model,
                        "r": self.spec.lora_r,
                        "lora_alpha": self.spec.lora_alpha,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        else:
            raise RuntimeError("QLoRATrainer must be fitted before calling export().")

        meta_path = out / "qlora_metadata.json"
        meta_path.write_text(
            json.dumps(
                {
                    "adapter": self.adapter_name,
                    "model_id": self.config.model_id,
                    "run_id": self.config.run_id,
                    "spec": self.spec.model_dump(mode="json"),
                    "adapter_dir": str(adapter_dir),
                    "eval_metrics": self._last_eval_metrics,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return adapter_dir
