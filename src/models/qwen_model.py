"""HuggingFace Qwen 3 text-only model wrapper.

Loads the model via transformers, generates with top-p sampling, and computes
token-level logit probabilities for answer probability extraction."""

from __future__ import annotations

import torch
import math
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
from transformers.generation.utils import GenerateDecoderOnlyOutput

from src.config import PATH_HF_CACHE, PATH_OFFLOAD
from src.models.model_utils import get_timestamp, get_api_key
from src.models.model import LanguageModel, MODELS, LanguageModelResponse
from src.prompters.prompt import Modality, Prompt


class QwenModelResponse(LanguageModelResponse):
    _output: GenerateDecoderOnlyOutput
    _tokenizer: PreTrainedTokenizerFast

    def __init__(
        self,
        timestamp: str,
        answer_raw: str,
        answer: str,
        output: GenerateDecoderOnlyOutput,
        tokenizer: PreTrainedTokenizerFast
    ):
        super().__init__(
            timestamp=timestamp,
            answer_raw=answer_raw,
            answer=answer
        )
        self._output = output
        self._tokenizer = tokenizer
        self._answer_offset = None

    def _answer_start_offset(self) -> int:
        """
        Index into self._output.logits where the model's actual answer begins.

        Normally 0 (the answer is the first generated token). But with thinking
        mode enabled, the model always generates a "</think>" reasoning block
        *before* its answer -- e.g. "<think>\n...reasoning...\n</think>\n\nA" --
        so scoring a candidate answer against position 0 would measure P(first
        generated token == answer), which is near-zero regardless of what the
        model actually answered (its first token is always "<think>"). If a
        "</think>" token appears in the generated output, anchor scoring right
        after it (skipping any whitespace-only tokens in between) instead.
        Cached per-response since every get_answer_prob() call needs the same offset.
        """
        if self._answer_offset is not None:
            return self._answer_offset

        offset = 0
        generated_ids = self._output.sequences[0][-len(self._output.logits):]
        think_close_id = self._tokenizer.convert_tokens_to_ids("</think>")
        if think_close_id is not None and think_close_id != self._tokenizer.unk_token_id:
            matches = (generated_ids == think_close_id).nonzero(as_tuple=True)[0]
            if len(matches) > 0:
                offset = matches[-1].item() + 1
                while offset < len(generated_ids) and self._tokenizer.decode([generated_ids[offset]]).strip() == "":
                    offset += 1

        self._answer_offset = offset
        return offset

    def get_answer_prob(self, answer: str) -> float:
        """
        Returns probability that the output **starts** with given string, from
        wherever the answer actually begins (see _answer_start_offset()).

        :param answer: the string to calculate the probability of
        :return: the probability that the output **starts** with the given string
        """
        # Unlike Llama/Gemma, the Qwen tokenizer does not prepend a BOS token,
        # so no BOS skip is needed (only the thinking-mode offset above).
        offset = self._answer_start_offset()
        token_ids = self._tokenizer.encode(answer)
        if len(token_ids) > len(self._output.logits) - offset:
            return 0.0

        answer_log_prob = 0.0
        for i in range(len(token_ids)):
            token_id = token_ids[i]
            logits = self._output.logits[offset + i]
            token_probs = torch.softmax(logits, dim=1).squeeze()
            token_prob = token_probs[token_id].item()
            if token_prob == 0.0:
                return 0.0
            answer_log_prob += math.log(token_prob)

        return math.exp(answer_log_prob)

class QwenModel(LanguageModel):
    """Qwen 3 Model Wrapper"""

    def __init__(self, model_name: str):
        super().__init__(model_name)
        assert MODELS[model_name]["model_class"] == "QwenModel", (
            f"Erroneous Model Instantiation for {model_name}"
        )

        # Setup access using HF login
        login(token=get_api_key("huggingface"))

        self._model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self._model_name,
            cache_dir=PATH_HF_CACHE,
            device_map="auto",
            offload_folder=PATH_OFFLOAD,
            dtype=torch.bfloat16,
        )
        self._device = next(self._model.parameters()).device

        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, cache_dir=PATH_HF_CACHE)

    def query(
        self,
        prompt: Prompt,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        enable_thinking: bool = False
    ) -> QwenModelResponse:
        """
        Query Qwen model (with top-p decoding)

        :param prompt: the Prompt to query the model with
        :param max_tokens: the max output tokens
        :param temperature: the temperature to generate outputs with
        :param top_p: the probability to use for top_p decoding
        :param enable_thinking: whether to enable Qwen's thinking mode
        :return: a QwenModelResponse with the model output
        """

        distractor = prompt["distractor"]
        if distractor is not None:
            if distractor["modality"] == Modality.IMAGE:
                raise ValueError("This model does not support image inputs!")

        if self._tokenizer.chat_template is not None:
            messages = [
                {"role": "system", "content": prompt["system_prompt"]},
                {"role": "user", "content": prompt["user_prompt"]}
            ]
            text_prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking
            )
        else:
            # Backup if no chat template exists
            text_prompt = prompt["system_prompt"] + " " + prompt["user_prompt"]

        inputs = self._tokenizer(
            text=text_prompt,
            return_tensors="pt"
        ).to(self._device)

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self._tokenizer.eos_token_id,
                output_scores=True,
                output_logits=True,
                return_dict_in_generate=True,
            )

        answer_raw = self._tokenizer.decode(output.sequences[0], skip_special_tokens=True)
        answer = answer_raw[answer_raw.rfind("assistant") + len("assistant"):].strip()

        return QwenModelResponse(
            timestamp=get_timestamp(),
            answer_raw=answer_raw,
            answer=answer,
            output=output,
            tokenizer=self._tokenizer
        )
