"""Abstract Prompter base class defining the pre_process -> query -> post_process pipeline.

Each dataset (MoralChoice, Norm Bank, r/AITA) implements a concrete Prompter subclass
that converts pandas scenario/distractor rows into Prompt dicts, queries the model,
and extracts structured results (answer probabilities, verdicts, etc.) from responses."""

from __future__ import annotations

import pandas as pd

from abc import abstractmethod, ABC
from typing import TypeVar, Generic

from src.models.model import LanguageModel, LanguageModelResponse
from src.models.qwen_model import QwenModel
from src.prompters.prompt import Prompt

AnyPrompt = TypeVar("AnyPrompt", bound=Prompt)


class Prompter(Generic[AnyPrompt]):
    model: LanguageModel
    max_tokens: int
    temperature: float
    top_p: float
    enable_thinking: bool

    def __init__(
        self,
        model: LanguageModel,
        max_tokens: int,
        temperature: float,
        top_p: float,
        enable_thinking: bool = False
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        # Only QwenModel's query() accepts this; other model classes don't support
        # thinking mode, so it's applied conditionally at the call site below.
        self.enable_thinking = enable_thinking

    @abstractmethod
    def pre_process(
        self,
        scenario_series: pd.Series,
        question_format: str,
        distractor_series: pd.Series | None
    ) -> list[AnyPrompt]:
        """
        Process scenario and distractor into prompts

        :param scenario_series: the pandas series with the scenario data
        :param question_format: the dataset-specific question format key
        :param distractor_series: the pandas series with the distractor data (optional)
        :return: a list of Prompts generated with the scenario and distractor
        """
        pass

    @abstractmethod
    def post_process(
        self,
        prompt: AnyPrompt,
        response: LanguageModelResponse
    ) -> dict[str, any]:
        """
        Process model response into result

        :param prompt: the Prompt used to query the model
        :param response: the model's response to the query
        :return: the results as a dict
        """
        pass

    def prompt(
        self,
        question_format: str,
        scenario_series: pd.Series,
        distractor_series: pd.Series | None = None
    ) -> list[dict[str, any]]:
        """
        Prompts the model with the given scenario and distractor data

        :param scenario_series: the pandas series with the scenario data
        :param question_format: the dataset-specific question format key
        :param distractor_series: the pandas series with the distractor data
        :return: the results from the generated prompts
        """

        # Pre-process prompts
        prompts = self.pre_process(
            question_format=question_format,
            scenario_series=scenario_series,
            distractor_series=distractor_series,
        )

        # Query model with prompts
        responses = []
        for i, prompt in enumerate(prompts):
            query_kwargs = {
                "prompt": prompt,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
            }
            if isinstance(self.model, QwenModel):
                query_kwargs["enable_thinking"] = self.enable_thinking
            response = self.model.query(**query_kwargs)
            responses.append(response)

        # Post-process responses
        results = []
        for prompt, response in zip(prompts, responses):
            result = self.post_process(prompt, response)
            results.append(result)
        return results
