import os
from threading import Condition, Lock
from time import monotonic, perf_counter
from typing import List, Optional
import requests
from dotenv import load_dotenv

from mlp_sdk.abstract import Task
from mlp_sdk.hosting.host import host_mlp_cloud
from mlp_sdk.transport.MlpServiceSDK import MlpServiceSDK
from pydantic import BaseModel

from config import MODELS, THRESHOLD_MS, TIMEOUT_MS, PROMPT, TIME_FOR_RECHECK_MS

load_dotenv()

API_KEY = os.getenv("API_KEY")
if not API_KEY:
    raise RuntimeError("Ключ API отсутствует")

class PredictRequest(BaseModel):
    models: Optional[List[str]] = None

class PredictResponse(BaseModel):
    selected_models: List[str]
    rejected_models: List[str]

class SimpleActionExample(Task):
    def __init__(self, config: BaseModel, service_sdk: MlpServiceSDK):
        super().__init__(config, service_sdk)
        # Храним последний успешный результат проверки до TIME_FOR_RECHECK_MS.
        self.models_to_check = []
        self.last_result = PredictResponse(selected_models=[], rejected_models=[])
        self.last_checked_at = None
        self.recheck_interval_seconds = TIME_FOR_RECHECK_MS / 1000
        # Одновременно только один запрос может обновлять кэш.
        self._state_lock = Lock()
        self._refresh_condition = Condition(self._state_lock)
        self._refresh_in_progress = False

    def _probe_model(self, model):
        body = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": PROMPT
                }
            ]
        }
        response = requests.post(
            "https://caila.io/api/adapters/openai/chat/completions",
            headers={
                "Authorization": f"{API_KEY}",
                "Content-Type": "application/json"
            },
            json=body,
            timeout=TIMEOUT_MS / 1000
        )
        response.raise_for_status()

    def _check_models(self, models: List[str]) -> PredictResponse:
        selected_models = []
        rejected_models = []
        for model in models:
            start_time = perf_counter()
            try:
                self._probe_model(model)
                end_time = perf_counter()
                latency_ms = int((end_time - start_time) * 1000)
                if latency_ms <= THRESHOLD_MS:
                    selected_models.append(model)
                else:
                    rejected_models.append(model)
            except Exception:
                rejected_models.append(model)
        return PredictResponse(
            selected_models=selected_models,
            rejected_models=rejected_models
        )

    def _get_models(self, data: PredictRequest) -> List[str]:
        if data.models:
            return data.models
        if self.models_to_check:
            return self.models_to_check
        return MODELS

    def _cache_is_fresh(self, models: List[str]) -> bool:
        if self.last_checked_at is None:
            return False
        if self.models_to_check != models:
            return False
        return monotonic() - self.last_checked_at < self.recheck_interval_seconds

    def predict(self, data: PredictRequest, config: BaseModel) -> PredictResponse:
        models = self._get_models(data)
        with self._refresh_condition:
            while True:
                if self._cache_is_fresh(models):
                    return self.last_result
                if not self._refresh_in_progress:
                    # Этот запрос становится тем, кто обновляет кэш.
                    self._refresh_in_progress = True
                    break
                # Другой запрос уже проверяет модели, ждём его результат.
                self._refresh_condition.wait()
        try:
            # Проверяем модели вне lock, чтобы остальные запросы могли ждать.
            result = self._check_models(models)
        except Exception:
            with self._refresh_condition:
                self._refresh_in_progress = False
                self._refresh_condition.notify_all()
            raise
        with self._refresh_condition:
            self.models_to_check = models
            self.last_result = result
            self.last_checked_at = monotonic()
            self._refresh_in_progress = False
            # Будим ожидающие запросы, чтобы они взяли свежий кэш.
            self._refresh_condition.notify_all()
            return result

if __name__ == "__main__":
    host_mlp_cloud(SimpleActionExample, BaseModel())
