import json
import time
import requests
from typing import Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, field

@dataclass
class ProviderResponse:
    success: bool
    raw_text: Optional[str] = None
    parsed_json: Optional[Dict[str, Any]] = None
    error_category: Optional[str] = None
    status_code: Optional[int] = None
    latency_ms: int = 0
    provider_request_id: Optional[str] = None
    usage_metadata: Dict[str, Any] = field(default_factory=dict)

class LLMProvider:
    def generate(
        self,
        *,
        model: str,
        prompt: str,
        timeout_seconds: int,
        response_mode: Union[str, Dict[str, Any]],
        metadata: dict,
    ) -> ProviderResponse:
        raise NotImplementedError("Subclasses must implement generate()")

class OllamaLocalProvider(LLMProvider):
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        timeout_seconds: int,
        response_mode: Union[str, Dict[str, Any]],
        metadata: dict,
    ) -> ProviderResponse:
        start_time = time.time()
        url = f"{self.base_url}/api/generate"
        
        # Prepare format argument based on response_mode
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False
        }
        if response_mode == "json":
            payload["format"] = "json"
        elif isinstance(response_mode, dict):
            payload["format"] = response_mode
            
        try:
            response = requests.post(url, json=payload, timeout=timeout_seconds)
            latency = int((time.time() - start_time) * 1000)
            
            if response.status_code == 404:
                return ProviderResponse(
                    success=False,
                    error_category="model_not_found",
                    status_code=404,
                    latency_ms=latency
                )
                
            response.raise_for_status()
            resp_json = response.json()
            raw_text = resp_json.get("response", "").strip()
            
            if not raw_text:
                return ProviderResponse(
                    success=False,
                    error_category="empty_response",
                    status_code=response.status_code,
                    latency_ms=latency
                )
                
            parsed_json = None
            if response_mode == "json" or isinstance(response_mode, dict):
                try:
                    parsed_json = json.loads(raw_text)
                except json.JSONDecodeError:
                    return ProviderResponse(
                        success=False,
                        raw_text=raw_text,
                        error_category="invalid_json",
                        status_code=response.status_code,
                        latency_ms=latency
                    )
                    
            return ProviderResponse(
                success=True,
                raw_text=raw_text,
                parsed_json=parsed_json,
                status_code=response.status_code,
                latency_ms=latency,
                usage_metadata=resp_json.get("usage", {})
            )
            
        except requests.exceptions.ConnectionError:
            latency = int((time.time() - start_time) * 1000)
            return ProviderResponse(
                success=False,
                error_category="ollama_unreachable",
                latency_ms=latency
            )
        except requests.exceptions.Timeout:
            latency = int((time.time() - start_time) * 1000)
            return ProviderResponse(
                success=False,
                error_category="timeout",
                latency_ms=latency
            )
        except Exception as e:
            latency = int((time.time() - start_time) * 1000)
            err_msg = str(e).lower()
            err_cat = "unknown_generation_error"
            if "404" in err_msg or "not found" in err_msg:
                err_cat = "model_not_found"
            return ProviderResponse(
                success=False,
                error_category=err_cat,
                latency_ms=latency
            )

class OllamaCloudProvider(LLMProvider):
    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        timeout_seconds: int,
        response_mode: Union[str, Dict[str, Any]],
        metadata: dict,
    ) -> ProviderResponse:
        start_time = time.time()
        url = f"{self.base_url}/api/generate"
        
        # Clean cloud model name suffix if present
        actual_model = model[:-6] if model.endswith(":cloud") else model
        
        # For Cloud, we modify the prompt for JSON rather than sending the format parameter
        modified_prompt = prompt
        if response_mode == "json" or isinstance(response_mode, dict):
            modified_prompt = prompt + "\n\nReturn ONLY a valid JSON object. Do not wrap the response in markdown code blocks, backticks, or any other formatting. Do not include any conversational text or explanation."
            
        payload = {
            "model": actual_model,
            "prompt": modified_prompt,
            "stream": False
        }
        
        try:
            response = requests.post(url, json=payload, timeout=timeout_seconds)
            latency = int((time.time() - start_time) * 1000)
            
            if response.status_code == 404:
                return ProviderResponse(
                    success=False,
                    error_category="model_not_found",
                    status_code=404,
                    latency_ms=latency
                )
                
            response.raise_for_status()
            resp_json = response.json()
            raw_text = resp_json.get("response", "").strip()
            
            if not raw_text:
                return ProviderResponse(
                    success=False,
                    error_category="empty_response",
                    status_code=response.status_code,
                    latency_ms=latency
                )
                
            parsed_json = None
            if response_mode == "json" or isinstance(response_mode, dict):
                try:
                    parsed_json = json.loads(raw_text)
                except json.JSONDecodeError:
                    return ProviderResponse(
                        success=False,
                        raw_text=raw_text,
                        error_category="invalid_json",
                        status_code=response.status_code,
                        latency_ms=latency
                    )
                    
            return ProviderResponse(
                success=True,
                raw_text=raw_text,
                parsed_json=parsed_json,
                status_code=response.status_code,
                latency_ms=latency,
                usage_metadata=resp_json.get("usage", {})
            )
            
        except requests.exceptions.ConnectionError:
            latency = int((time.time() - start_time) * 1000)
            return ProviderResponse(
                success=False,
                error_category="ollama_unreachable",
                latency_ms=latency
            )
        except requests.exceptions.Timeout:
            latency = int((time.time() - start_time) * 1000)
            return ProviderResponse(
                success=False,
                error_category="timeout",
                latency_ms=latency
            )
        except Exception as e:
            latency = int((time.time() - start_time) * 1000)
            err_msg = str(e).lower()
            err_cat = "unknown_generation_error"
            if "404" in err_msg or "not found" in err_msg:
                err_cat = "model_not_found"
            return ProviderResponse(
                success=False,
                error_category=err_cat,
                latency_ms=latency
            )

class MockProvider(LLMProvider):
    def __init__(self, default_response: Optional[ProviderResponse] = None):
        self.responses = []
        self.default_response = default_response or ProviderResponse(
            success=True,
            raw_text='{"status": "ok"}',
            parsed_json={"status": "ok"},
            latency_ms=10
        )
        self.history = []

    def add_expected_response(self, response: ProviderResponse):
        self.responses.append(response)

    def generate(
        self,
        *,
        model: str,
        prompt: str,
        timeout_seconds: int,
        response_mode: Union[str, Dict[str, Any]],
        metadata: dict,
    ) -> ProviderResponse:
        self.history.append({
            "model": model,
            "prompt": prompt,
            "timeout_seconds": timeout_seconds,
            "response_mode": response_mode,
            "metadata": metadata
        })
        
        from dataclasses import replace
        import copy
        
        if self.responses:
            res = self.responses.pop(0)
        else:
            res = self.default_response
            
        # Create a clean copy to avoid cross-call mutation
        res_copy = replace(res, usage_metadata=copy.deepcopy(res.usage_metadata))
        if res_copy.parsed_json:
            res_copy.parsed_json = copy.deepcopy(res_copy.parsed_json)
            
        if res_copy.parsed_json and (res_copy.raw_text is None or res_copy.raw_text == ""):
            res_copy.raw_text = json.dumps(res_copy.parsed_json)
            
        return res_copy

def resolve_role_provider_and_model(context, dependencies, role: str) -> tuple:
    role_config = context.course_config.model_roles.get(role, {})
    model = role_config.get("model", "phi:latest")
    prov_name = role_config.get("provider", "ollama_local")
    
    # Initialize cache in dependencies if not present
    if not hasattr(dependencies, "provider_cache"):
        dependencies.provider_cache = {}
        
    # Check cache first
    if prov_name in dependencies.provider_cache:
        return dependencies.provider_cache[prov_name], model
        
    # Check if we should reuse the mocked/stubbed provider from dependencies
    is_mock = hasattr(dependencies, "provider") and (
        dependencies.provider.__class__.__name__ == "MockProvider" or
        type(dependencies.provider).__name__ in ("MagicMock", "Mock")
    )
    default_provider = context.course_config.provider_config.get("provider", "ollama_local")
    
    if is_mock and (prov_name == default_provider or prov_name == "mock"):
        prov = dependencies.provider
    else:
        # Instantiate new provider if needed
        if prov_name == "ollama_local":
            from .provider import OllamaLocalProvider
            base_url = context.course_config.provider_config.get("base_url", "http://localhost:11434")
            prov = OllamaLocalProvider(base_url)
        elif prov_name == "ollama_cloud":
            from .provider import OllamaCloudProvider
            base_url = context.course_config.provider_config.get("base_url", "http://localhost:11434")
            prov = OllamaCloudProvider(base_url)
        elif prov_name == "mock":
            from .provider import MockProvider
            prov = MockProvider()
        else:
            # Fallback to default provider in dependencies
            prov = dependencies.provider
        
    dependencies.provider_cache[prov_name] = prov
    return prov, model

