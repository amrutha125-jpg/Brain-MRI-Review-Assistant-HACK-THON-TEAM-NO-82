"""Optional Groq Chat Completions integration for educational MRI reports."""
import json
import math
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"), override=False)

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
REQUEST_TIMEOUT_SECONDS = 45
AI_REPORT_DISCLAIMER = (
    "This AI-generated report is for educational purposes only and is not a medical "
    "diagnosis. Please consult a qualified radiologist."
)

_REQUIRED_SECTIONS = (
    "Report Overview",
    "AI Model Prediction",
    "Explanation of the Predicted Category",
    "General Educational Information",
    "What the ML Classification Means",
    "Model Limitations and Uncertainty",
    "Recommended Next Step",
    "Medical Disclaimer",
)
_METRIC_NAMES = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
_CLASSIFICATION_INFORMATION = {
    "glioma": (
        "Glioma is a broad term for a group of growths that originate in glial "
        "cells. This general description does not establish that a scan contains "
        "a glioma."
    ),
    "meningioma": (
        "Meningioma is a term for a growth arising from the meninges, the membranes "
        "surrounding the brain and spinal cord. This general description does not "
        "establish that a scan contains a meningioma."
    ),
    "notumor": (
        "No Tumor is a classification label used by this image-classification "
        "system. That label does not rule out abnormalities or replace a "
        "radiologist's interpretation."
    ),
    "pituitary": (
        "The pituitary gland is a small gland at the base of the brain. The "
        "Pituitary label is a model category and does not establish a pituitary "
        "finding or diagnosis."
    ),
}


class GroqServiceError(RuntimeError):
    """Base class for safe, user-facing Groq integration errors."""


class MissingGroqAPIKeyError(GroqServiceError):
    """Raised when the Groq API key is not configured."""


class GroqAuthenticationError(GroqServiceError):
    """Raised when Groq rejects the configured API key."""


class GroqBadRequestError(GroqServiceError):
    """Raised when Groq rejects the request payload."""


class GroqModelNotFoundError(GroqServiceError):
    """Raised when the model or endpoint is unavailable to this account."""


class GroqRateLimitError(GroqServiceError):
    """Raised when the Groq API rate limit is reached."""


class GroqServerError(GroqServiceError):
    """Raised when Groq returns a server-side error."""


class GroqConnectionError(GroqServiceError):
    """Raised when Groq cannot be reached or the request times out."""


class GroqResponseError(GroqServiceError):
    """Raised when Groq returns an unusable or incomplete explanation."""


def is_groq_api_key_configured():
    """Return whether an API key is available without exposing its value."""
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def _safe_upload_filename(filename):
    extension = Path(str(filename)).suffix.lower()
    if extension not in {".jpg", ".jpeg", ".png"}:
        extension = ""
    return f"uploaded_mri_scan{extension}"


def _safe_model_metrics(model_metrics):
    if not isinstance(model_metrics, dict):
        return {}
    safe_metrics = {}
    for name in _METRIC_NAMES:
        value = model_metrics.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
            if math.isfinite(number) and 0 <= number <= 1:
                safe_metrics[name] = round(number, 4)
    return safe_metrics


def _build_case_details(
    filename,
    predicted_class,
    analyzed_at,
    model_metrics=None,
    model_confidence=None,
):
    class_label = str(predicted_class).strip()
    class_key = class_label.lower().replace(" ", "").replace("_", "").replace("-", "")
    details = {
        "uploaded_image_filename": _safe_upload_filename(filename),
        "ml_predicted_class": class_label,
        "analysis_timestamp": str(analyzed_at),
        "classification_information": _CLASSIFICATION_INFORMATION.get(
            class_key,
            "No additional category information is available for this label.",
        ),
        "selected_model_evaluation_metrics": _safe_model_metrics(model_metrics),
        "evaluation_context": (
            "These are model-level held-out image evaluation metrics, not a "
            "confidence score or measurement for this individual scan."
        ),
    }
    if isinstance(model_confidence, (int, float)) and not isinstance(model_confidence, bool):
        confidence = float(model_confidence)
        if math.isfinite(confidence) and 0 <= confidence <= 1:
            details["model_confidence"] = confidence
    return details


def _build_messages(case_details):
    system_message = (
        "You write clear educational explanations for an experimental brain MRI "
        "image-classification prototype. You are not a clinician and must not "
        "diagnose, imply that a person definitely has or does not have a condition, "
        "or describe MRI findings. No image or patient information was provided to "
        "you. Explain only the supplied ML category and supplied general "
        "classification information. Do not invent confidence scores, measurements, "
        "patient details, scan findings, or evaluation results. Distinguish the "
        "model's image classification from clinical diagnosis. Explain any supplied "
        "evaluation metrics as model-level results, never as confidence in this "
        "scan. Use plain language, note limitations and uncertainty, recommend "
        "review by a qualified radiologist, and include the exact medical disclaimer "
        "provided below. Return all eight requested headings, in order, with useful "
        "but concise content under each."
    )
    user_message = (
        "Create a professionally structured educational explanation using only "
        "these structured details:\n"
        f"{json.dumps(case_details, ensure_ascii=True, indent=2)}\n\n"
        "Use these exact headings in order:\n"
        "1. Report Overview\n"
        "2. AI Model Prediction\n"
        "3. Explanation of the Predicted Category\n"
        "4. General Educational Information\n"
        "5. What the ML Classification Means\n"
        "6. Model Limitations and Uncertainty\n"
        "7. Recommended Next Step\n"
        "8. Medical Disclaimer\n\n"
        f"Under Medical Disclaimer, include this exact sentence: {AI_REPORT_DISCLAIMER}"
    )
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def _validate_explanation(text):
    explanation = text.strip()
    if not explanation:
        raise GroqResponseError(
            "Groq returned an empty explanation. Please try generating it again."
        )
    lowered = explanation.casefold()
    missing_sections = [
        section for section in _REQUIRED_SECTIONS if section.casefold() not in lowered
    ]
    if missing_sections:
        raise GroqResponseError(
            "Groq returned an incomplete explanation. Please try generating it again."
        )
    if AI_REPORT_DISCLAIMER.casefold() not in lowered:
        explanation = f"{explanation}\n\n{AI_REPORT_DISCLAIMER}"
    return explanation


def generate_explanation(
    *,
    filename,
    predicted_class,
    analyzed_at,
    model_metrics=None,
    model_confidence=None,
):
    """Request an educational explanation without sending the scan or its real name."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise MissingGroqAPIKeyError(
            "GROQ_API_KEY is not configured. Add it to the project .env file and restart Streamlit."
        )

    model = os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL
    case_details = _build_case_details(
        filename=filename,
        predicted_class=predicted_class,
        analyzed_at=analyzed_at,
        model_metrics=model_metrics,
        model_confidence=model_confidence,
    )
    request_body = {
        "model": model,
        "messages": _build_messages(case_details),
        "temperature": 0.1,
        "max_completion_tokens": 1400,
        "n": 1,
        "stream": False,
    }
    try:
        response = requests.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=request_body,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.Timeout as exc:
        raise GroqConnectionError(
            "The Groq request timed out. Please try again."
        ) from exc
    except requests.ConnectionError as exc:
        raise GroqConnectionError(
            "Could not connect to the Groq API. Check the network connection and try again."
        ) from exc
    except requests.RequestException as exc:
        raise GroqConnectionError(
            "The Groq request could not be completed. Please try again."
        ) from exc

    if response.status_code == 400:
        raise GroqBadRequestError(
            "Groq rejected the request (HTTP 400). Verify GROQ_MODEL and the request parameters."
        )
    if response.status_code in (401, 403):
        raise GroqAuthenticationError(
            "The Groq API rejected the configured key. Check GROQ_API_KEY."
        )
    if response.status_code == 404:
        raise GroqModelNotFoundError(
            "Groq returned HTTP 404. The model may be retired or unavailable to this account; check GROQ_MODEL."
        )
    if response.status_code == 429:
        raise GroqRateLimitError(
            "The Groq API rate limit was reached. Please wait and try again."
        )
    if 500 <= response.status_code < 600:
        raise GroqServerError(
            f"Groq returned HTTP {response.status_code}. Please retry shortly."
        )
    if response.status_code < 200 or response.status_code >= 300:
        raise GroqServiceError(
            f"The Groq API returned HTTP {response.status_code}. "
            "Check the API endpoint and request configuration."
        )

    try:
        response_data = response.json()
    except ValueError as exc:
        raise GroqResponseError(
            "Groq returned an unreadable response. Please try again."
        ) from exc

    choices = response_data.get("choices") if isinstance(response_data, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise GroqResponseError(
            "Groq returned an incomplete response. Please try again."
        )
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise GroqResponseError(
            "Groq's explanation was cut short. Please try generating it again."
        )
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise GroqResponseError(
            "Groq returned an incomplete explanation. Please try again."
        )
    return _validate_explanation(content)
