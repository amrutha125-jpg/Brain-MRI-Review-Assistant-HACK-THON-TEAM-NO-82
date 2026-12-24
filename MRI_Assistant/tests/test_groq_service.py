import os
import unittest
from unittest.mock import Mock, patch

import requests

from groq_service import (
    AI_REPORT_DISCLAIMER,
    DEFAULT_GROQ_MODEL,
    GROQ_CHAT_COMPLETIONS_URL,
    GroqAuthenticationError,
    GroqBadRequestError,
    GroqConnectionError,
    GroqModelNotFoundError,
    GroqRateLimitError,
    GroqResponseError,
    GroqServerError,
    MissingGroqAPIKeyError,
    generate_explanation,
)


VALID_EXPLANATION = f"""\
1. Report Overview
This is an educational explanation of an image-classification output.
2. AI Model Prediction
The model category is Glioma; this is not a clinical diagnosis.
3. Explanation of the Predicted Category
Glioma is a broad classification category.
4. General Educational Information
The category alone does not establish a finding.
5. What the ML Classification Means
It is a model output and not a radiologist's interpretation.
6. Model Limitations and Uncertainty
No image findings or scan-specific confidence were supplied.
7. Recommended Next Step
Ask a qualified radiologist to review the MRI.
8. Medical Disclaimer
{AI_REPORT_DISCLAIMER}
"""


def mock_response(status_code=200, content=VALID_EXPLANATION, finish_reason="stop"):
    response = Mock()
    response.status_code = status_code
    response.json.return_value = {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"content": content},
            }
        ]
    }
    return response


class GroqServiceTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ,
            {"GROQ_API_KEY": "test-key-not-a-real-secret", "GROQ_MODEL": "groq-test"},
            clear=False,
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def generate(self, **overrides):
        details = {
            "filename": "Patient_Name_12345.jpg",
            "predicted_class": "glioma",
            "analyzed_at": "2025-01-02 03:04:05",
            "model_metrics": {"accuracy": 0.91, "f1_macro": 0.88},
        }
        details.update(overrides)
        return generate_explanation(**details)

    def test_missing_api_key_is_reported_without_request(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}), patch(
            "groq_service.requests.post"
        ) as post:
            with self.assertRaises(MissingGroqAPIKeyError):
                self.generate()
        post.assert_not_called()

    def test_chat_completion_uses_anonymized_metadata_and_returns_explanation(self):
        response = mock_response()
        with patch("groq_service.requests.post", return_value=response) as post:
            explanation = self.generate()

        self.assertIn("Report Overview", explanation)
        self.assertEqual(
            post.call_args.args[0],
            GROQ_CHAT_COMPLETIONS_URL,
        )
        self.assertEqual(
            GROQ_CHAT_COMPLETIONS_URL,
            "https://api.groq.com/openai/v1/chat/completions",
        )
        request = post.call_args.kwargs
        self.assertEqual(request["json"]["model"], "groq-test")
        self.assertEqual(
            request["headers"]["Authorization"],
            "Bearer test-key-not-a-real-secret",
        )
        user_content = request["json"]["messages"][1]["content"]
        self.assertIn("uploaded_mri_scan.jpg", user_content)
        self.assertNotIn("Patient_Name_12345", user_content)
        self.assertNotIn("image_bytes", user_content)
        self.assertNotIn("model_confidence", user_content)
        self.assertIn("accuracy", user_content)

    def test_available_confidence_is_passed_without_invention(self):
        response = mock_response()
        with patch("groq_service.requests.post", return_value=response) as post:
            self.generate(model_confidence=0.73)

        user_content = post.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertIn('"model_confidence": 0.73', user_content)

    def test_invalid_key_and_rate_limit_have_specific_errors(self):
        for response, error_type in (
            (mock_response(status_code=401), GroqAuthenticationError),
            (mock_response(status_code=429), GroqRateLimitError),
        ):
            with self.subTest(error_type=error_type), patch(
                "groq_service.requests.post", return_value=response
            ):
                with self.assertRaises(error_type):
                    self.generate()

    def test_bad_request_not_found_and_server_errors_are_specific(self):
        for status_code, error_type in (
            (400, GroqBadRequestError),
            (404, GroqModelNotFoundError),
            (500, GroqServerError),
        ):
            with self.subTest(status_code=status_code), patch(
                "groq_service.requests.post",
                return_value=mock_response(status_code=status_code),
            ):
                with self.assertRaises(error_type):
                    self.generate()

    def test_timeout_and_connection_failure_are_reported(self):
        for failure in (requests.Timeout(), requests.ConnectionError()):
            with self.subTest(failure=type(failure).__name__), patch(
                "groq_service.requests.post", side_effect=failure
            ):
                with self.assertRaises(GroqConnectionError):
                    self.generate()

    def test_incomplete_or_truncated_response_is_rejected(self):
        incomplete = VALID_EXPLANATION.replace(
            "6. Model Limitations and Uncertainty", "6. Uncertainty"
        )
        for response in (
            mock_response(content=incomplete),
            mock_response(finish_reason="length"),
        ):
            with self.subTest(response=response.json.return_value), patch(
                "groq_service.requests.post", return_value=response
            ):
                with self.assertRaises(GroqResponseError):
                    self.generate()

    def test_default_model_is_the_configured_groq_model(self):
        self.assertEqual(DEFAULT_GROQ_MODEL, "openai/gpt-oss-120b")
        response = mock_response()
        with patch.dict(os.environ, {"GROQ_MODEL": ""}), patch(
            "groq_service.requests.post", return_value=response
        ) as post:
            self.generate()

        self.assertEqual(post.call_args.kwargs["json"]["model"], DEFAULT_GROQ_MODEL)


if __name__ == "__main__":
    unittest.main()
