import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call

import httpx
from openai import APIConnectionError, APIStatusError, AuthenticationError, BadRequestError, InternalServerError

from retrievers import get_embedding_openai


def api_error(error_type, status, message, code=None, kind="invalid_request_error", headers=None):
    request = httpx.Request("POST", "https://example.invalid/v1/embeddings")
    response = httpx.Response(status, request=request, headers=headers)
    return error_type(
        message, response=response, body={"message": message, "code": code, "type": kind}
    )


class OpenAIEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.create = Mock()
        self.client = SimpleNamespace(embeddings=SimpleNamespace(create=self.create))
        self.tokenizer = Mock(encode=Mock(side_effect=list), decode=Mock(side_effect="".join))
        self.response = SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0])])

    def test_permanent_errors_propagate_without_shortening_or_retry(self):
        errors = [
            api_error(AuthenticationError, 401, "Unrecognized credentials"),
            api_error(BadRequestError, 400, "Invalid model"),
            api_error(BadRequestError, 400, "Invalid input: This model's maximum context length is 8192 tokens"),
            api_error(InternalServerError, 503, "Explicitly decline retry", headers={"x-should-retry": "false"}),
            api_error(APIStatusError, 429, "Quota exhausted", code="insufficient_quota"),
            RuntimeError("Unexpected local failure"),
        ]
        for error in errors:
            with self.subTest(error=error):
                self.create.reset_mock(side_effect=True)
                self.tokenizer.reset_mock()
                self.create.side_effect = error

                with self.assertRaises(type(error)) as raised:
                    get_embedding_openai(["short"], self.client, self.tokenizer)

                self.assertIs(raised.exception, error)
                self.create.assert_called_once_with(input=['"short"'], model="text-embedding-3-large")
                self.tokenizer.encode.assert_not_called()

    def test_recognized_token_limits_retry_with_shorter_text(self):
        errors = [
            api_error(BadRequestError, 400, "This model's maximum context length is 8192 tokens"),
            api_error(BadRequestError, 400, "Input too long", code="context_length_exceeded"),
            api_error(BadRequestError, 400, "Too many tokens", kind="max_tokens_per_request"),
        ]
        text = "a" * 5900
        serialized = json.dumps(text)
        for error in errors:
            with self.subTest(error=error):
                self.create.reset_mock(side_effect=True)
                self.create.side_effect = [error, self.response]

                self.assertEqual(get_embedding_openai([text], self.client, self.tokenizer), [[1.0, 0.0]])

                self.assertEqual(
                    self.create.call_args_list,
                    [
                        call(input=[serialized], model="text-embedding-3-large"),
                        call(input=[serialized[:5500]], model="text-embedding-3-large"),
                    ],
                )

    def test_exhausted_length_retries_raise_the_last_error(self):
        errors = [
            api_error(BadRequestError, 400, f"Token limit exceeded on call {i}", code="max_tokens_per_request")
            for i in range(5)
        ]
        self.create.side_effect = errors

        with self.assertRaises(BadRequestError) as raised:
            get_embedding_openai(["a" * 5900], self.client, self.tokenizer)

        self.assertIs(raised.exception, errors[-1])
        self.assertEqual(
            [len(attempt.kwargs["input"][0]) for attempt in self.create.call_args_list],
            [5902, 5500, 5000, 4500, 4000],
        )

    def test_transient_errors_retry_the_original_payload(self):
        errors = [
            api_error(InternalServerError, 503, "Service unavailable"),
            api_error(APIStatusError, 408, "Request timed out"),
            api_error(APIStatusError, 409, "Lock timed out"),
            api_error(APIStatusError, 429, "Rate limited", code="rate_limit_exceeded"),
            APIConnectionError(request=httpx.Request("POST", "https://example.invalid/v1/embeddings")),
        ]
        for error in errors:
            with self.subTest(error=error):
                self.create.reset_mock(side_effect=True)
                self.tokenizer.reset_mock()
                self.create.side_effect = [error, self.response]
                serialized = json.dumps("a" * 5900)

                self.assertEqual(get_embedding_openai(["a" * 5900], self.client, self.tokenizer), [[1.0, 0.0]])

                self.assertEqual(
                    self.create.call_args_list, [call(input=[serialized], model="text-embedding-3-large")] * 2
                )
                self.tokenizer.encode.assert_not_called()

    def test_exhausted_transient_retries_raise_the_last_error(self):
        errors = [api_error(InternalServerError, 503, f"Unavailable on attempt {i}") for i in range(5)]
        self.create.side_effect = errors

        with self.assertRaises(InternalServerError) as raised:
            get_embedding_openai(["short"], self.client, self.tokenizer)

        self.assertIs(raised.exception, errors[-1])
        self.assertEqual(self.create.call_count, 5)
        self.tokenizer.encode.assert_not_called()

    def test_aggregate_limit_fails_immediately_if_no_threshold_changes_payload(self):
        error = api_error(BadRequestError, 400, "Too many tokens", code="max_tokens_per_request")
        self.create.side_effect = error
        documents = ["a" * 300] * 1024

        with self.assertRaises(BadRequestError) as raised:
            get_embedding_openai(documents, self.client, self.tokenizer)

        self.assertIs(raised.exception, error)
        self.create.assert_called_once_with(
            input=[json.dumps(text) for text in documents], model="text-embedding-3-large"
        )

    def test_length_retry_skips_unchanged_payload_and_recovers_at_lower_threshold(self):
        error = api_error(BadRequestError, 400, "Input too long", code="context_length_exceeded")
        self.create.side_effect = [error, self.response]
        text = "a" * 5200
        serialized = json.dumps(text)

        self.assertEqual(get_embedding_openai([text], self.client, self.tokenizer), [[1.0, 0.0]])

        self.assertEqual(
            self.create.call_args_list,
            [
                call(input=[serialized], model="text-embedding-3-large"),
                call(input=[serialized[:5000]], model="text-embedding-3-large"),
            ],
        )

    def test_success_preserves_the_request_and_embedding(self):
        self.create.return_value = self.response

        self.assertEqual(
            get_embedding_openai(["a\nb"], self.client, self.tokenizer, model="test-model"),
            [[1.0, 0.0]],
        )

        self.create.assert_called_once_with(input=['"a b"'], model="test-model")
        self.tokenizer.encode.assert_not_called()
