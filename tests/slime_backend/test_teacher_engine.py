"""Teacher engine request, alignment, failure and launch contracts."""

import copy
import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from reef.config.settings import ServiceSettings
from reef.core.errors import DeployConfigError
from reef.train.slime_backend.launch import TEACHER_URL_ENV, SlimeDeployment, teacher_options, teacher_process
from reef.train.slime_backend.objectives.distill import teacher_engine as teacher_engine_module
from reef.train.slime_backend.objectives.distill.algorithm import (
    DistillAlgorithm,
    DistillAlgorithmSettings,
    settings_from_args,
)
from reef.train.slime_backend.objectives.distill.teacher_engine import (
    TeacherEngine,
    parse_teacher_scores,
    teacher_vocab_size,
)


def settings(**kwargs):
    return DistillAlgorithmSettings(
        **{
            "teacher": "separate",
            "teacher_url": "http://teacher:30001",
            "teacher_model_path": "/models/teacher",
            "top_k": 2,
            **kwargs,
        }
    )


@pytest.fixture
def teacher_path(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3", "vocab_size": 8}))
    return str(tmp_path)


def engine_teacher(model_path):
    return TeacherEngine(url="http://teacher:30001", model_path=model_path, timeout_seconds=300.0, top_k=2)


def scores():
    return {
        "meta_info": {
            "completion_tokens": 0,
            "input_token_logprobs": [[None, 2, None], [-0.3, 3, None], [-0.5, 4, None]],
            "input_top_logprobs": [None, [[-0.3, 3, None], [-2, 5, None]], [[-0.5, 4, None], [-3, 6, None]]],
        }
    }


def test_request_scores_exact_ids_without_generation(teacher_path):
    response = httpx.Response(200, json=scores(), request=httpx.Request("POST", "http://teacher:30001/generate"))
    with (
        engine_teacher(teacher_path) as teacher,
        patch.object(teacher.client, "send", return_value=response) as sent,
    ):
        result = teacher.score([1, 2, 3, 4], 2)
    request = sent.call_args.args[0]
    body = json.loads(request.content)
    assert str(request.url) == "http://teacher:30001/generate"
    assert request.method == "POST"
    assert body["input_ids"] == [1, 2, 3, 4]
    assert body["sampling_params"]["max_new_tokens"] == 0
    assert body["logprob_start_len"] == 1
    assert result["distill_teacher_sampled_log_probs"] == [-0.3, -0.5]
    assert result["distill_teacher_topk_ids"] == [[3, 5], [4, 6]]
    assert result["distill_teacher_topk_log_probs"] == [[-0.3, -2.0], [-0.5, -3.0]]
    assert all(isinstance(value, float) for row in result["distill_teacher_topk_log_probs"] for value in row)


@pytest.mark.parametrize("change", ["missing", "shift", "nan", "topk", "duplicate", "generated", "leading"])
def test_malformed_scores_fail_instead_of_training_on_misaligned_rows(change):
    result = scores()
    meta = result["meta_info"]
    if change == "missing":
        meta["input_token_logprobs"].pop()
    elif change == "shift":
        meta["input_token_logprobs"][1][1] = 4
    elif change == "nan":
        meta["input_token_logprobs"][1][0] = float("nan")
    elif change == "topk":
        meta["input_top_logprobs"][1].pop()
    elif change == "duplicate":
        meta["input_top_logprobs"][1][1][1] = 3
    elif change == "generated":
        meta["completion_tokens"] = 1
    else:
        meta["input_token_logprobs"][0][0] = -1
    with pytest.raises(ValueError):
        parse_teacher_scores(result, [1, 2, 3, 4], 2, 2, 8)


@pytest.mark.parametrize("vocab_size", [8, 9])
def test_last_padded_vocabulary_row_is_accepted_only_as_sglang_reports_it(vocab_size):
    # The student sampled row 7 of an 8-row vocabulary; SGLang echoes that row as id 0.
    result = scores()
    result["meta_info"]["input_token_logprobs"][2][1] = 0
    if vocab_size == 8:
        parsed = parse_teacher_scores(result, [1, 2, 3, 7], 2, 2, vocab_size)
        assert parsed["distill_teacher_sampled_log_probs"] == [-0.3, -0.5]
    else:
        with pytest.raises(ValueError, match="token IDs"):
            parse_teacher_scores(result, [1, 2, 3, 7], 2, 2, vocab_size)


@pytest.mark.parametrize("nested", [False, True])
def test_vocabulary_size_comes_from_the_text_config(tmp_path, nested):
    text_config = {"model_type": "qwen3_5_text", "vocab_size": 248320}
    config = {"model_type": "qwen3_5", "text_config": text_config} if nested else text_config
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert teacher_vocab_size(str(tmp_path)) == 248320


def test_partial_teacher_failure_leaves_batch_unchanged(teacher_path):
    batch = {"teacher_tokens": [[1, 2, 3, 4], [1, 2, 3, 4]], "response_lengths": [2, 2]}
    original = copy.deepcopy(batch)
    good = parse_teacher_scores(scores(), [1, 2, 3, 4], 2, 2, 8)
    with (
        patch.object(TeacherEngine, "validate_model"),
        patch.object(TeacherEngine, "score", side_effect=[good, TimeoutError("deadline")]),
        pytest.raises(TimeoutError),
    ):
        engine_teacher(teacher_path).prepare(batch)
    assert batch == original


@pytest.mark.parametrize(
    "overrides",
    [
        {"teacher": "self"},
        {"teacher_checkpoint": "/checkpoint"},
        {"teacher_model_path": ""},
        {"top_k": 0},
        {"top_k_source": "student"},
        {"teacher_timeout": 0},
        {"teacher_url": "file:///tmp/teacher"},
        {"teacher_url": "http://user:secret@teacher"},
    ],
)
def test_unsupported_teacher_modes_fail_early(overrides):
    with pytest.raises(ValueError):
        settings(**overrides)


def test_family_flags_binding_and_worker_settings_preserve_engine(teacher_path):
    family = DistillAlgorithm()
    family.loss_family = "toy"
    parsed, remainder = family.parse_driver_options(
        [
            "--toy-teacher",
            "separate",
            "--toy-teacher-url",
            "http://teacher:30001",
            "--toy-teacher-model-path",
            teacher_path,
            "--toy-top-k",
            "2",
            "--lr",
            "0.01",
        ]
    )
    assert parsed == settings(teacher_model_path=teacher_path)
    assert remainder == ["--lr", "0.01"]
    args = SimpleNamespace()
    family.apply_driver_options(args, parsed)
    assert settings_from_args(args) == settings(teacher_model_path=teacher_path)
    bound = family.bind(parsed)
    assert bound is not family
    batch = {"teacher_tokens": [[1, 2, 3, 4]], "response_lengths": [2]}
    with (
        patch.object(TeacherEngine, "validate_model"),
        patch.object(TeacherEngine, "score", return_value=parse_teacher_scores(scores(), [1, 2, 3, 4], 2, 2, 8)),
    ):
        assert bound.prepare_rollout(batch)["perf/distill_teacher_time"] >= 0
    assert batch["distill_teacher_sampled_log_probs"] == [[-0.3, -0.5]]
    assert family.prepare_rollout({}) == {}


def test_managed_teacher_has_separate_gpu_allocation_and_scoring_endpoint():
    config = asdict(ServiceSettings(teacher_model_path="/models/teacher", teacher_num_gpus=2))
    service = teacher_process(config)
    assert service["executor"] == "ray"
    assert service["resources"]["num_gpus"] == 2
    assert "CUDA_VISIBLE_DEVICES" not in service.get("env", {})
    assert service["command"][-2:] == ["--tp", "2"]
    # The Reef server, where Slime trains, receives the teacher's endpoint in its environment.
    assert SlimeDeployment().http_environment(config) == {TEACHER_URL_ENV: "${endpoints.distill-teacher}"}
    # A job's driver gives each option the prefix of the job's loss family (``job_family_arguments``).
    assert teacher_options(config, {TEACHER_URL_ENV: "http://worker:30001"}) == {
        "teacher-url": "http://worker:30001",
        "teacher-model-path": "/models/teacher",
        "teacher-timeout": config["teacher_timeout"],
    }
    assert teacher_options(asdict(ServiceSettings()), {}) == {}


@pytest.mark.parametrize("flag", ["model-path", "tp", "base-gpu-id", "tokenizer-path", "enable-lora", "enable-mis"])
def test_managed_teacher_rejects_identity_and_placement_overrides(flag):
    with pytest.raises(DeployConfigError):
        teacher_process(asdict(ServiceSettings(teacher_model_path="/teacher", teacher_options={flag: "value"})))


@pytest.mark.parametrize(
    "change",
    [
        "bool_log_prob",
        "bool_token_id",
        "bool_sampled_log_prob",
        "bool_sampled_token_id",
        "float_token_id",
        "negative_token_id",
        "inf_log_prob",
        "neg_inf_log_prob",
        "positive_log_prob",
        "huge_neg_int_log_prob",
        "string_log_prob",
        "tuple_entry",
        "short_entry",
        "string_row",
        "float_only_nan",
        "int_and_nan",
    ],
)
def test_additional_malformed_topk_entries_raise_value_error(change):
    result = scores()
    meta = result["meta_info"]
    if change == "bool_log_prob":
        meta["input_top_logprobs"][1][0][0] = False
    elif change == "bool_token_id":
        meta["input_top_logprobs"][1][0][1] = True
    elif change == "bool_sampled_log_prob":
        meta["input_token_logprobs"][1][0] = False
    elif change == "bool_sampled_token_id":
        meta["input_token_logprobs"][1][1] = True
    elif change == "float_token_id":
        meta["input_top_logprobs"][1][0][1] = 3.0
    elif change == "negative_token_id":
        meta["input_top_logprobs"][1][0][1] = -1
    elif change == "inf_log_prob":
        meta["input_top_logprobs"][1][0][0] = float("inf")
    elif change == "neg_inf_log_prob":
        meta["input_top_logprobs"][1][0][0] = float("-inf")
    elif change == "positive_log_prob":
        meta["input_top_logprobs"][1][0][0] = 1e-4
    elif change == "huge_neg_int_log_prob":
        meta["input_top_logprobs"][1][0][0] = -(10**400)
    elif change == "string_log_prob":
        meta["input_top_logprobs"][1][0][0] = "-0.3"
    elif change == "tuple_entry":
        meta["input_top_logprobs"][1][0] = (-0.3, 3, None)
    elif change == "short_entry":
        meta["input_top_logprobs"][1][0] = [-0.3]
    elif change == "string_row":
        meta["input_top_logprobs"][1] = "ab"
    elif change == "float_only_nan":
        meta["input_top_logprobs"][1][1][0] = float("nan")
    elif change == "int_and_nan":
        meta["input_top_logprobs"][1][0][0] = -2
        meta["input_top_logprobs"][1][1][0] = float("nan")
    with pytest.raises(ValueError):
        parse_teacher_scores(result, [1, 2, 3, 4], 2, 2, 8)


@pytest.mark.parametrize("actual", ["/wrong/model", None])
def test_endpoint_identity_must_match_validated_model(actual, teacher_path):
    response = httpx.Response(
        200, json={"model_path": actual}, request=httpx.Request("GET", "http://teacher:30001/model_info")
    )
    with (
        engine_teacher(teacher_path) as teacher,
        patch.object(teacher.client, "send", return_value=response),
        pytest.raises(ValueError, match="model_path"),
    ):
        teacher.validate_model()


def test_prepare_reuses_persistent_http_connection_across_samples(teacher_path, monkeypatch):
    accepted_connections = 0
    request_count = 0
    lock = threading.Lock()
    payload_bytes = json.dumps(scores()).encode("utf-8")
    info_bytes = json.dumps({"model_path": teacher_path}).encode("utf-8")

    class CountingServer(ThreadingHTTPServer):
        def get_request(self):
            nonlocal accepted_connections
            connection, address = super().get_request()
            with lock:
                accepted_connections += 1
            return connection, address

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def do_GET(self):
            nonlocal request_count
            with lock:
                request_count += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(info_bytes)))
            self.end_headers()
            self.wfile.write(info_bytes)

        def do_POST(self):
            nonlocal request_count
            length = int(self.headers.get("Content-Length", "0"))
            self.rfile.read(length)
            with lock:
                request_count += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload_bytes)))
            self.end_headers()
            self.wfile.write(payload_bytes)

    monkeypatch.setattr(teacher_engine_module, "SCORING_CONCURRENCY", 1)
    server = CountingServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with TeacherEngine(url=url, model_path=teacher_path, timeout_seconds=10.0, top_k=2) as teacher:
            assert teacher.client.trust_env is False
            assert teacher.client.follow_redirects is False
            batch = {"teacher_tokens": [[1, 2, 3, 4]] * 5, "response_lengths": [2] * 5}
            teacher.prepare(batch)
            teacher.prepare({"teacher_tokens": [[1, 2, 3, 4]] * 3, "response_lengths": [2] * 3})
        assert teacher.client.is_closed
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert request_count == 10
    assert accepted_connections == 1


def test_http_error_status_fails_score_and_bound_algorithm_closes_client(teacher_path):
    response = httpx.Response(
        500, json={"error": "boom"}, request=httpx.Request("POST", "http://teacher:30001/generate")
    )
    with (
        engine_teacher(teacher_path) as teacher,
        patch.object(teacher.client, "send", return_value=response),
        pytest.raises(httpx.HTTPStatusError),
    ):
        teacher.score([1, 2, 3, 4], 2)
    family = DistillAlgorithm()
    bound = family.bind(settings(teacher_model_path=teacher_path))
    assert bound.teacher is not None
    assert not bound.teacher.client.is_closed
    bound.close()
    assert bound.teacher.client.is_closed


def test_teacher_public_config_resolves_to_owned_dependency(tmp_path):
    from reef.deploy.orchestrator import resolve_deployment_config

    config, _ = resolve_deployment_config(
        {
            "inference": {"num-gpus": 1},
            "teacher": {"model-path": "/teacher", "num-gpus": 2, "port": 30123},
            "training": {
                "backend": "slime",
                "options": {"opd-teacher": "separate", "opd-top-k": 1},
            },
        },
        None,
        tmp_path / "serve.yaml",
    )
    services = {service["name"]: service for service in config["processes"]}
    # Slime trains in the Reef server, which waits for the teacher and reads its endpoint.
    assert "distill-teacher" in services["reef"]["depends_on"]
    assert services["reef"]["env"][TEACHER_URL_ENV] == "${endpoints.distill-teacher}"
    assert services["distill-teacher"]["resources"]["num_gpus"] == 2
    assert services["distill-teacher"]["endpoint"] == "http://{host}:30123"
    assert config["reef"]["teacher_model_path"] == "/teacher"


def test_unsupported_training_backend_rejects_teacher():
    from reef.deploy.training import assemble_training_processes

    with pytest.raises(DeployConfigError, match="teacher engine"):
        assemble_training_processes(
            {
                "reef": {
                    "training_backend": "tinker",
                    "training_backend_options": {"state-dir": "tinker-state"},
                    "teacher_model_path": "teacher",
                }
            }
        )


def test_provider_recipe_rejects_teacher():
    from reef.deploy.inference import assemble_provider_processes

    with pytest.raises(DeployConfigError, match="weight-training recipe"):
        assemble_provider_processes({"reef": {"teacher_model_path": "teacher"}})


def test_engine_columns_match_native_actor_columns_on_identical_logits(monkeypatch):
    import sys

    torch = pytest.importorskip("torch")

    from reef.train.slime_backend.objectives.distill.teacher import gather_teacher_topk

    mpu = SimpleNamespace(get_tensor_model_parallel_group=lambda: None, get_context_parallel_world_size=lambda: 1)
    monkeypatch.setitem(sys.modules, "megatron.core", SimpleNamespace(mpu=mpu))
    monkeypatch.setitem(sys.modules, "megatron", SimpleNamespace(core=SimpleNamespace(mpu=mpu)))
    tokens = [1, 2, 3, 4]
    logits = torch.tensor(
        [
            [
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                [1.0, 0.0, 3.0, 5.0, 2.0, 4.0],
                [2.0, 1.0, 0.0, 3.0, 5.0, 4.0],
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            ]
        ]
    )
    probabilities = logits[0].log_softmax(-1)
    # SGLang emits one unscored prefix token followed by next-token scores.
    meta = {"completion_tokens": 0, "input_token_logprobs": [[None, 2, None]], "input_top_logprobs": [None]}
    for position, token in ((1, 3), (2, 4)):
        values, ids = probabilities[position].topk(2)
        meta["input_token_logprobs"].append([probabilities[position, token].item(), token, None])
        meta["input_top_logprobs"].append([[v, i, None] for v, i in zip(values.tolist(), ids.tolist(), strict=True)])
    parsed = parse_teacher_scores({"meta_info": meta}, tokens, 2, 2, 6)
    _, native = gather_teacher_topk(
        logits,
        args=SimpleNamespace(rollout_temperature=1.0, distill_top_k=2, log_probs_chunk_size=1),
        unconcat_tokens=[torch.tensor(tokens)],
        total_lengths=[4],
        response_lengths=[2],
    )
    for key in parsed:
        torch.testing.assert_close(torch.tensor(parsed[key]), native[key][0])


def test_tokenizer_validation_rejects_equal_size_but_different_mapping(monkeypatch):
    import sys

    from reef.train.slime_backend.objectives.distill.teacher_engine import validate_teacher_tokenizer

    tokenizers = [
        SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1}),
        SimpleNamespace(get_vocab=lambda: {"a": 1, "b": 0}),
    ]
    factory = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizers.pop(0))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=factory))
    with pytest.raises(ValueError, match="token-to-ID"):
        validate_teacher_tokenizer("student", "teacher")


def test_engine_temperature_is_rejected_before_loading_models():
    family = DistillAlgorithm()
    family.loss_family = "toy"
    args = SimpleNamespace(num_steps_per_rollout=1, rollout_temperature=0.8)
    family.apply_driver_options(args, settings())
    with pytest.raises(ValueError, match="untempered"):
        family.validate_specific_args(args, "test")


@pytest.mark.parametrize("port", [True, "30001", 0, 65536, 8000])
def test_teacher_rejects_invalid_or_conflicting_port(port):
    config = asdict(ServiceSettings(port=8000, teacher_model_path="/teacher"))
    config["teacher_port"] = port
    with pytest.raises(DeployConfigError, match=r"teacher\.port"):
        teacher_process(config)
