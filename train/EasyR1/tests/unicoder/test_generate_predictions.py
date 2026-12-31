# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.research.generate_predictions import (  # noqa: E402
    ensure_run_config,
    processor_load_kwargs,
    requires_clean_git_checkout,
    resolve_decoding,
    resolve_prompt,
    safe_resolve,
    sample_seed,
    select_sample_ids,
    select_shard,
    validate_model,
)
from eval.research.select_explicit_subset import (  # noqa: E402
    assign_lanes,
    select_explicit_subset,
    sha256_lines,
)
from eval.research.generation_policy import (  # noqa: E402
    GenerationResult,
    analyze_webpage_response,
    generate_with_policy,
    load_generation_policy,
)


def test_model_identity_uses_pinned_revision_etag_and_size(tmp_path):
    model = tmp_path / "model"
    metadata = model / ".cache" / "huggingface" / "download"
    metadata.mkdir(parents=True)
    config_text = json.dumps({"architectures": ["TestModel"]})
    (model / "config.json").write_text(config_text, encoding="utf-8")
    revision = "a" * 40
    etag = "b" * 40
    (metadata / "config.json.metadata").write_text(f"{revision}\n{etag}\n0\n", encoding="utf-8")
    manifest = tmp_path / "model.json"
    manifest.write_text(
        json.dumps(
            {
                "repo": "owner/model",
                "revision": revision,
                "architecture": "TestModel",
                "files": [{"name": "config.json", "bytes": len(config_text), "etag": etag}],
            }
        ),
        encoding="utf-8",
    )
    identity = validate_model(model, manifest)
    assert identity["revision"] == revision
    assert len(identity["identity_sha256"]) == 64
    (metadata / "config.json.metadata").write_text(f"{'c' * 40}\n{etag}\n0\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="provenance mismatch"):
        validate_model(model, manifest)


def test_prompt_resolution_checks_inline_and_source_hashes(tmp_path):
    text = "frozen prompt"
    digest = hashlib.sha256(text.encode()).hexdigest()
    record = {"sample_id": "inline:1", "prompt": {"text": text, "sha256": digest}}
    assert resolve_prompt(record, {"prompt": record["prompt"]}, tmp_path) == text

    source = tmp_path / "prompt.json"
    source.write_text(json.dumps({"instruction": "source prompt"}), encoding="utf-8")
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    source_record = {
        "sample_id": "source:1",
        "prompt": {"source_file": "prompt.json", "sha256": source_digest},
    }
    assert resolve_prompt(source_record, {"prompt": source_record["prompt"]}, tmp_path) == "source prompt"


def test_resume_config_and_paths_fail_closed(tmp_path):
    config = tmp_path / "run-config.json"
    ensure_run_config(config, {"seed": 1})
    ensure_run_config(config, {"seed": 1})
    with pytest.raises(RuntimeError, match="different frozen run configuration"):
        ensure_run_config(config, {"seed": 2})
    with pytest.raises(ValueError, match="escapes data root"):
        safe_resolve(tmp_path, "../escape.png")
    assert sample_seed(1, "sample") == sample_seed(1, "sample")
    assert sample_seed(1, "sample") != sample_seed(2, "sample")


def test_shards_are_disjoint_complete_and_preserve_full_indices():
    examples = [{"sample_id": f"sample-{index}"} for index in range(11)]
    shards = [select_shard(examples, 4, index) for index in range(4)]
    flattened = [item for shard in shards for item in shard]
    assert sorted(index for index, _ in flattened) == list(range(1, 12))
    assert len({record["sample_id"] for _, record in flattened}) == len(examples)
    assert [index for index, _ in shards[0]] == [1, 5, 9]
    with pytest.raises(ValueError, match="positive"):
        select_shard(examples, 0, 0)
    with pytest.raises(ValueError, match="0 <= index"):
        select_shard(examples, 4, 4)


def test_explicit_sample_ids_preserve_full_indices_and_fail_closed():
    examples = [{"sample_id": f"sample-{index}"} for index in range(6)]
    selected = select_sample_ids(examples, ["sample-4", "sample-1"])
    assert selected == [(2, examples[1]), (5, examples[4])]
    with pytest.raises(ValueError, match="at least one"):
        select_sample_ids(examples, [])
    with pytest.raises(ValueError, match="duplicate"):
        select_sample_ids(examples, ["sample-1", "sample-1"])
    with pytest.raises(ValueError, match="unknown"):
        select_sample_ids(examples, ["missing"])


def test_select_explicit_subset_excludes_prior_ids_and_is_reproducible():
    examples = [{"sample_id": f"sample-{index}", "image": f"{index}.png"} for index in range(10)]

    selected = select_explicit_subset(
        examples,
        count=4,
        seed=7,
        exclude_ids={"sample-1", "sample-3"},
    )
    selected_again = select_explicit_subset(
        examples,
        count=4,
        seed=7,
        exclude_ids={"sample-1", "sample-3"},
    )

    assert selected == selected_again
    assert len(selected) == 4
    assert not {"sample-1", "sample-3"} & {record["sample_id"] for record in selected}
    assert selected == sorted(selected, key=lambda record: record["sequence_index"])
    assert sha256_lines(["a", "b"]) == sha256_lines(["a", "b"])


def test_assign_lanes_balances_and_preserves_selected_order():
    selected = [
        {"sample_id": f"sample-{index}", "sequence_index": index}
        for index in range(1, 8)
    ]
    lanes = assign_lanes(selected, lanes=3)

    assert [len(lane) for lane in lanes] == [3, 2, 2]
    assert [record["sample_id"] for lane in lanes for record in lane] == [
        "sample-1",
        "sample-4",
        "sample-7",
        "sample-2",
        "sample-5",
        "sample-3",
        "sample-6",
    ]


def test_webpage_v2_policy_rejects_truncation_and_repetition():
    policy_path = REPO_ROOT / "eval/research/generation-policies/webpage-v2.json"
    policy = load_generation_policy(policy_path, "design2code")
    truncated = GenerationResult(
        response="<!doctype html><html><head><style>.card { color: red",
        prompt_tokens=100,
        generated_tokens=8192,
        termination_reason="length",
    )
    report = analyze_webpage_response(truncated, policy["validation"])
    assert not report["valid"]
    assert {"missing_body_open", "missing_body_close", "missing_html_close"} <= set(
        report["reasons"]
    )

    repeated = GenerationResult(
        response=(
            "<!doctype html><html><head><style>."
            + "content-" * 13
            + "x{color:red}</style></head><body>ok</body></html>"
        ),
        prompt_tokens=100,
        generated_tokens=200,
        termination_reason="eos",
    )
    report = analyze_webpage_response(repeated, policy["validation"])
    assert not report["valid"]
    assert "excessive_max_consecutive_lexeme_repeats" in report["reasons"]


def test_webpage_v2_policy_retries_once_and_preserves_failed_attempt():
    policy_path = REPO_ROOT / "eval/research/generation-policies/webpage-v2.json"
    policy = load_generation_policy(policy_path, "screenbench")

    class FakeGenerator:
        def __init__(self):
            self.calls = []

        def generate(self, prompt, image, decoding, seed):
            self.calls.append((prompt, decoding, seed))
            if len(self.calls) == 1:
                return GenerationResult("<html><style>", 10, 8192, "length")
            return GenerationResult(
                "<!doctype html><html><body>ok</body></html>", 12, 20, "eos"
            )

    generator = FakeGenerator()
    result, diagnostic = generate_with_policy(
        generator, "base prompt", Path("image.png"), policy, 123
    )
    assert result.response.endswith("</html>")
    assert diagnostic["valid"]
    assert diagnostic["accepted_attempt"] == 2
    assert len(diagnostic["attempts"]) == 2
    assert diagnostic["attempts"][0]["discarded_response"] == "<html><style>"
    assert "discarded_response" not in diagnostic["attempts"][1]
    assert generator.calls[0][1] == {"temperature": 0.1, "top_p": 1.0, "max_tokens": 8192}
    assert generator.calls[1][1] == {"temperature": 0.0, "top_p": 1.0, "max_tokens": 8192}
    assert generator.calls[0][2] != generator.calls[1][2]


def test_webpage_v2_policy_is_explicit_and_benchmark_scoped(tmp_path):
    policy_path = REPO_ROOT / "eval/research/generation-policies/webpage-v2.json"
    policy = load_generation_policy(policy_path, "design2code")
    assert len(policy["sha256"]) == 64
    assert len(policy["attempts"]) == 2
    with pytest.raises(ValueError, match="does not support"):
        load_generation_policy(policy_path, "chartmimic_direct")

    invalid = json.loads(policy_path.read_text())
    invalid["attempts"] = invalid["attempts"][:1]
    invalid_path = tmp_path / "invalid.json"
    invalid_path.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="exactly two"):
        load_generation_policy(invalid_path, "design2code")


def test_targeted_token_override_preserves_all_other_registered_decoding():
    registered = {"decoding": {"temperature": 0.7, "top_p": 0.9, "max_tokens": 8192}}
    assert resolve_decoding(registered, None, None) == registered["decoding"]
    assert resolve_decoding(registered, None, 16384) == {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 16384,
    }
    policy = {"attempts": [{"decoding": {"temperature": 0.1, "top_p": 1.0, "max_tokens": 8192}}]}
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_decoding(registered, policy, 16384)
    with pytest.raises(ValueError, match="positive"):
        resolve_decoding(registered, None, 0)


def test_explicit_sample_subset_does_not_require_clean_git_checkout(tmp_path):
    assert requires_clean_git_checkout(limit=None, sample_ids_path=None)
    assert not requires_clean_git_checkout(limit=5, sample_ids_path=None)
    assert not requires_clean_git_checkout(limit=None, sample_ids_path=tmp_path / "ids.txt")


def test_qwen3vl_processor_load_uses_mistral_regex_fix():
    kwargs = processor_load_kwargs()
    assert kwargs["local_files_only"] is True
    assert kwargs["fix_mistral_regex"] is True
