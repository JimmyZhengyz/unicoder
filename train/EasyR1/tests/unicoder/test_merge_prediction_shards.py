# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "eval" / "research"))

from generate_predictions import sample_seed, select_shard  # noqa: E402
from merge_prediction_shards import merge_explicit_subsets, merge_shards, sha256_lines  # noqa: E402


def write_json(path, payload):
    path.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def test_merge_requires_complete_disjoint_shards(tmp_path):
    benchmark = "fixture"
    data_root = tmp_path / "data"
    data_root.mkdir()
    examples = []
    for index in range(7):
        image = data_root / f"{index}.png"
        image.write_bytes(b"image")
        examples.append(
            {
                "benchmark": benchmark,
                "sample_id": f"sample-{index}",
                "image": image.name,
            }
        )
    with (data_root / "examples.jsonl").open("w", encoding="utf-8") as stream:
        for record in examples:
            stream.write(json.dumps(record) + "\n")

    shard_dirs = []
    base = {
        "schema_version": 1,
        "benchmark": benchmark,
        "seed": 1,
        "git": {"sha": "a" * 40, "dirty": False},
    }
    for shard_index in range(3):
        shard_dir = tmp_path / f"shard-{shard_index}"
        shard_dir.mkdir()
        shard_dirs.append(shard_dir)
        config = {
            **base,
            "shard": {
                "strategy": "zero_based_full_sequence_index_modulo",
                "count": 3,
                "index": shard_index,
            },
        }
        selected = select_shard(examples, 3, shard_index)
        write_json(shard_dir / "run-config.json", config)
        manifest = {
            **config,
            "expected_count": len(selected),
            "prediction_count": len(selected),
            "missing": [],
            "complete": True,
            "formal_full_split": False,
        }
        write_json(shard_dir / "manifest.json", manifest)
        with (shard_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for sequence_index, record in selected:
                stream.write(
                    json.dumps(
                        {
                            "benchmark": benchmark,
                            "sample_id": record["sample_id"],
                            "response": "ok",
                            "sample_seed": sample_seed(1, record["sample_id"]),
                            "sequence_index": sequence_index,
                        }
                    )
                    + "\n"
                )

    output = tmp_path / "merged"
    manifest = merge_shards(benchmark, data_root, output, shard_dirs)
    assert manifest["complete"] and manifest["formal_full_split"]
    assert manifest["prediction_count"] == len(examples)
    records = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert [record["sequence_index"] for record in records] == list(range(1, 8))

    with pytest.raises(RuntimeError, match="Incomplete shard index set"):
        merge_shards(benchmark, data_root, tmp_path / "incomplete", shard_dirs[:-1])


def test_merge_explicit_subsets_preserves_subset_contract(tmp_path):
    benchmark = "fixture"
    data_root = tmp_path / "data"
    data_root.mkdir()
    examples = []
    for index in range(6):
        image = data_root / f"{index}.png"
        image.write_bytes(b"image")
        examples.append(
            {
                "benchmark": benchmark,
                "sample_id": f"sample-{index}",
                "image": image.name,
            }
        )
    with (data_root / "examples.jsonl").open("w", encoding="utf-8") as stream:
        for record in examples:
            stream.write(json.dumps(record) + "\n")

    base = {
        "schema_version": 1,
        "benchmark": benchmark,
        "seed": 1,
        "git": {"sha": "a" * 40, "dirty": False},
    }
    subset_specs = [
        [("sample-4", 5), ("sample-1", 2)],
        [("sample-3", 4)],
    ]
    subset_dirs = []
    for subset_index, selected in enumerate(subset_specs):
        subset_dir = tmp_path / f"subset-{subset_index}"
        subset_dir.mkdir()
        subset_dirs.append(subset_dir)
        ids_path = tmp_path / f"subset-{subset_index}.txt"
        ids_path.write_text("".join(f"{sample_id}\n" for sample_id, _ in selected), encoding="utf-8")
        config = {
            **base,
            "sample_selection": {
                "strategy": "explicit_sample_ids_preserving_full_sequence_order",
                "count": len(selected),
                "sha256": sha256_lines([sample_id for sample_id, _ in selected]),
            },
        }
        write_json(subset_dir / "run-config.json", config)
        write_json(
            subset_dir / "manifest.json",
            {
                **config,
                "expected_count": len(selected),
                "prediction_count": len(selected),
                "missing": [],
                "complete": True,
                "formal_full_split": False,
            },
        )
        with (subset_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
            for sample_id, sequence_index in selected:
                stream.write(
                    json.dumps(
                        {
                            "benchmark": benchmark,
                            "sample_id": sample_id,
                            "response": "ok",
                            "sample_seed": sample_seed(1, sample_id),
                            "sequence_index": sequence_index,
                        }
                    )
                    + "\n"
                )

    target = tmp_path / "target.txt"
    target.write_text("sample-1\nsample-3\nsample-4\n", encoding="utf-8")
    output = tmp_path / "merged-explicit"
    manifest = merge_explicit_subsets(benchmark, data_root, output, subset_dirs, target)
    assert manifest["complete"]
    assert not manifest["formal_full_split"]
    assert manifest["prediction_count"] == 3
    assert manifest["sample_selection"]["strategy"] == "explicit_subset_disjoint_union"
    records = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert [record["sample_id"] for record in records] == ["sample-1", "sample-3", "sample-4"]
    assert [record["sequence_index"] for record in records] == [2, 4, 5]

    incomplete_target = tmp_path / "incomplete-target.txt"
    incomplete_target.write_text("sample-1\nsample-2\nsample-3\nsample-4\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="coverage mismatch"):
        merge_explicit_subsets(
            benchmark,
            data_root,
            tmp_path / "merged-incomplete-explicit",
            subset_dirs,
            incomplete_target,
        )


def test_merge_explicit_subsets_accepts_result_fields_in_manifest(tmp_path):
    benchmark = "fixture"
    data_root = tmp_path / "data"
    data_root.mkdir()
    image = data_root / "0.png"
    image.write_bytes(b"image")
    with (data_root / "examples.jsonl").open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"benchmark": benchmark, "sample_id": "sample-0", "image": image.name}) + "\n")

    subset_dir = tmp_path / "subset"
    subset_dir.mkdir()
    config = {
        "schema_version": 1,
        "benchmark": benchmark,
        "seed": 1,
        "git": {"sha": "a" * 40, "dirty": False},
        "sample_selection": {
            "strategy": "explicit_sample_ids_preserving_full_sequence_order",
            "count": 1,
            "sha256": sha256_lines(["sample-0"]),
        },
    }
    write_json(subset_dir / "run-config.json", config)
    write_json(
        subset_dir / "manifest.json",
        {
            **config,
            "expected_count": 1,
            "prediction_count": 1,
            "missing": [],
            "complete": True,
            "formal_full_split": False,
            "generation_quality": {
                "termination_counts": {"eos": 1},
                "valid_count": 1,
            },
        },
    )
    with (subset_dir / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "benchmark": benchmark,
                    "sample_id": "sample-0",
                    "response": "ok",
                    "sample_seed": sample_seed(1, "sample-0"),
                    "sequence_index": 1,
                }
            )
            + "\n"
        )

    manifest = merge_explicit_subsets(benchmark, data_root, tmp_path / "merged", [subset_dir])

    assert manifest["prediction_count"] == 1
