# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import sys
import json
from pathlib import Path

import pytest
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.adapters.design2code_metrics import (  # noqa: E402
    BROKEN_BLOCK,
    COLOR_POOL_CAPACITY,
    FIXED_BLOCK,
    evaluator_system_handler,
    evaluate_record,
    find_text_owner_tag_indices,
    merge_shard_reports,
    ensure_progress_config,
    load_progress,
    metric_record_timeout,
    MetricRecordTimeout,
    partition_owner_indices,
    PlaywrightRenderer,
    patch_visual_score_source,
    process_html_for_chunk,
    summarize_results,
    validate_rendered_screenshot,
)


def _metric_result(record_index, sample_id, value):
    return {
        "record_index": record_index,
        "sample_id": sample_id,
        "metrics": {
            "block_match": value,
            "text": value,
            "position": value,
            "color": value,
            "clip": value,
        },
        "score": value,
        "render_status": "ok",
        "preprocess_fallback": False,
    }


def _metric_shard(index, results, num_shards=2, total_record_count=4):
    report = {
        "schema_version": 1,
        "benchmark": "design2code",
        "source_revision": "revision",
        "visual_score_sha256": "sha256",
        "runtime_patch": {"policy": "fixed"},
        "renderer": {"viewport": [1280, 720]},
        "environment": {"worker": index},
        "shard": {
            "strategy": "record_index_modulo",
            "index": index,
            "num_shards": num_shards,
            "total_record_count": total_record_count,
        },
        "count": len(results),
        "results": results,
    }
    return report


def test_metric_shards_merge_exactly_and_restore_record_order():
    shard_0 = _metric_shard(
        0,
        [_metric_result(0, "sample:0", 0.0), _metric_result(2, "sample:2", 0.5)],
    )
    shard_1 = _metric_shard(
        1,
        [_metric_result(1, "sample:1", 0.25), _metric_result(3, "sample:3", 0.75)],
    )
    merged = merge_shard_reports([shard_1, shard_0])
    assert merged["count"] == 4
    assert merged["score"] == pytest.approx(0.375)
    assert merged["means"]["clip"] == pytest.approx(0.375)
    assert [result["sample_id"] for result in merged["results"]] == [
        "sample:0",
        "sample:1",
        "sample:2",
        "sample:3",
    ]


def test_metric_shard_merge_rejects_duplicate_or_incomplete_coverage():
    shard_0 = _metric_shard(0, [_metric_result(0, "sample:0", 0.0)])
    shard_1 = _metric_shard(1, [_metric_result(1, "sample:1", 0.25)])
    with pytest.raises(RuntimeError, match="Expected 4 metric results"):
        merge_shard_reports([shard_0, shard_1])

    shard_1["results"].append(_metric_result(3, "sample:0", 0.75))
    shard_1["count"] = 2
    with pytest.raises(RuntimeError, match="duplicate metric sample_id"):
        merge_shard_reports([shard_0, shard_1])


def test_metric_progress_is_config_gated_and_sample_checked(tmp_path):
    config_path = tmp_path / "progress-config.json"
    ensure_progress_config(config_path, {"policy": "one"})
    ensure_progress_config(config_path, {"policy": "one"})
    with pytest.raises(RuntimeError, match="different configuration"):
        ensure_progress_config(config_path, {"policy": "two"})

    progress = tmp_path / "progress.jsonl"
    progress.write_text(
        json.dumps({"record_index": 2, "sample_id": "sample:2"}) + "\n",
        encoding="utf-8",
    )
    assert load_progress(progress, {2: {"sample_id": "sample:2"}})[2]["sample_id"] == "sample:2"
    with pytest.raises(RuntimeError, match="sample mismatch"):
        load_progress(progress, {2: {"sample_id": "different"}})


def test_renderer_stops_only_a_ready_dom_after_load_timeout(tmp_path):
    class PlaywrightTimeoutError(Exception):
        pass

    html = tmp_path / "page.html"
    output = tmp_path / "page.png"
    html.write_text("<html><body>ready</body></html>", encoding="utf-8")

    class Page:
        def __init__(self, ready_state):
            self.ready_state = ready_state
            self.evaluations = []

        def goto(self, *args, **kwargs):
            raise PlaywrightTimeoutError("load timeout")

        def evaluate(self, expression):
            self.evaluations.append(expression)
            return self.ready_state if expression == "document.readyState" else None

        def screenshot(self, *, path, **kwargs):
            Path(path).write_bytes(b"png")

    class Context:
        def __init__(self, page):
            self.page = page

        def new_page(self):
            return self.page

        def close(self):
            pass

    class Browser:
        def __init__(self, page):
            self.page = page

        def new_context(self, **kwargs):
            return Context(self.page)

    ready_page = Page("interactive")
    renderer = PlaywrightRenderer((1280, 720), False)
    renderer._browser = Browser(ready_page)
    renderer._timeout_error_type = PlaywrightTimeoutError
    renderer(html, output)
    assert output.read_bytes() == b"png"
    assert renderer.navigation_timeout_count == 1
    assert ready_page.evaluations == ["document.readyState", "window.stop()"]

    loading_page = Page("loading")
    renderer._browser = Browser(loading_page)
    with pytest.raises(PlaywrightTimeoutError):
        renderer(html, output)
    assert renderer.navigation_timeout_count == 1
    assert loading_page.evaluations == ["document.readyState"]

def test_upstream_indentation_patch_is_exact_and_compilable():
    source = "def evaluate(predict_blocks_list):\n" + BROKEN_BLOCK + "    return []\n"
    patched = patch_visual_score_source(source)
    assert BROKEN_BLOCK not in patched
    assert FIXED_BLOCK in patched


def test_evaluator_uses_staged_copies_and_parses_native_components(tmp_path):
    data_root = tmp_path / "data"
    prediction_root = tmp_path / "predictions"
    data_root.mkdir()
    prediction_root.mkdir()
    (data_root / "reference.html").write_text("<html>reference</html>", encoding="utf-8")
    (prediction_root / "prediction.html").write_text("<html>prediction</html>", encoding="utf-8")

    def evaluator(payload, debug):
        prediction = Path(payload[0][0])
        reference = Path(payload[1])
        assert prediction.parent == reference.parent
        for html in (prediction, reference):
            image = Image.new("RGB", (2, 2), "white")
            image.putpixel((0, 0), (0, 0, 0))
            image.save(html.with_suffix(".png"))
        prediction.write_text("mutated", encoding="utf-8")
        reference.write_text("mutated", encoding="utf-8")
        return [[1.0, 0.6, (0.1, 0.2, 0.3, 0.4, 0.5)]]

    result = evaluate_record(
        {
            "sample_id": "design2code:test",
            "prediction": "prediction.html",
            "ground_truth": "reference.html",
        },
        data_root,
        prediction_root,
        evaluator,
    )
    assert result["score"] == 0.6
    assert result["metrics"]["clip"] == 0.5
    assert (data_root / "reference.html").read_text(encoding="utf-8") == "<html>reference</html>"
    assert (prediction_root / "prediction.html").read_text(encoding="utf-8") == "<html>prediction</html>"


def test_upstream_metric_not_implemented_is_recorded_as_zero_score(tmp_path):
    data_root = tmp_path / "data"
    prediction_root = tmp_path / "predictions"
    data_root.mkdir()
    prediction_root.mkdir()
    (data_root / "reference.html").write_text("<html>reference</html>", encoding="utf-8")
    (prediction_root / "prediction.html").write_text("<html>prediction</html>", encoding="utf-8")

    def evaluator(payload, debug):
        raise NotImplementedError("color pool exhausted")

    result = evaluate_record(
        {
            "sample_id": "screenbench:too-many-blocks",
            "prediction": "prediction.html",
            "ground_truth": "reference.html",
        },
        data_root,
        prediction_root,
        evaluator,
    )
    assert result["score"] == 0.0
    assert result["metrics"] == {
        "block_match": 0.0,
        "text": 0.0,
        "position": 0.0,
        "color": 0.0,
        "clip": 0.0,
    }
    assert result["render_status"] == "metric_error"
    assert result["metric_error"] == {
        "type": "NotImplementedError",
        "message": "color pool exhausted",
    }
    assert summarize_results([result])["diagnostics"]["metric_error_count"] == 1


def test_metric_record_timeout_raises_after_wall_clock_budget():
    import time

    with pytest.raises(MetricRecordTimeout, match="exceeded 1s"):
        with metric_record_timeout(1):
            time.sleep(2)

    with metric_record_timeout(0):
        pass


def test_true_all_white_prediction_scores_zero(tmp_path):
    data_root = tmp_path / "data"
    prediction_root = tmp_path / "predictions"
    data_root.mkdir()
    prediction_root.mkdir()
    (data_root / "reference.html").write_text("<html>reference</html>", encoding="utf-8")
    (prediction_root / "prediction.html").write_text("<html></html>", encoding="utf-8")

    def evaluator(payload, debug):
        prediction = Path(payload[0][0])
        reference = Path(payload[1])
        Image.new("RGB", (2, 2), "white").save(prediction.with_suffix(".png"))
        reference_image = Image.new("RGB", (2, 2), "white")
        reference_image.putpixel((0, 0), (0, 0, 0))
        reference_image.save(reference.with_suffix(".png"))
        return [[0.0, 0.2, (0.0, 0.0, 0.0, 0.0, 1.0)]]

    def raw_renderer(html, png):
        Image.new("RGB", (2, 2), "white").save(png)

    result = evaluate_record(
        {
            "sample_id": "design2code:blank",
            "prediction": "prediction.html",
            "ground_truth": "reference.html",
        },
        data_root,
        prediction_root,
        evaluator,
        raw_renderer=raw_renderer,
    )
    assert result["score"] == 0.0
    assert result["metrics"] == {
        "block_match": 0.0,
        "text": 0.0,
        "position": 0.0,
        "color": 0.0,
        "clip": 0.0,
    }
    assert result["render_status"] == "all_white_prediction"
    assert result["preprocess_fallback"] is False


def test_destructive_preprocessing_uses_audited_fallback(tmp_path):
    data_root = tmp_path / "data"
    prediction_root = tmp_path / "predictions"
    data_root.mkdir()
    prediction_root.mkdir()
    (data_root / "reference.html").write_text("<html>reference</html>", encoding="utf-8")
    (prediction_root / "prediction.html").write_text("<html>visible</html>", encoding="utf-8")

    def save_visible(path):
        image = Image.new("RGB", (2, 2), "white")
        image.putpixel((0, 0), (0, 0, 0))
        image.save(path)

    def destructive_evaluator(payload, debug):
        prediction = Path(payload[0][0])
        reference = Path(payload[1])
        Image.new("RGB", (2, 2), "white").save(prediction.with_suffix(".png"))
        save_visible(reference.with_suffix(".png"))
        return [[0.0, 0.2, (0.0, 0.0, 0.0, 0.0, 1.0)]]

    def fallback_evaluator(payload, debug):
        prediction = Path(payload[0][0])
        reference = Path(payload[1])
        save_visible(prediction.with_suffix(".png"))
        save_visible(reference.with_suffix(".png"))
        return [[1.0, 0.6, (0.1, 0.2, 0.3, 0.4, 0.5)]]

    def raw_renderer(html, png):
        save_visible(png)

    result = evaluate_record(
        {
            "sample_id": "design2code:preprocess-fallback",
            "prediction": "prediction.html",
            "ground_truth": "reference.html",
        },
        data_root,
        prediction_root,
        destructive_evaluator,
        fallback_evaluator=fallback_evaluator,
        raw_renderer=raw_renderer,
    )
    assert result["score"] == 0.6
    assert result["metrics"]["clip"] == 0.5
    assert result["render_status"] == "ok"
    assert result["preprocess_fallback"] is True


def test_all_white_reference_remains_a_hard_failure(tmp_path):
    data_root = tmp_path / "data"
    prediction_root = tmp_path / "predictions"
    data_root.mkdir()
    prediction_root.mkdir()
    (data_root / "reference.html").write_text("<html>reference</html>", encoding="utf-8")
    (prediction_root / "prediction.html").write_text("<html>prediction</html>", encoding="utf-8")

    def evaluator(payload, debug):
        prediction = Path(payload[0][0])
        reference = Path(payload[1])
        prediction_image = Image.new("RGB", (2, 2), "white")
        prediction_image.putpixel((0, 0), (0, 0, 0))
        prediction_image.save(prediction.with_suffix(".png"))
        Image.new("RGB", (2, 2), "white").save(reference.with_suffix(".png"))
        return [[1.0, 1.0, (1.0, 1.0, 1.0, 1.0, 1.0)]]

    with pytest.raises(RuntimeError, match="all-white fallback"):
        evaluate_record(
            {
                "sample_id": "design2code:white-reference",
                "prediction": "prediction.html",
                "ground_truth": "reference.html",
            },
            data_root,
            prediction_root,
            evaluator,
        )


def test_blank_upstream_fallback_is_rejected(tmp_path):
    screenshot = tmp_path / "blank.png"
    Image.new("RGB", (1280, 960), "white").save(screenshot)
    with pytest.raises(RuntimeError, match="all-white fallback"):
        validate_rendered_screenshot(screenshot)


def test_evaluator_system_handler_controls_screenshots_and_cleanup(tmp_path):
    calls = []
    handler = evaluator_system_handler(lambda html, png: calls.append((html, png)))
    assert handler("python3 metrics/screenshot_single.py --html input.html --png output.png") == 0
    assert calls == [(Path("input.html"), Path("output.png"))]
    first = tmp_path / "first.tmp"
    second = tmp_path / "second.tmp"
    first.touch()
    second.touch()
    assert handler(f"rm {first} {second}") == 0
    assert not first.exists() and not second.exists()
    with pytest.raises(RuntimeError, match="Unexpected Design2Code system command"):
        handler("python3 arbitrary.py --html input.html --png output.png")


def test_renderer_viewport_diagnostic_mode_disables_full_page(tmp_path):
    html = tmp_path / "page.html"
    output = tmp_path / "page.png"
    html.write_text("<html><body>viewport</body></html>", encoding="utf-8")
    seen_kwargs = []

    class Page:
        def route(self, *args, **kwargs):
            return None

        def goto(self, *args, **kwargs):
            return None

        def screenshot(self, *, path, **kwargs):
            seen_kwargs.append(kwargs)
            Path(path).write_bytes(b"png")

    class Context:
        def new_page(self):
            return Page()

        def close(self):
            return None

    class Browser:
        def new_context(self, **kwargs):
            return Context()

    renderer = PlaywrightRenderer((1920, 1080), True, full_page=False)
    renderer._browser = Browser()
    renderer(html, output)
    assert seen_kwargs and seen_kwargs[0]["full_page"] is False


def test_segmented_color_pool_handles_4096_and_4097_without_collision(tmp_path):
    class FakeColorPool:
        def __init__(self, offset=0):
            vals = list(range(10, 251, 16))
            self.pool = [
                f"{(r + offset) % 256:02X}{(g + offset) % 256:02X}{(b + offset) % 256:02X}"
                for r in vals for g in vals for b in vals
            ]

        def pop_color(self):
            if not self.pool:
                raise NotImplementedError
            return self.pool.pop()

    for n in (4095, 4096, 4097):
        spans = "".join(f"<span>x{i}</span>" for i in range(n))
        html = f"<html><body><div>{spans}</div></body></html>"
        total_tags, owners = find_text_owner_tag_indices(html)
        assert total_tags == n + 1  # outer div + n spans
        assert len(owners) == n  # only the n spans own direct non-empty text
        chunks = partition_owner_indices(owners, COLOR_POOL_CAPACITY)
        expected_chunks = 1 if n <= 4096 else 2
        assert len(chunks) == expected_chunks
        flat = [i for c in chunks for i in c]
        assert len(flat) == len(set(flat)) == n  # strictly disjoint, full coverage
        for c_idx, chunk in enumerate(chunks):
            out_p = tmp_path / f"seg_{n}_{c_idx}.html"
            stats = process_html_for_chunk(html, out_p, set(chunk), FakeColorPool, offset=0)
            assert stats["assigned"] == len(chunk)
            assert stats["unique_colors"] == len(chunk)  # zero collisions
            assert "#FFFFFF" not in {c.upper() for c in FakeColorPool(0).pool}
