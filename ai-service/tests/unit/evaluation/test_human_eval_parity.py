"""Regression tests for app.evaluation.human_eval.

Covers:
- EvaluationDatabase parent-dir creation, close()/context-manager lifecycle, reconnect safety
- EvaluationTask empty alternatives=[] round-trip preservation
- EvaluationResponse and EvaluatorProfile field/range/NaN validation
- TaskGenerator input validation (tasks_per_game, model_id)
- EvaluationAnalyzer.compute_model_preference bidirectional A/B aggregation and tie -> None
- EvaluationAnalyzer.get_problematic_positions HAVING AVG filtering and comma-safe annotations
- EvaluationAnalyzer.generate_training_signal SQL NULL ai_move handling and min_confidence validation
- EvaluationAnalyzer.compute_inter_rater_agreement preference-task support
- HumanEvalServer stale pending_tasks skipping, HTTP 400 validation, port validation, and clean server_close
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from app.evaluation.human_eval import (
    EvaluationAnalyzer,
    EvaluationDatabase,
    EvaluationResponse,
    EvaluationTask,
    EvaluationType,
    EvaluatorProfile,
    HumanEvalServer,
    TaskGenerator,
)


def _invoke_handler(
    handler_cls: type,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, object]]:
    """Invoke a BaseHTTPRequestHandler subclass in-process without opening a socket."""
    handler = object.__new__(handler_cls)
    handler.path = path
    handler.headers = headers if headers is not None else {}
    handler.rfile = io.BytesIO(body or b"")
    handler.wfile = io.BytesIO()

    status_holder: list[int] = []
    handler.send_response = lambda code, _msg=None: status_holder.append(code)  # type: ignore[method-assign]
    handler.send_header = lambda _k, _v: None  # type: ignore[method-assign]
    handler.end_headers = lambda: None  # type: ignore[method-assign]

    if method == "GET":
        handler.do_GET()
    elif method == "POST":
        handler.do_POST()
    else:
        raise ValueError(f"Unsupported method {method}")

    raw = handler.wfile.getvalue().decode("utf-8")
    payload = json.loads(raw) if raw else {}
    return status_holder[0], payload


class TestHumanEvalParity:
    """Parity and correctness regressions for app.evaluation.human_eval."""

    def test_database_creates_parent_dir_and_supports_close_and_context_manager(
        self, tmp_path: Path
    ) -> None:
        """EvaluationDatabase must create parent dirs and support close() + context manager."""
        db_path = tmp_path / "nested" / "sub" / "eval.db"
        with EvaluationDatabase(db_path) as db:
            db.create_evaluator(EvaluatorProfile("e1", "Alice"))
            assert db.get_evaluator("e1") is not None

        # After __exit__ / close(), accessing conn must transparently reconnect cleanly
        assert db.get_evaluator("e1") is not None
        db.close()

    def test_get_task_preserves_empty_alternatives_list(self, tmp_path: Path) -> None:
        """An explicit empty alternatives=[] list must round-trip as [], not None."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            task = EvaluationTask(
                task_id="t_empty_alt",
                eval_type=EvaluationType.MOVE_QUALITY,
                model_id="m1",
                position_data={"board": []},
                ai_move=7,
                alternatives=[],
            )
            db.create_task(task)
            loaded = db.get_task("t_empty_alt")
            assert loaded is not None
            assert loaded.alternatives == []
        finally:
            db.close()

    def test_evaluation_response_validates_rating_preference_confidence_and_time(self) -> None:
        """EvaluationResponse must reject out-of-range rating, bad preference, NaN confidence, negative time."""
        with pytest.raises(ValueError, match="rating"):
            EvaluationResponse("t1", "e1", rating=-1)
        with pytest.raises(ValueError, match="rating"):
            EvaluationResponse("t1", "e1", rating=6)
        with pytest.raises(ValueError, match="rating"):
            EvaluationResponse("t1", "e1", rating=True)
        with pytest.raises(ValueError, match="preference"):
            EvaluationResponse("t1", "e1", preference="invalid")
        with pytest.raises(ValueError, match="confidence"):
            EvaluationResponse("t1", "e1", confidence=float("nan"))
        with pytest.raises(ValueError, match="confidence"):
            EvaluationResponse("t1", "e1", confidence=1.5)
        with pytest.raises(ValueError, match="time_spent_seconds"):
            EvaluationResponse("t1", "e1", time_spent_seconds=-2.0)

    def test_evaluator_profile_validates_fields(self) -> None:
        """EvaluatorProfile must reject empty ID/name, NaN/out-of-range agreement, negative counts."""
        with pytest.raises(ValueError, match="evaluator_id"):
            EvaluatorProfile("", "Alice")
        with pytest.raises(ValueError, match="name"):
            EvaluatorProfile("e1", "   ")
        with pytest.raises(ValueError, match="agreement_score"):
            EvaluatorProfile("e1", "Alice", agreement_score=float("nan"))
        with pytest.raises(ValueError, match="evaluations_completed"):
            EvaluatorProfile("e1", "Alice", evaluations_completed=-1)

    def test_task_generator_validates_tasks_per_game_and_model_ids(self, tmp_path: Path) -> None:
        """TaskGenerator must reject tasks_per_game <= 0 and empty model_id."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            gen = TaskGenerator(db)
            with pytest.raises(ValueError, match="tasks_per_game"):
                gen.create_batch_from_games("m1", [{"moves": [1, 2, 3]}], tasks_per_game=0)
            with pytest.raises(ValueError, match="tasks_per_game"):
                gen.create_batch_from_games("m1", [{"moves": [1, 2, 3]}], tasks_per_game=-1)
            with pytest.raises(ValueError, match="model_id"):
                gen.create_move_quality_task("   ", {}, ai_move=1)
        finally:
            db.close()

    def test_compute_model_preference_bidirectional_and_tie_returns_none(
        self, tmp_path: Path
    ) -> None:
        """compute_model_preference must combine (A,B) and reversed (B,A) tasks and return None on tie."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            db.create_evaluator(EvaluatorProfile("e1", "Alice"))
            gen = TaskGenerator(db)

            # Orientation 1: model_a is A, model_b is B -> preference 'a' means model_a won
            t1 = gen.create_preference_task("model_a", "model_b", {}, 1, 2)
            db.submit_response(EvaluationResponse(t1.task_id, "e1", preference="a"))

            # Orientation 2 (swapped): model_b is A, model_a is B -> preference 'b' ALSO means model_a won!
            t2 = gen.create_preference_task("model_b", "model_a", {}, 2, 1)
            db.submit_response(EvaluationResponse(t2.task_id, "e1", preference="b"))

            analyzer = EvaluationAnalyzer(db)
            pref = analyzer.compute_model_preference("model_a", "model_b")
            assert pref["model_a_wins"] == 2
            assert pref["model_b_wins"] == 0
            assert pref["total"] == 2
            assert pref["preferred_model"] == "model_a"

            # Add 2 wins for model_b -> 2 vs 2 tie -> preferred_model must be None!
            t3 = gen.create_preference_task("model_a", "model_b", {}, 1, 2)
            t4 = gen.create_preference_task("model_b", "model_a", {}, 2, 1)
            db.submit_response(EvaluationResponse(t3.task_id, "e1", preference="b"))
            db.submit_response(EvaluationResponse(t4.task_id, "e1", preference="a"))

            tied_pref = analyzer.compute_model_preference("model_a", "model_b")
            assert tied_pref["model_a_wins"] == 2
            assert tied_pref["model_b_wins"] == 2
            assert tied_pref["preferred_model"] is None
        finally:
            db.close()

    def test_get_problematic_positions_uses_task_average_not_single_outlier(
        self, tmp_path: Path
    ) -> None:
        """A task with ratings [5, 5, 2] (avg 4.0) must NOT be flagged as problematic at threshold 2."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            for eid in ("e1", "e2", "e3"):
                db.create_evaluator(EvaluatorProfile(eid, eid))
            gen = TaskGenerator(db)
            good_task = gen.create_move_quality_task("m1", {"turn": 1}, ai_move=10)
            bad_task = gen.create_move_quality_task("m1", {"turn": 2}, ai_move=11)

            # Good task: ratings 5, 5, 2 -> avg 4.0 > 2
            db.submit_response(EvaluationResponse(good_task.task_id, "e1", rating=5))
            db.submit_response(EvaluationResponse(good_task.task_id, "e2", rating=5))
            db.submit_response(EvaluationResponse(good_task.task_id, "e3", rating=2))

            # Bad task: ratings 1, 2 -> avg 1.5 <= 2
            db.submit_response(EvaluationResponse(bad_task.task_id, "e1", rating=1))
            db.submit_response(EvaluationResponse(bad_task.task_id, "e2", rating=2))

            analyzer = EvaluationAnalyzer(db)
            problems = analyzer.get_problematic_positions("m1", rating_threshold=2)
            assert [p["task_id"] for p in problems] == [bad_task.task_id]
            assert problems[0]["avg_rating"] == pytest.approx(1.5)
        finally:
            db.close()

    def test_get_problematic_positions_preserves_commas_in_annotations(
        self, tmp_path: Path
    ) -> None:
        """Annotations containing commas must not be split into broken fragments."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            db.create_evaluator(EvaluatorProfile("e1", "Alice"))
            gen = TaskGenerator(db)
            task = gen.create_move_quality_task("m1", {"turn": 5}, ai_move=12)
            note = "Missed fork, lost tempo, hung center"
            db.submit_response(EvaluationResponse(task.task_id, "e1", rating=1, annotation=note))

            analyzer = EvaluationAnalyzer(db)
            problems = analyzer.get_problematic_positions("m1", rating_threshold=2)
            assert len(problems) == 1
            assert problems[0]["annotations"] == [note]
        finally:
            db.close()

    def test_generate_training_signal_handles_null_ai_move_and_validates_min_confidence(
        self, tmp_path: Path
    ) -> None:
        """Suggested moves on annotation tasks (ai_move=None) must be included; NaN min_confidence raises."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            db.create_evaluator(EvaluatorProfile("e1", "Alice"))
            gen = TaskGenerator(db)
            annot_task = gen.create_annotation_task("m1", {"turn": 9}, ai_move=None)
            db.submit_response(
                EvaluationResponse(annot_task.task_id, "e1", suggested_move=24, confidence=0.9)
            )

            analyzer = EvaluationAnalyzer(db)
            with pytest.raises(ValueError, match="min_confidence"):
                analyzer.generate_training_signal(min_confidence=float("nan"))
            with pytest.raises(ValueError, match="min_confidence"):
                analyzer.generate_training_signal(min_confidence=1.5)

            signals = analyzer.generate_training_signal(min_confidence=0.7)
            assert len(signals) == 1
            assert signals[0]["better_move"] == 24
            assert signals[0]["ai_move"] is None
        finally:
            db.close()

    def test_compute_inter_rater_agreement_supports_preference_tasks(self, tmp_path: Path) -> None:
        """Inter-rater agreement must work on preference tasks where rating is None."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            db.create_evaluator(EvaluatorProfile("e1", "Alice"))
            db.create_evaluator(EvaluatorProfile("e2", "Bob"))
            gen = TaskGenerator(db)
            t1 = gen.create_preference_task("m_a", "m_b", {}, 1, 2)
            db.submit_response(EvaluationResponse(t1.task_id, "e1", preference="a"))
            db.submit_response(EvaluationResponse(t1.task_id, "e2", preference="a"))

            analyzer = EvaluationAnalyzer(db)
            assert analyzer.compute_inter_rater_agreement([t1.task_id]) == pytest.approx(1.0)
        finally:
            db.close()

    def test_http_server_skips_stale_pending_tasks_and_validates_post_payload(
        self, tmp_path: Path
    ) -> None:
        """GET /api/task skips stale IDs; POST /api/response returns HTTP 400 on malformed/invalid body."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            gen = TaskGenerator(db)
            real_task = gen.create_move_quality_task("m1", {"turn": 1}, ai_move=3)
            server = HumanEvalServer(db)
            server.pending_tasks.append("nonexistent-stale-id")
            server.add_tasks([real_task])
            handler_cls = server.create_handler()

            status, payload = _invoke_handler(handler_cls, "GET", "/api/task?evaluator=e1")
            assert status == 200
            assert payload["task_id"] == real_task.task_id

            # Missing Content-Length must return 400 cleanly (not crash)
            st_missing, err_missing = _invoke_handler(handler_cls, "POST", "/api/response", body=b"")
            assert st_missing == 400
            assert "error" in err_missing

            # Malformed JSON must return 400
            bad_json = b"{not-json"
            st_bad, _ = _invoke_handler(
                handler_cls,
                "POST",
                "/api/response",
                body=bad_json,
                headers={"Content-Length": str(len(bad_json))},
            )
            assert st_bad == 400

            # Invalid rating value must return 400
            invalid_body = json.dumps(
                {"task_id": real_task.task_id, "evaluator_id": "e1", "rating": 99}
            ).encode()
            st_val, _ = _invoke_handler(
                handler_cls,
                "POST",
                "/api/response",
                body=invalid_body,
                headers={"Content-Length": str(len(invalid_body))},
            )
            assert st_val == 400
        finally:
            db.close()

    def test_http_server_validates_port_and_closes_without_shutdown_deadlock(
        self, tmp_path: Path
    ) -> None:
        """HumanEvalServer validates port bounds and uses server_close() (not same-thread shutdown())."""
        db = EvaluationDatabase(tmp_path / "eval.db")
        try:
            with pytest.raises(ValueError, match="port"):
                HumanEvalServer(db, port=-1)
            with pytest.raises(ValueError, match="port"):
                HumanEvalServer(db, port=70000)

            server = HumanEvalServer(db, port=8089)
            fake_http = MagicMock()
            fake_http.serve_forever.side_effect = KeyboardInterrupt
            with patch("app.evaluation.human_eval.HTTPServer", return_value=fake_http):
                server.run()

            fake_http.server_close.assert_called_once()
            fake_http.shutdown.assert_not_called()
        finally:
            db.close()
