from unittest.mock import MagicMock, patch
from src.adaption_ai import generate_countermeasures


def test_missing_api_key_uses_fallback(monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    res = generate_countermeasures(
        astronaut_id="CDR-01",
        forecast_curve=[60.0] * 12,
        scheduled_tasks=[{"task_name": "EVA", "hour_offset": 2}],
        sleep_debt_hours=4.0,
    )
    assert res["source"] == "Rule-Based Fallback"
    assert res["risk_level"] == "ELEVATED"
    assert len(res["conflicts"]) == 1


def test_ai_timeout_uses_fallback(monkeypatch):
    monkeypatch.setenv("ADAPTION_API_KEY", "test-key-not-real")
    with patch("src.adaption_ai.Adaption") as mock_cls:
        mock_cls.return_value.responses.create.side_effect = TimeoutError("timed out")
        res = generate_countermeasures("CDR-01", [50.0] * 12, [], 6.0)
        assert res["source"] == "Rule-Based Fallback"
        assert res["risk_level"] == "CRITICAL"


def test_ai_invalid_json_uses_fallback(monkeypatch):
    monkeypatch.setenv("ADAPTION_API_KEY", "test-key-not-real")
    with patch("src.adaption_ai.Adaption") as mock_cls:
        mock_resp = MagicMock()
        mock_resp.output_text = "not valid json"
        mock_cls.return_value.responses.create.return_value = mock_resp
        res = generate_countermeasures("CDR-01", [80.0] * 12, [], 0.0)
        assert res["source"] == "Rule-Based Fallback"
