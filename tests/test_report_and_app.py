"""Tests for the generated model card and the Streamlit app, with and without results."""

import json

import pytest
from streamlit.testing.v1 import AppTest

import config
from eval.model_card import build_card, results_table, update_readme
from pricer.results import RESULT_FILES, save_results

APP = str(config.ROOT / "streamlit_app.py")


@pytest.fixture
def fake_results(tmp_path):
    """Made-up results in a temporary folder. They never touch the real results/."""
    predictions = [
        {"title": "Lamp", "true_price": 20.0, "prediction": 25.0, "raw_answer": "25"},
        {"title": "Desk", "true_price": 90.0, "prediction": None, "raw_answer": "no idea"},
    ]
    for file_name in RESULT_FILES:
        save_results(tmp_path / file_name, {"model_id": "test/model"}, predictions)
    log = {
        "date": "2000-01-01", "adapter_repo": "me/adapter", "dataset_repo": "me/data",
        "gpu": "T4", "n_train": 10, "n_validation": 2, "steps": 20, "batch_size": 8,
        "gradient_accumulation": 2, "learning_rate": 0.0002, "max_length": 384,
        "lora": {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": ["q_proj"]},
        "trainable_parameters": 100, "total_parameters": 1000, "train_minutes": 1.5,
        "history": [
            {"step": 10, "loss": 2.0},
            {"step": 20, "loss": 1.0},
            {"step": 20, "eval_loss": 1.2},
            {"step": 20, "train_runtime": 90.0},
        ],
    }
    (tmp_path / "training_log.json").write_text(json.dumps(log))
    return tmp_path


def test_missing_results_are_shown_as_tbd(tmp_path):
    assert results_table(tmp_path).count("TBD after training run") == 3
    assert "TBD after training run" in build_card(tmp_path)


def test_card_uses_the_numbers_from_the_files(fake_results):
    card = build_card(fake_results)
    assert card.startswith("---\nbase_model:")
    assert "| $5.00 | $5.00 | 0.0% | 2 | 1 |" in card
    assert "Last validation loss: 1.2000" in card
    assert "TBD" not in card


def test_update_readme_only_changes_the_marked_part():
    readme = "top\n<!-- RESULTS START -->\nold\n<!-- RESULTS END -->\nbottom"
    new = update_readme(readme, "new")
    assert new == "top\n<!-- RESULTS START -->\nnew\n<!-- RESULTS END -->\nbottom"
    assert update_readme(new, "new") == new


def test_app_without_results_or_key(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    app.text_input[0].set_value("Lamp")
    app.button[0].click().run()
    assert not app.exception
    assert any("GROQ_API_KEY" in info.value for info in app.info)


def test_app_with_results(fake_results, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", fake_results)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert app.dataframe[0].value["Average error (MAE)"].tolist() == ["$5.00"] * 3
    assert len(app.dataframe[1].value) == 2


def test_example_product_gets_a_price_label(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setattr("pricer.groq_price.ask_groq", lambda client, model, prompt: "45")
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.session_state["title"] = "<b>Lamp</b>"
    app.button[0].click().run()
    assert not app.exception
    label = app.get("html")[0].proto.body
    assert "$45.00" in label
    assert "&lt;b&gt;Lamp" in label  # typed HTML is shown as text
