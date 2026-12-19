"""Runs the real training loop on a tiny random DistilBERT: no download, no GPU. Skipped without torch."""
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("datasets")
transformers = pytest.importorskip("transformers")


def test_checkpoint_is_selected_on_validation(tmp_path, monkeypatch):
    import transformer_model

    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "good", "bad", "film"] + [str(i) for i in range(10)]
    (tmp_path / "vocab.txt").write_text("\n".join(words))
    base = tmp_path / "base"
    vocab_arg = "vocab" if int(transformers.__version__.split(".")[0]) >= 5 else "vocab_file"
    transformers.DistilBertTokenizerFast(**{vocab_arg: str(tmp_path / "vocab.txt")}).save_pretrained(base)
    transformers.DistilBertForSequenceClassification(
        transformers.DistilBertConfig(vocab_size=len(words), dim=16, hidden_dim=32, n_layers=1, n_heads=2)
    ).save_pretrained(base)

    def frame(n):
        return pd.DataFrame({"text": [("good" if i % 2 else "bad") + f" film {i % 10}" for i in range(n)],
                             "label": [i % 2 for i in range(n)]})

    monkeypatch.setattr(transformer_model, "load_splits", lambda source: (frame(32), frame(12), frame(20)))
    trainer, result = transformer_model.train_transformer(
        source="sample", epochs=2, batch_size=8, model_name=str(base), max_length=16,
        model_out_dir=str(tmp_path / "model"), ckpt_dir=str(tmp_path / "ckpt"), results_dir=str(tmp_path / "results"))

    assert len(trainer.eval_dataset) == 12  # validation, not the 20 test rows
    assert trainer.state.best_model_checkpoint
    assert set(result) == {"validation", "test"}
    assert (tmp_path / "results" / "run_transformer_sample.json").exists()
    assert (tmp_path / "model" / "config.json").exists()
