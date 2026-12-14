"""Small regression tests; no real dataset, GPU, downloads, or W&B/API calls."""
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.metrics import confusion_counts, test_metrics as write_metrics


class DataTests(unittest.TestCase):
    def test_preprocessing_and_split(self):
        from datasets import Dataset
        from src import data

        rows = Dataset.from_dict({"observation_1": ["A!", "B"],
                                  "observation_2": ["C", "D"],
                                  "hypothesis_1": ["E", "F"],
                                  "hypothesis_2": ["G", "H"], "label": [1, 2]})
        tokenizer = MagicMock(return_value={"input_ids": [0, 1], "attention_mask": [1, 1]})
        with patch.object(data, "load_from_disk", return_value=rows) as load:
            encoded = data.load_data(tokenizer, "train")
            load.assert_called_once_with(str(data.ROOT / "data/art/train"))
            self.assertEqual(encoded["labels"][:], [0, 1])
            tokenizer.assert_any_call("Observation 1: A! </s> Observation 2: C </s> "
                                      "Hypothesis 1: E </s> Hypothesis 2: G", truncation=False)
            tokenizer.return_value = {"input_ids": [0] * 513}
            with self.assertRaises(ValueError):
                data.load_data(tokenizer, "train")

    def test_dynamic_padding(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast, DataCollatorWithPadding

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "a": 2}, unk_token="<unk>")),
            pad_token="<pad>", unk_token="<unk>")
        batch = DataCollatorWithPadding(tokenizer)([
            {"input_ids": [2, 2], "attention_mask": [1, 1], "labels": 0},
            {"input_ids": [2], "attention_mask": [1], "labels": 1},
        ])
        self.assertEqual(batch["input_ids"].tolist(), [[2, 2], [2, 0]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1], [1, 0]])
        self.assertEqual(batch["labels"].tolist(), [0, 1])

    def test_stratified_subset(self):
        from datasets import Dataset
        from src.train import training_subset

        dataset = Dataset.from_dict({"labels": [0] * 60 + [1] * 40, "id": list(range(100))})
        subset = training_subset(dataset)
        self.assertEqual(len(subset), 30)
        self.assertEqual(list(subset["labels"]).count(0), 18)
        self.assertEqual(len(set(subset["id"])), 30)
        self.assertEqual(list(subset["id"]), list(training_subset(dataset)["id"]))


class ModelTrainingTests(unittest.TestCase):
    def test_model_and_epoch(self):
        import torch
        from transformers import RobertaConfig, get_linear_schedule_with_warmup
        from src import model, train

        config = RobertaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                               num_attention_heads=2, intermediate_size=32, num_labels=2,
                               hidden_dropout_prob=0, classifier_dropout=0)
        with patch.object(model.AutoConfig, "from_pretrained", return_value=config) as factory:
            network = model.build_model(False, 0, 0)
            factory.assert_called_once_with(model.MODEL_NAME, num_labels=2,
                                            hidden_dropout_prob=0, classifier_dropout=0)
            with patch.object(model.AutoModelForSequenceClassification, "from_pretrained") as load:
                self.assertIs(model.build_model(True, 0, 0), load.return_value)
                load.assert_called_once_with(model.MODEL_NAME, config=config)
        batch = {"input_ids": torch.tensor([[0, 5, 2], [0, 6, 2]]),
                 "attention_mask": torch.ones(2, 3, dtype=torch.long), "labels": torch.tensor([0, 1])}
        self.assertEqual(tuple(network(**batch).logits.shape), (2, 2))
        optimizer = torch.optim.AdamW(network.parameters(), lr=0.001)
        scheduler = get_linear_schedule_with_warmup(optimizer, 0, 2)
        before = [p.detach().clone() for p in network.parameters()]
        # The production epoch targets CUDA; keep the tiny test on CPU.
        original_to = torch.Tensor.to

        def cpu_to(tensor, *args, **kwargs):
            if args and isinstance(args[0], str) and args[0] == "cuda":
                return tensor
            return original_to(tensor, *args, **kwargs)

        with patch.object(torch.Tensor, "to", cpu_to), \
             patch.object(torch, "autocast", return_value=nullcontext()):
            loss, accuracy = train.run_epoch(network, [batch], optimizer, scheduler)
            self.assertTrue(torch.isfinite(torch.tensor(loss)))
            self.assertIn(accuracy, (0, 0.5, 1))
            self.assertTrue(any(not torch.equal(p, old) for p, old in zip(network.parameters(), before)))
            self.assertEqual(scheduler.last_epoch, 1)
            after = [p.detach().clone() for p in network.parameters()]
            loss, accuracy = train.run_epoch(network, [batch])
            self.assertTrue(torch.isfinite(torch.tensor(loss)))
            self.assertFalse(network.training)
            self.assertTrue(all(torch.equal(p, old) for p, old in zip(network.parameters(), after)))

    def test_hpo_parameters(self):
        import optuna
        from src.hpo import suggest_params

        params = {"lr": 1e-5, "weight_decay": 0.1, "hidden_dropout": 0.15,
                  "classifier_dropout": 0.2, "warmup_ratio": 0.1}
        self.assertEqual(suggest_params(optuna.trial.FixedTrial(params)), params)

    def test_full_hpo_retrains_distinct_best(self):
        import optuna
        from src import hpo

        best = {"lr": 1e-5, "weight_decay": .1, "hidden_dropout": .1,
                "classifier_dropout": .2, "warmup_ratio": .1}
        second = {**best, "lr": 1e-4}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "studies").mkdir()
            storage = f"sqlite:///{root / 'studies/hpo.sqlite3'}"
            study = optuna.create_study(study_name="random-subset30", storage=storage,
                                        direction="maximize")
            for params, score in [(best, .8), (best, .9), (second, .7)]:
                fixed = optuna.trial.FixedTrial(params)
                hpo.suggest_params(fixed)
                study.add_trial(optuna.trial.create_trial(params=params,
                    distributions=fixed.distributions, value=score))
            with (patch.object(hpo, "ROOT", root),
                  patch.object(hpo, "train_model", return_value=(.75, "synthetic.pt")) as train,
                  patch.object(sys, "argv", ["hpo", "--full", "--top-k", "2"])):
                hpo.main()
                self.assertEqual(train.call_count, 2)
                for call, params in zip(train.call_args_list, (best, second)):
                    self.assertEqual(call.args, (False,))
                    self.assertFalse(call.kwargs["subset"])
                    self.assertEqual({key: call.kwargs[key] for key in params}, params)
                hpo.main()
                self.assertEqual(train.call_count, 2)


class LLMTests(unittest.TestCase):
    def test_answer_parser(self):
        from src.llm import parse_answer

        for text, expected in [("2", 2), ("**1**\n\nExplanation with H2.", 1),
                               ("Explanation\nAnswer: 2", 2), ("Hypothesis 2 is more plausible.", 2),
                               ("H1 is the clear choice.", 1), ("Answer: 1\nAnswer: 2", None),
                               ("1 or 2", None), ("There are 2 options.", None), ("", None)]:
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text), expected)

    def test_api_request(self):
        from src import llm

        with patch.object(llm, "urlopen") as open_url, patch.dict("os.environ", {"STRATA_API_KEY": "dummy"}):
            open_url.return_value.__enter__.return_value.read.return_value = b'{"ok": true}'
            self.assertEqual(llm.request("/v1/chat/completions", {"temperature": 0}), {"ok": True})
            request = open_url.call_args.args[0]
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(json.loads(request.data), {"temperature": 0})
            self.assertEqual(request.get_header("Authorization"), "Bearer dummy")

    def test_few_shot_and_templates(self):
        from datasets import Dataset
        from src import llm

        row = {"observation_1": "First", "observation_2": "Last",
               "hypothesis_1": "One", "hypothesis_2": "Two", "label": 1}
        dataset = Dataset.from_list([{**row, "observation_1": str(i)} for i in range(10)])
        with patch.object(llm, "load_from_disk", return_value=dataset) as load:
            examples = llm.few_shot_examples()
            load.assert_called_once_with(str(llm.ROOT / "data/art/train"))
            self.assertEqual(examples.count("Answer: 1"), 5)
            self.assertEqual(examples, llm.few_shot_examples())
        for name in ("zero_shot", "zero_shot_detailed", "few_shot", "reasoning", "few_shot_reasoning"):
            path = llm.ROOT / "prompts" / f"{name}.txt"
            self.assertTrue(path.is_file(), f"Missing prompt: {path}")
            prompt = path.read_text().format(examples=examples, **row)
            for value in ("First", "Last", "One", "Two"):
                self.assertIn(value, prompt)


class EvaluationTests(unittest.TestCase):
    def test_confusion_and_metrics(self):
        labels, predictions = [1, 1, 2, 2], [1, None, 1, 2]
        self.assertEqual(confusion_counts(labels, predictions), [[1, 0, 1], [1, 1, 0]])
        for bad in [([], []), ([1], []), ([0], [1]), ([1], [3])]:
            with self.assertRaises(ValueError):
                confusion_counts(*bad)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"wandb": MagicMock()}):
            run = MagicMock(id="synthetic")
            path = Path(tmp) / "test.jsonl"
            write_metrics(run, path, labels, predictions, {})
            result = json.loads(path.with_suffix(".metrics.json").read_text())
            self.assertEqual(result["test/accuracy"], 0.5)
            self.assertEqual(result["test/invalid_rate"], 0.25)
            self.assertEqual(run.log.call_count, 2)

    def test_selection_and_freeze(self):
        import optuna
        from src import final_eval

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "outputs/final_test"
            selection = directory / "selection.json"
            (root / "studies").mkdir()
            (root / "checkpoints").mkdir()
            (root / "prompts").mkdir()
            (root / "outputs/llm").mkdir(parents=True)
            (root / "prompts/reasoning.txt").write_text("Synthetic prompt")
            for name in ("rb", "pb", "rfull", "pfull"):
                (root / f"checkpoints/{name}.pt").touch()
            storage = f"sqlite:///{root / 'studies/hpo.sqlite3'}"
            for name, score, checkpoint in [("random", .6, "rfull"), ("pretrained", .8, "pfull")]:
                study = optuna.create_study(study_name=f"{name}-full", storage=storage, direction="maximize")
                study.add_trial(optuna.trial.create_trial(value=score, user_attrs={
                    "checkpoint": str(root / f"checkpoints/{checkpoint}.pt")}))
            (root / "outputs/llm/l.jsonl").write_text("\n".join(
                json.dumps({"index": i, "label": 1, "prediction": 1}) for i in range(1000)))
            summaries = {"rb": {"best_val_accuracy": .5}, "pb": {"best_val_accuracy": .9},
                         "l": {"val/accuracy": 1.0}}
            with patch.multiple(final_eval, ROOT=root, DIRECTORY=directory, SELECTION=selection), \
                 patch.object(final_eval, "summary", side_effect=summaries.__getitem__):
                final_eval.select_models({"random": "rb", "pretrained": "pb"}, "l")
                result = json.loads(selection.read_text())
                self.assertEqual(result["random"]["run_id"], "rfull")
                self.assertEqual(result["pretrained"]["run_id"], "pb")
                self.assertEqual(result["llm"]["validation_accuracy"], 1.0)
                with self.assertRaises(FileExistsError):
                    final_eval.select_models({"random": "rb", "pretrained": "pb"}, "l")


if __name__ == "__main__":
    unittest.main()
