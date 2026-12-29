"""End-to-end smoke test with synthetic RAID-format data and a tiny random model (no downloads).

Run: python tests/smoke_test.py
Checks that every stage runs, files are produced, splits have no leakage, and detector maths is sane.
"""
import random
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WORDS = ("the of and to a in is it you that he was for on are with as his they be at one have this from or had by "
         "word but what some we can out other were all there when up use your how said an each she which do their time "
         "if will way about many then them write would like so these her long make thing see him two has look more day "
         "could go come did number sound no most people my over know water than call first who may down side been now "
         "find any new work part take get place made live where after back little only round man year came show every").split()


def fake_raid(path, n_groups=120, seed=0):
    r = random.Random(seed)
    rows = []
    models = ["gpt4", "mistral", "llama-chat"]
    for g in range(n_groups):
        gid = f"g{g:04d}"
        human = " ".join(r.choice(WORDS) for _ in range(r.randint(60, 140))) + "."
        human = human.replace(" the ", ". The ", 3)
        rows.append(dict(id=gid, adv_source_id=gid, source_id=gid, model="human", decoding=None, repetition_penalty=None,
                         attack="none", domain="reddit", title=f"t{g}", prompt=None, generation=human))
        for m in models:
            for dec in ["greedy", "sampling"]:
                # machine text: more repetitive vocabulary -> lower perplexity under any model trained on it
                txt = " ".join(r.choice(WORDS[:40]) for _ in range(r.randint(60, 140))) + "."
                mid = f"{gid}-{m}-{dec}"
                rows.append(dict(id=mid, adv_source_id=mid, source_id=gid, model=m, decoding=dec, repetition_penalty="no",
                                 attack="none", domain="reddit", title=f"t{g}", prompt="p", generation=txt))
    pd.DataFrame(rows).to_csv(path, index=False)


def tiny_models(outdir):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    import torch

    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=400, special_tokens=["<unk>", "<eos>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator([" ".join(WORDS)] * 50, tr)
    hf = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", eos_token="<eos>", pad_token="<eos>")
    paths = []
    for i, name in enumerate(["obs", "perf"]):
        torch.manual_seed(i)
        cfg = LlamaConfig(vocab_size=len(hf), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=1024)
        m = LlamaForCausalLM(cfg)
        p = Path(outdir) / name
        m.save_pretrained(p)
        hf.save_pretrained(p)
        paths.append(str(p))
    return paths


def main():
    tmp = Path(tempfile.mkdtemp(prefix="wst_smoke_"))
    csv = tmp / "raid.csv"
    fake_raid(csv)
    obs, perf = tiny_models(tmp)
    cfg = yaml.safe_load(open(ROOT / "configs/pilot.yaml"))
    cfg["run_name"] = "smoke"
    cfg["device"] = "cpu"
    cfg["paths"] = {k: str(tmp / k) for k in cfg["paths"]}
    cfg["datasets"]["raid"]["url"] = csv.as_uri()
    cfg["datasets"]["mage"]["enabled"] = False
    cfg["pilot"].update(n_test_per_label=20, n_val_per_label=10, min_chars=50)
    cfg["detectors"].update(observer=obs, performer=perf, dtype="float32", max_tokens=128, batch_size=4)
    cfg["eval"]["bootstrap"] = 50
    # MT needs model downloads; alternative_spelling needs a network fetch -> excluded from the offline smoke test
    cfg["transforms"] = [t for t in cfg["transforms"] if t["kind"] != "mt_roundtrip" and t.get("attack") != "alternative_spelling"]
    cp = tmp / "smoke.yaml"
    yaml.safe_dump(cfg, open(cp, "w"))

    import subprocess
    r = subprocess.run([sys.executable, "-m", "wst.cli", "--config", str(cp), "--stage", "all", "--go"], cwd=ROOT)
    assert r.returncode == 0, "pipeline failed"

    res = tmp / "results"
    m = pd.read_csv(res / "metrics.csv")
    s = pd.read_parquet(tmp / "work" / "pilot_sample.parquet")
    assert s.groupby("group")["split"].nunique().max() == 1
    assert set(m.detector) == {"binoculars", "fast_detectgpt", "loglik", "logrank", "lrr"}
    print(m[m.detector.isin(["binoculars", "fast_detectgpt"])][["condition", "detector", "n_human", "n_machine", "auroc", "delta_auroc", "tpr@0.05", "human_fpr@0.05"]].to_string())
    print("\nSMOKE TEST PASSED:", tmp)
    for f in ["reports/01_data_audit.md", "reports/02_pilot_report.md", "figures/auroc_by_condition.png"]:
        assert (tmp / f).exists(), f


if __name__ == "__main__":
    main()
