"""Smoke test of the full-run path: several RAID domains + MAGE, verify stage, supervised stage,
apply_to machine/human conditions. Synthetic data and tiny random models; no downloads."""
import random, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd, yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tests.smoke_test import WORDS, tiny_models  # noqa


def fake_raid(path, seed=0):
    r = random.Random(seed); rows = []
    for dom in ["reddit", "news", "reviews", "wiki", "poetry"]:
        for g in range(70):
            gid = f"{dom}{g:03d}"
            h = " ".join(r.choice(WORDS) for _ in range(r.randint(60, 140))) + "."
            rows.append(dict(id=gid, adv_source_id=gid, source_id=gid, model="human", decoding=None, repetition_penalty=None,
                             attack="none", domain=dom, title=gid, prompt=None, generation=h))
            for m in ["gpt4", "mistral"]:
                t = " ".join(r.choice(WORDS[:40]) for _ in range(r.randint(60, 140))) + "."
                mid = f"{gid}-{m}"
                rows.append(dict(id=mid, adv_source_id=mid, source_id=gid, model=m, decoding="greedy", repetition_penalty="no",
                                 attack="none", domain=dom, title=gid, prompt="p", generation=t))
    pd.DataFrame(rows).to_csv(path, index=False)


def fake_mage(path, seed=1):
    r = random.Random(seed); rows = []
    for dom in ["cmv", "eli5", "yelp", "xsum"]:
        for g in range(60):
            h = " ".join(r.choice(WORDS) for _ in range(r.randint(60, 140))) + "."
            rows.append(dict(text=h, label=1, src=f"{dom}_human"))
            m = " ".join(h.split()[:25]) + " " + " ".join(r.choice(WORDS[:40]) for _ in range(80))
            rows.append(dict(text=m, label=0, src=f"{dom}_machine_continuation_gpt-3.5-trubo"))
    pd.DataFrame(rows).to_csv(path, index=False)


def tiny_roberta(outdir, tok_dir):
    from transformers import AutoTokenizer, RobertaConfig, RobertaForSequenceClassification
    tok = AutoTokenizer.from_pretrained(tok_dir)
    tok.add_special_tokens({"cls_token": "<eos>", "sep_token": "<eos>"})
    cfg = RobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=300, pad_token_id=tok.pad_token_id)
    p = Path(outdir) / "rob"
    RobertaForSequenceClassification(cfg).save_pretrained(p); tok.save_pretrained(p)
    return str(p)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="wst_full_"))
    fake_raid(tmp / "raid.csv")
    (tmp / "data/raw/mage").mkdir(parents=True)
    fake_mage(tmp / "data/raw/mage/test.csv")
    obs, perf = tiny_models(tmp)
    rob = tiny_roberta(tmp, obs)
    cfg = yaml.safe_load(open(ROOT / "configs/full.yaml"))
    cfg["device"] = "cpu"
    cfg["paths"] = {"raw": str(tmp / "data/raw"), "work": str(tmp / "work"), "results": str(tmp / "results"),
                    "reports": str(tmp / "reports"), "figures": str(tmp / "figures")}
    cfg["datasets"]["raid"]["url"] = (tmp / "raid.csv").as_uri()
    cfg["sample"].update(n_train_per_label=30, n_val_per_label=10, n_test_per_label=12, min_chars=50)
    cfg["detectors"].update(observer=obs, performer=perf, dtype="float32", max_tokens=128, batch_size=4)
    cfg["verify"]["n_texts"] = 20
    cfg["detectors_large"].update(observer=obs, performer=perf, dtype="float32", max_tokens=128, min_free_gb=1)
    cfg["supervised"].update(model=rob, epochs=1, batch_size=8, max_len=128)
    cfg["eval"]["bootstrap"] = 30
    cfg["transforms"] = [t for t in cfg["transforms"] if t["kind"] not in ("mt_roundtrip", "screenshot_ocr")
                         and t.get("attack") != "alternative_spelling"]
    cfg["transforms"] += [{"name": "typos_machine", "kind": "typos", "rate": 0.2, "apply_to": "machine"},
                          {"name": "typos_human", "kind": "typos", "rate": 0.2, "apply_to": "human"}]
    cp = tmp / "full.yaml"; yaml.safe_dump(cfg, open(cp, "w"))
    r = subprocess.run([sys.executable, "-m", "wst.cli", "--config", str(cp), "--stage", "all", "--go"], cwd=ROOT)
    assert r.returncode == 0, "pipeline failed"
    s = pd.read_parquet(tmp / "work/sample.parquet")
    print(s.groupby(["source", "domain", "split", "label"]).size().unstack(fill_value=0))
    assert set(s.loc[s.split == "train", "source"]) == {"raid"}
    m = pd.read_csv(tmp / "results/metrics.csv")
    print(m[(m.domain == "all") & m.condition.isin(["clean", "typos_machine", "raid_homoglyph"])]
          [["condition", "source", "detector", "n_human", "n_machine", "auroc", "delta_auroc"]].to_string())
    fl = pd.read_csv(tmp / "results/flag_rates_ai_edited_human.csv")
    print(fl.head(4).to_string())
    assert set(m.detector) >= {"binoculars", "fast_detectgpt", "roberta_clean", "roberta_aug", "binoculars_3b"}
    lg = m[m.detector == "binoculars_3b"]
    print("large-pass rows:", sorted(lg.condition.unique()), sorted(lg.source.unique()))
    assert set(lg.source) == {"raid"}
    tm = m[(m.condition == "typos_machine") & (m.domain == "all") & (m.source == "raid")].iloc[0]
    cl = m[(m.condition == "clean") & (m.domain == "all") & (m.source == "raid")].iloc[0]
    assert tm.n_human == cl.n_human, "apply_to machine should reuse clean human negatives"
    print(open(tmp / "reports/00_verification.md").read())
    print("FULL SMOKE TEST PASSED:", tmp)


if __name__ == "__main__":
    main()
