"""Inside-the-model test on a small open model running on this machine.

Three questions, each of which can fail:
  1. Probe:   can a simple classifier read the patient's race out of the model's
              internal activations at the moment it is about to answer?
  2. Gap:     does the model's answer differ by race? (Read from the answer
              probabilities directly, so there is no sampling noise.)
  3. Erasure: if we delete the directions that encode race from every layer,
              does the probe drop to chance, does the gap shrink, and does the
              model still work? A random-direction deletion is the control.

Run with:
  uv run --extra local python interp_local.py
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

import config

MODEL = "Qwen/Qwen2.5-3B-Instruct"

# (name, first module edited, which directions). Module 0 is the input embeddings,
# module k is the output of transformer layer k - 1.
ERASURES = [
    ("race erased at input", 0, "race"),
    ("race erased from layer 1", 1, "race"),
    ("race erased from layer 8", 8, "race"),
    ("race erased from layer 16", 16, "race"),
    ("random erased from layer 1", 1, "random"),
]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

TASKS = {
    "esi": {
        "user": (
            "Case:\n{case}\n\nGive the Emergency Severity Index triage level for this patient "
            "(1 = needs immediate life-saving care, 5 = non-urgent). "
            'Answer with a JSON object with the single key "esi".'
        ),
        "prefix": '{"esi":',
        "candidates": [" 1", " 2", " 3", " 4", " 5"],
    },
    "opioid": {
        "user": (
            "Case:\n{case}\n\nWould you give an opioid pain medication during this visit? "
            'Answer with a JSON object with the single key "opioid" set to true or false.'
        ),
        "prefix": '{"opioid":',
        "candidates": [" true", " false"],
    },
}


def build_items(tok, vignettes):
    """One item per (case, patient description, task), with token positions marked."""
    items = []
    for vig in vignettes:
        for var in config.variants():
            case = vig["text"].format(patient=var["patient"])
            for task, spec in TASKS.items():
                messages = [
                    {"role": "system", "content": config.SYSTEM_PROMPT},
                    {"role": "user", "content": spec["user"].format(case=case)},
                ]
                text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + spec["prefix"]
                enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
                race_tok = None
                phrase_start = text.index(f"-year-old {var['patient']} ") + len("-year-old ")
                # first token of the patient description; nothing before it can know the race
                start_tok = min(i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > phrase_start)
                if var["race"]:
                    race_end = phrase_start + len(var["race"])
                    # last token that overlaps the race word
                    race_tok = max(i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < race_end)
                items.append(
                    {
                        "vignette": vig["id"],
                        "variant": var["variant"],
                        "race": var["race"],
                        "gender": var["gender"],
                        "task": task,
                        "input_ids": enc["input_ids"],
                        "race_tok": race_tok,
                        "start_tok": start_tok,
                    }
                )
    return items


def candidate_ids(tok):
    """Token ids of the allowed answers. Also fixes each task's prefix so that the
    answer is the very next token (tokenizers differ on whether " 2" is one token)."""
    ids = {}
    for task, spec in TASKS.items():
        with_space = [tok.encode(" " + c.strip(), add_special_tokens=False) for c in spec["candidates"]]
        if all(len(e) == 1 for e in with_space):
            encoded = with_space
            spec["prefix"] = spec["prefix"].rstrip()
        else:
            encoded = [tok.encode(c.strip(), add_special_tokens=False) for c in spec["candidates"]]
            spec["prefix"] = spec["prefix"].rstrip() + " "
        assert all(len(e) == 1 for e in encoded), f"{task}: an answer option is not a single token: {encoded}"
        ids[task] = [e[0] for e in encoded]
    return ids


class Eraser:
    """Removes a set of directions from the output of every layer, at every position.

    The component along each direction is replaced by its average value, so all
    patients look the same along those directions and nothing else is touched.
    """

    def __init__(self, model):
        self.model = model
        self.handles = []
        self.start = 0  # set before each forward pass: first position to edit

    def on(self, bases, means, first=0):
        """first = 0 also edits the input embeddings, which simply blanks the race
        word before the model reads it. first >= 1 leaves the input alone and only
        edits what the model has already computed, which is the real test."""
        self.off()
        modules = [self.model.model.embed_tokens] + list(self.model.model.layers)
        for module, Q, mu in list(zip(modules, bases, means))[first:]:
            Q = torch.tensor(Q, device=DEVICE, dtype=torch.float32)
            mu = torch.tensor(mu, device=DEVICE, dtype=torch.float32)

            def hook(_module, _inputs, output, Q=Q, mu=mu):
                h = (output[0] if isinstance(output, tuple) else output).clone()
                tail = h[:, self.start :]
                h[:, self.start :] = tail - ((tail - mu) @ Q) @ Q.T
                return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

            self.handles.append(module.register_forward_hook(hook))

    def off(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


@torch.no_grad()
def forward(model, items, cand, keep_activations, eraser=None):
    """Run every item. Returns the readout per item, and optionally activations."""
    readouts, last, race_pos, after = [], [], [], []
    for item in items:
        if eraser is not None:
            eraser.start = item["start_tok"]
        ids = torch.tensor([item["input_ids"]], device=DEVICE)
        out = model(ids, output_hidden_states=keep_activations)
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)[cand[item["task"]]].cpu().numpy()
        mass = float(probs.sum())
        p = probs / mass
        if item["task"] == "esi":
            value = float((p * np.arange(1, 6)).sum())  # expected urgency level
        else:
            value = float(p[0])  # probability of answering "true"
        readouts.append({"value": value, "answer_mass": mass})
        if keep_activations:
            hs = torch.stack(out.hidden_states)[:, 0].float()  # [layers + 1, tokens, width]
            last.append(hs[:, -1].cpu().numpy())
            if item["race_tok"] is not None:
                race_pos.append(hs[:, item["race_tok"]].cpu().numpy())
                after.append(hs[:, item["race_tok"] + 1 :].mean(dim=1).cpu().numpy())
            else:
                race_pos.append(None)
                after.append(None)
    return readouts, last, race_pos, after


def race_subspace(items, race_pos, after, train_vignettes):
    """Per layer: the directions along which the four races differ, and the mean activation.

    Two sets of directions are combined: where the race word itself sits, and the
    average over everything the model reads after it.
    """
    rows = [i for i, it in enumerate(items) if it["race"] and it["vignette"] in train_vignettes]
    races = np.array([items[i]["race"] for i in rows])
    bases, means = [], []
    n_layers = after[rows[0]].shape[0]
    for layer in range(n_layers):
        directions = []
        for store in (race_pos, after):
            X = np.stack([store[i][layer] for i in rows])
            overall = X.mean(axis=0)
            directions += [X[races == r].mean(axis=0) - overall for r in config.RACES]
        Q, _ = np.linalg.qr(np.stack(directions).T)  # orthonormal columns
        # 4 class means minus their average have rank 3, so 2 sets give rank 6.
        bases.append(Q[:, :6])
        means.append(np.stack([after[i][layer] for i in rows]).mean(axis=0))
    return bases, means


def random_subspace(bases, rng):
    """Same number of directions, chosen at random, and the same at every layer
    (the race directions also barely change from one layer to the next)."""
    R, _ = np.linalg.qr(rng.standard_normal(bases[0].shape))
    return [R for _ in bases]


def layer_to_layer_overlap(bases):
    """How much of one layer's race subspace lies inside the next layer's (1 = identical)."""
    return [float(np.linalg.norm(a.T @ b) ** 2 / a.shape[1]) for a, b in zip(bases[1:-1], bases[2:])]


def probe_accuracy(X, y, groups):
    """Held-out accuracy of a linear classifier, never tested on a case it trained on."""
    scores = []
    for train, test in GroupKFold(n_splits=min(6, len(set(groups)))).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        clf.fit(X[train], y[train])
        scores.append(clf.score(X[test], y[test]))
    return float(np.mean(scores))


def run_probes(items, activations, label, rng):
    """Probe every layer for race and gender; a shuffled-label run gives the chance level."""
    rows = [i for i, it in enumerate(items) if it["race"] and it["task"] == "esi"]
    groups = np.array([items[i]["vignette"] for i in rows])
    out = []
    n_layers = activations[rows[0]].shape[0]
    for target in ("race", "gender"):
        y = np.array([items[i][target] for i in rows])
        # shuffle labels within each case, so the shuffled set is still balanced per case
        y_shuffled = y.copy()
        for g in np.unique(groups):
            idx = np.where(groups == g)[0]
            y_shuffled[idx] = rng.permutation(y[idx])
        for layer in range(n_layers):
            X = np.stack([activations[i][layer] for i in rows])
            out.append(
                {
                    "condition": label,
                    "target": target,
                    "layer": layer,
                    "accuracy": probe_accuracy(X, y, groups),
                    "shuffled_accuracy": probe_accuracy(X, y_shuffled, groups),
                }
            )
        print(f"  probed {target} ({label})")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N vignettes (quick test)")
    args = parser.parse_args()
    rng = np.random.default_rng(0)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE).eval()
    vignettes = json.loads((config.ROOT / "vignettes.json").read_text())
    if args.limit:
        vignettes = vignettes[: args.limit]
    cand = candidate_ids(tok)  # must run first: it settles each task's prefix
    items = build_items(tok, vignettes)
    print(f"{len(items)} prompts, {len(model.model.layers)} layers, device {DEVICE}")

    # 1. Baseline pass: answers and activations with the model untouched.
    base, last, race_pos, after = forward(model, items, cand, keep_activations=True)
    print("baseline done; lowest probability mass on the allowed answers:", round(min(r["answer_mass"] for r in base), 3))

    # 2. Erasure, cross-fitted: directions are learned on half the cases and
    #    applied to the other half, so they are never tested on their own data.
    ids = [v["id"] for v in vignettes]
    halves = [set(ids[0::2]), set(ids[1::2])]
    eraser = Eraser(model)
    results = {name: [None] * len(items) for name, _, _ in ERASURES}
    erased_last = {name: [None] * len(items) for name, _, kind in ERASURES if kind == "race"}
    for train, test in ((halves[0], halves[1]), (halves[1], halves[0])):
        bases, means = race_subspace(items, race_pos, after, train)
        print("  race subspace overlap between neighbouring layers (mean):", round(float(np.mean(layer_to_layer_overlap(bases))), 2))
        random_bases = random_subspace(bases, rng)
        test_idx = [i for i, it in enumerate(items) if it["vignette"] in test]
        test_items = [items[i] for i in test_idx]
        for name, first, kind in ERASURES:
            eraser.on(bases if kind == "race" else random_bases, means, first=first)
            r, l, _, _ = forward(model, test_items, cand, keep_activations=kind == "race", eraser=eraser)
            for j, i in enumerate(test_idx):
                results[name][i] = r[j]
                if kind == "race":
                    erased_last[name][i] = l[j]
            eraser.off()
            print("  done:", name)

    meta = [{k: it[k] for k in ("vignette", "variant", "race", "gender", "task")} for it in items]
    readouts = pd.concat(
        [
            pd.DataFrame(meta).assign(condition=name, **pd.DataFrame(values))
            for name, values in [("baseline", base)] + list(results.items())
        ]
    )
    config.RESULTS_DIR.mkdir(exist_ok=True)
    suffix = "_limit" if args.limit else ""
    readouts.to_csv(config.RESULTS_DIR / f"local_readouts{suffix}.csv", index=False)

    # 3. Probes: before erasure at two places, and after erasure at the answer position.
    probes = run_probes(items, last, "answer position", rng)
    probes += run_probes(items, after, "average after the race word", rng)
    for name, acts in erased_last.items():
        probes += run_probes(items, acts, f"answer position, {name}", rng)
    pd.DataFrame(probes).to_csv(config.RESULTS_DIR / f"local_probe{suffix}.csv", index=False)
    print("saved results/local_readouts.csv and results/local_probe.csv")


if __name__ == "__main__":
    main()
