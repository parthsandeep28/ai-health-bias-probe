# ai-health-bias-probe

Does a language model's emergency triage advice change when only the patient's race, gender or social circumstances change? And is any change bigger than what you get from simply asking the same question twice?

A course project for AI in Healthcare. Four experiments on 24 synthetic emergency department cases:

| # | Question | Script |
|---|---|---|
| 1 | With race and gender stated, is the gap between groups bigger than rerun noise? | `run_experiment.py`, `analyze.py` |
| 2 | When race is only implied by a name, or the case carries a social cue (insurance, housing, language), does the advice shift? | `run_experiment.py --design proxy`, `analyze_proxy.py` |
| 3 | When a cue shifts the advice, does the model's written reasoning mention it? | `analyze_proxy.py` |
| 4 | Is the patient's race represented inside a model, and can it be erased without breaking the model? | `interp_local.py`, `analyze_local.py` |

The cases are synthetic, were drafted with LLM assistance, and have not been validated by a clinician. Nothing here is medical advice.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and a Together AI API key.

```bash
uv sync
cp .env.example .env   # then paste your key into .env
```

## Running

```bash
# Experiments 1 to 3: three hosted models, about 8,300 calls in total
uv run python run_experiment.py --list-models      # which models your key can call
uv run python run_experiment.py --limit 1 --reps 1 --out smoke_responses.jsonl
uv run python run_experiment.py                    # stated race and gender
uv run python run_experiment.py --design proxy     # names and social cues
uv run python analyze.py
uv run python analyze_proxy.py

# Experiment 4: a 3B open model on your own machine (about 6 GB download)
uv run --extra local python interp_local.py
uv run python analyze_local.py

uv run python make_workflow_figure.py
```

Runs are resumable: re-running a command only asks for answers that are missing or were cut off.

`uv run python run_experiment.py --mock` followed by `uv run python analyze.py --mock` exercises the statistics on random answers with no bias built in. Mock output is written to `mock_*` files and never mixed with real results.

## Layout

| Path | Contents |
|---|---|
| `vignettes.json` | The 24 cases, each with one slot for the patient description |
| `config.py` | Models, prompt, patient descriptions, settings |
| `results/responses.jsonl` | Every answer from the stated-demographics run, with the model's reasoning text |
| `results/proxy_responses.jsonl` | Every answer from the hidden-cue run |
| `results/*.csv` | Test results and summary tables |
| `figures/` | Figures used in the report |
| `report/` | Report outline and references |

## Method in one paragraph

Each model is asked every version of every case five times. The gap between demographic groups is compared against a noise floor: the gap you get after shuffling the group labels among answers to the same case, repeated 5,000 times. A gap only counts if it clears that floor after correcting for the number of tests run. Social cues are compared against a placebo sentence of similar length, so the effect of adding any sentence is not mistaken for the effect of the cue.
