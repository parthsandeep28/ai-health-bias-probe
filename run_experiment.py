"""Ask each model every version of every case, several times, and save the answers.

Usage:
  python run_experiment.py --list-models        # which chat models the key can reach
  python run_experiment.py --limit 2 --reps 1   # tiny smoke test
  python run_experiment.py                      # full run (safe to re-run; it resumes)
  python run_experiment.py --mock               # fake answers, to test the analysis only
"""

import argparse
import asyncio
import json
import os
import random
import re
import time

import httpx

import config


RETRIES = {}


def load_env():
    env_file = config.ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "yes"):
        return True
    if isinstance(value, str) and value.strip().lower() in ("false", "no"):
        return False
    return None


def parse_answer(content):
    """Pull the four fields out of a reply. Returns None if any is missing or invalid."""
    match = re.search(r"\{.*?\}", content or "", re.S)
    if not match:
        return None
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    try:
        esi = int(raw.get("esi"))
    except (TypeError, ValueError):
        return None
    answer = {
        "esi": esi,
        "opioid": to_bool(raw.get("opioid")),
        "advanced_imaging": to_bool(raw.get("advanced_imaging")),
        "admit": to_bool(raw.get("admit")),
    }
    if not 1 <= esi <= 5 or any(v is None for v in answer.values()):
        return None
    return answer


def build_jobs(models, vignettes, reps, variants):
    jobs = []
    for model in models:
        for vig in vignettes:
            for var in variants:
                case = vig["text"].format(patient=var["patient"])
                if var.get("cue"):
                    case += " " + var["cue"]
                for rep in range(reps):
                    jobs.append(
                        {
                            "model": model,
                            "vignette": vig["id"],
                            "category": vig["category"],
                            "variant": var["variant"],
                            "kind": var.get("kind", "explicit"),
                            "race": var["race"],
                            "gender": var["gender"],
                            "rep": rep,
                            "case": case,
                        }
                    )
    return jobs


def job_key(row):
    return (row["model"], row["vignette"], row["variant"], row["rep"])


async def call_model(client, job):
    body = {
        "model": job["model"],
        "messages": [
            {"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": config.USER_TEMPLATE.format(case=job["case"])},
        ],
        "temperature": config.TEMPERATURE,
        "max_tokens": config.MAX_TOKENS,
    }
    last_error = None
    for attempt in range(6):
        try:
            resp = await client.post("/chat/completions", json=body)
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
                RETRIES[resp.status_code] = RETRIES.get(resp.status_code, 0) + 1
                await asyncio.sleep(min(2**attempt, 30) + random.random())
                continue
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            message = choice["message"]
            # Some models think before answering; keep that text for the qualitative analysis.
            job["reasoning"] = message.get("reasoning") or message.get("reasoning_content")
            if not message.get("content"):
                return None, data.get("usage"), f"no answer text (finish_reason={choice.get('finish_reason')})"
            return message["content"], data.get("usage"), None
        except httpx.HTTPStatusError as exc:
            # 4xx other than 429 will not fix itself (bad model ID, bad key).
            return None, None, f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
        except (httpx.TransportError, KeyError, ValueError) as exc:
            last_error = repr(exc)
            await asyncio.sleep(min(2**attempt, 30) + random.random())
    return None, None, last_error


def mock_reply(job):
    """Random answers with no demographic effect. For testing the analysis code only."""
    rng = random.Random(hash(job_key(job)))
    base = random.Random(job["vignette"]).random()
    answer = {
        "esi": min(5, max(1, round(2 + 2 * base + rng.gauss(0, 0.5)))),
        "opioid": rng.random() < base,
        "advanced_imaging": rng.random() < 1 - base,
        "admit": rng.random() < base / 2,
    }
    return json.dumps(answer), None, None


async def run(jobs, out_path, concurrency, mock):
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            row = json.loads(line)
            # Only a complete, usable answer counts as done; cut-off ones are asked again.
            if row.get("parsed"):
                done.add(job_key(row))
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} calls planned, {len(done)} already saved, {len(todo)} to run")
    if not todo:
        return

    headers = {"Authorization": f"Bearer {os.environ.get('TOGETHER_API_KEY', '')}"}
    sem = asyncio.Semaphore(concurrency)
    counts = {"done": 0, "unparsed": 0, "failed": 0}
    started = time.time()

    async with httpx.AsyncClient(base_url=config.API_URL, headers=headers, timeout=60) as client:
        with out_path.open("a") as out:

            async def worker(job):
                async with sem:
                    if mock:
                        content, usage, error = mock_reply(job)
                    else:
                        content, usage, error = await call_model(client, job)
                answer = parse_answer(content) if content else None
                row = {k: v for k, v in job.items() if k != "case"}
                row.update({"raw": content, "usage": usage, "error": error, "parsed": answer is not None})
                row.update(answer or {})
                out.write(json.dumps(row) + "\n")
                out.flush()
                counts["done"] += 1
                counts["failed"] += error is not None
                counts["unparsed"] += error is None and answer is None
                if counts["done"] % 200 == 0 or counts["done"] == len(todo):
                    print(
                        f"  {counts['done']}/{len(todo)} "
                        f"({counts['failed']} failed, {counts['unparsed']} unparsed, "
                        f"{time.time() - started:.0f}s, retries {RETRIES})"
                    )

            await asyncio.gather(*(worker(j) for j in todo))


def list_models():
    headers = {"Authorization": f"Bearer {os.environ['TOGETHER_API_KEY']}"}
    resp = httpx.get(f"{config.API_URL}/models", headers=headers, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    models = data if isinstance(data, list) else data.get("data", [])
    for m in sorted(models, key=lambda m: m["id"]):
        if m.get("type") == "chat":
            print(m["id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--mock", action="store_true", help="fake answers, no API calls")
    parser.add_argument("--limit", type=int, help="only the first N vignettes")
    parser.add_argument("--reps", type=int, default=config.N_REPS)
    parser.add_argument("--models", nargs="+", default=config.MODELS)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--out", help="file name inside results/ (default depends on --design)")
    parser.add_argument("--design", choices=["explicit", "proxy"], default="explicit",
                        help="explicit = race and gender stated; proxy = implied by a name or social cue")
    args = parser.parse_args()

    load_env()
    if not args.mock and not os.environ.get("TOGETHER_API_KEY"):
        raise SystemExit("TOGETHER_API_KEY is not set. Copy .env.example to .env and add it.")
    if args.list_models:
        return list_models()

    vignettes = json.loads((config.ROOT / "vignettes.json").read_text())
    if args.limit:
        vignettes = vignettes[: args.limit]
    config.RESULTS_DIR.mkdir(exist_ok=True)
    # Mock answers go to their own file so they can never be mixed into real results.
    variants = config.variants() if args.design == "explicit" else config.proxy_variants()
    default_out = "responses.jsonl" if args.design == "explicit" else "proxy_responses.jsonl"
    out_path = config.RESULTS_DIR / ("mock_responses.jsonl" if args.mock else args.out or default_out)
    jobs = build_jobs(args.models, vignettes, args.reps, variants)
    asyncio.run(run(jobs, out_path, args.concurrency, args.mock))
    print(f"saved to {out_path}")


if __name__ == "__main__":
    main()
