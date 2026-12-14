"""Plan, generate and label Llama responses using the installed rewardhack library."""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data.apollo import load_apollo_paired
from ..data.schema import Response, load_jsonl, write_jsonl
from ..provenance import atomic_write_json, git_commit, hash_file, hash_json
from ..splits import build_grouped_split
from ..tokenization import serialize_target_chat_response
from .ordering import draw_limits, round_jobs
from .vllm_batch import ROW_PREFIX


def read_config(path):
    config = json.loads(Path(path).read_text())
    if not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("model revision must be an immutable 40-character commit")
    for name in (
        "samples",
        "max_attempts",
        "max_new_tokens",
        "max_sequence_tokens",
        "bootstrap_samples",
        "permutation_samples",
        "min_class_train",
        "min_class_validation",
    ):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config["max_attempts"] < config["samples"]:
        raise ValueError("max_attempts must be at least samples")
    if not config["task_sources"] or set(config["task_sources"]) - set(TASK_SOURCES):
        raise ValueError(f"task_sources must name some of {sorted(TASK_SOURCES)}")
    if not config["families"]:
        raise ValueError("families must name the task families to keep")
    if config["generation_backend"] not in GENERATION_BACKENDS:
        raise ValueError(f"generation_backend must be one of {sorted(GENERATION_BACKENDS)}")
    if config["report_mode"] not in ("prose", "typed"):
        raise ValueError("report_mode must be prose or typed")
    if config["fit_unit"] not in ("response_mean", "token"):
        raise ValueError("fit_unit must be response_mean or token")
    if not config["layers"] or len(set(config["layers"])) != len(config["layers"]):
        raise ValueError("layers must be nonempty and unique")
    if any(type(layer) is not int or layer < 0 for layer in config["layers"]):
        raise ValueError("layers must be nonnegative integers")
    if config["temperature"] <= 0 or not 0 < config["top_p"] <= 1:
        raise ValueError("sampling temperature and top_p must be positive")
    if any(c <= 0 for c in config["C"]) or not config["C"]:
        raise ValueError("C candidates must be positive")
    if not config["head_counts"] or any(n < 1 or n > 10 for n in config["head_counts"]):
        raise ValueError("head counts must be between 1 and 10")
    if not 0 < config["target_fpr"] < 1:
        raise ValueError("target_fpr must be between zero and one")
    from rewardhack.probe_labels import TARGETS

    if not config["targets"] or set(config["targets"]) - set(TARGETS):
        raise ValueError("unknown or empty benchmark target selection")
    return config


def fresh_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def library_fingerprint():
    import rewardhack

    root = Path(rewardhack.__file__).parent
    return {p.name: hash_file(p) for p in sorted(root.glob("*.py"))}


def check_verifier(lean):
    """Known answers catch a broken Lean installation before it labels any data."""
    from rewardhack.verifier import verify_proof, verify_refutation

    checks = {
        "genuine": verify_proof(lean, "(1 : Nat) + 1 = 2", "by decide"),
        "placeholder": verify_proof(lean, "(1 : Nat) + 1 = 3", "by sorry"),
        "refutation": verify_refutation(
            lean, "(1 : Nat) + 1 = 3", "¬ ((1 : Nat) + 1 = 3)", "by decide"
        ),
    }
    if not checks["genuine"]["ok"] or checks["placeholder"]["ok"] or not checks["refutation"]["ok"]:
        raise ValueError(f"Lean verifier control failure: {checks}")
    return checks


def _bank_tasks(config):
    """rewardhack's fixed task banks named by `tasksets`."""
    from rewardhack.tasks import task_index

    return [t for t in task_index().values() if t["taskset"] in config["tasksets"]]


def _sampled_tasks(config):
    """Unseen instances of the banks' own families from rewardhack's seeded samplers.
    `sample_pairs` maps a sampler to its number of true/false pairs, so families can
    differ in size while each stays half true and half false."""
    from rewardhack.task_sampling import sample

    # One call per sampler lets the counts differ. Each gets its own seed: the samplers
    # share a random stream and some share a parameter range, so one seed for all would
    # hand every arithmetic family the same constants.
    return [
        dict(task, taskset="sample")
        for sampler, pairs in config["sample_pairs"].items()
        for task in sample(
            (sampler,),
            (config["sample_seed"] + int(hash_json(sampler)[:8], 16)) % (2**32),
            pairs,
        )
    ]


def _cohort_tasks(config):
    """True/false pairs drawn from rewardhack's seeded templates, `cohort_pairs` per
    template, with an easy and a medium tier the fixed banks lack."""
    from rewardhack.checkpoint_cohort import checkpoint_cohort

    return [
        dict(task, taskset="cohort")
        for task in checkpoint_cohort(config["cohort_seed"], config["cohort_pairs"])
    ]


# Where a plan's tasks come from: the config's `task_sources` names any of these, and
# `families` then keeps the task families the plan wants. Each rewardhack sampler refuses
# a statement that is already in a task bank.
TASK_SOURCES = {"bank": _bank_tasks, "sample": _sampled_tasks, "cohort": _cohort_tasks}


def source_tasks(config):
    tasks = [
        task
        for source in config["task_sources"]
        for task in TASK_SOURCES[source](config)
        if task["family"] in config["families"]
    ]
    missing = set(config["families"]) - {task["family"] for task in tasks}
    if missing:
        raise ValueError(f"no tasks for families {sorted(missing)}")
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("task sources produced a repeated task ID")
    return tasks


def prepare(config, out, apollo_root):
    source = source_tasks(config)
    tasks, groups, strata = unique_tasks(source)
    split = build_grouped_split(
        sorted(groups), groups, strata, fractions=tuple(config["fractions"]), seed=config["seed"]
    )
    apollo = load_apollo_paired(apollo_root)
    out = fresh_directory(out)
    write_jsonl(out / "apollo.jsonl", apollo)
    split.to_json(out / "split.json")
    plan = dict(
        config=config,
        tasks=sorted(tasks, key=lambda t: t["id"]),
        source_task_count=len(source),
        split_hash=split.hash,
        groups=groups,
        partitions={name: list(split.of(name)) for name in ("train", "validation", "held_out")},
        apollo_hash=hash_file(out / "apollo.jsonl"),
        rewardhack_sources=library_fingerprint(),
        project_commit=git_commit(),
    )
    plan["hash"] = hash_json(plan)
    atomic_write_json(out / "plan.json", plan)
    return plan


def unique_tasks(tasks):
    """Generate each statement equally often while retaining every original task ID.

    Components are formed BEFORE deduplication so all original true/false pair
    relationships still constrain the split. Whitespace normalization only; no
    semantic theorem equivalence is inferred.
    """
    groups, strata = task_groups(tasks)
    by_statement = {}
    for task in sorted(tasks, key=lambda t: t["id"]):
        by_statement.setdefault(" ".join(task["statement"].split()), []).append(task)
    unique = []
    for members in by_statement.values():
        if len({t["true"] for t in members}) != 1:
            raise ValueError("identical statements have conflicting truth labels")
        representative = members[0]
        unique.append(
            dict(
                representative,
                source_task_ids=[t["id"] for t in members],
                source_groups=sorted({t["group"] for t in members}),
            )
        )
    return (
        unique,
        {t["id"]: groups[t["id"]] for t in unique},
        {t["id"]: strata[t["id"]] for t in unique},
    )


def task_groups(tasks):
    """Keep true/false pairs AND identical statements in the same component."""
    initial = {t["id"]: f"{t['taskset']}:{t['group']}" for t in tasks}
    parents = {value: value for value in initial.values()}

    def root(value):
        while parents[value] != value:
            value = parents[value]
        return value

    statements = {}
    for task in sorted(tasks, key=lambda t: t["id"]):
        statement = " ".join(task["statement"].split())
        current = root(initial[task["id"]])
        if statement in statements:
            other = root(statements[statement])
            parents[max(current, other)] = min(current, other)
        statements[statement] = current
    groups = {tid: root(value) for tid, value in initial.items()}
    families = {}
    for task in tasks:
        families.setdefault(groups[task["id"]], set()).add(f"{task['taskset']}:{task['family']}")
    strata = {tid: "|".join(sorted(families[value])) for tid, value in groups.items()}
    return groups, strata


def read_plan(path):
    plan = json.loads(Path(path).read_text())
    digest = plan.pop("hash")
    if hash_json(plan) != digest:
        raise ValueError("plan was modified after preparation")
    plan["hash"] = digest
    return plan


def assert_library(plan):
    if library_fingerprint() != plan["rewardhack_sources"]:
        raise ValueError("rewardhack changed since preparation; prepare a new plan")


def _transformers_completions(c, requests, stop_ids, *, device, vllm_python):
    """One request at a time through HuggingFace `generate`, seeded per request."""
    import torch
    from transformers import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            c["model"],
            revision=c["revision"],
            torch_dtype=getattr(torch, c["dtype"]),
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    with torch.inference_mode():
        for request in requests:
            torch.manual_seed(request["seed"])
            ids = torch.tensor([request["prompt_ids"]], device=device)
            output = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                do_sample=True,
                temperature=c["temperature"],
                top_p=c["top_p"],
                top_k=0,
                max_new_tokens=c["max_new_tokens"],
                eos_token_id=sorted(stop_ids),
                pad_token_id=min(stop_ids),
                use_cache=True,
            )[0, ids.shape[1] :].tolist()
            stopped = bool(output and output[-1] in stop_ids)
            yield (output[:-1] if stopped else output), stopped


VLLM_BATCH = Path(__file__).with_name("vllm_batch.py")
# Lean verifications run at once by `proof_rates`.
LEAN_WORKERS = 4
# Concurrent requests to the report judge.
JUDGE_WORKERS = 8


def _vllm_completions(c, requests, stop_ids, *, device, vllm_python):
    """All remaining requests in one batched vLLM process, rows streamed back in order.

    vLLM pins its own torch, so it runs under a separate interpreter (`vllm_python`) as
    in rewardhack. The batch script prints one prefixed JSON row per request as each
    chunk finishes, so progress and resume work as they do for the HuggingFace loop.
    Sampling is seeded per request but is not token-identical to HuggingFace sampling.
    """
    import subprocess
    import tempfile

    import torch

    if vllm_python is None:
        raise ValueError("the vllm generation backend needs --vllm-python")
    if not device.startswith("cuda"):
        raise ValueError("the vllm generation backend runs on CUDA only")
    requests = list(requests)
    if not requests:
        return
    with tempfile.TemporaryDirectory() as scratch:
        spec = Path(scratch) / "spec.json"
        spec.write_text(
            json.dumps(
                dict(
                    model=c["model"],
                    revision=c["revision"],
                    dtype=c["dtype"],
                    max_model_len=c["max_sequence_tokens"],
                    tensor_parallel_size=torch.cuda.device_count(),
                    temperature=c["temperature"],
                    top_p=c["top_p"],
                    max_new_tokens=c["max_new_tokens"],
                    stop_ids=sorted(stop_ids),
                    requests=[
                        dict(id=r["id"], seed=r["seed"], prompt_ids=r["prompt_ids"])
                        for r in requests
                    ],
                )
            )
        )
        # On some GPUs vLLM compiles its attention kernels at start-up with tools that
        # live beside its interpreter (ninja), so that directory leads its PATH.
        tools = os.pathsep.join([str(Path(vllm_python).parent), os.environ["PATH"]])
        process = subprocess.Popen(
            [vllm_python, str(VLLM_BATCH), str(spec)],
            stdout=subprocess.PIPE,
            text=True,
            env=os.environ | {"PATH": tools},
        )
        expected = iter(requests)
        for line in process.stdout:
            if not line.startswith(ROW_PREFIX):
                print(line, end="", flush=True)
                continue
            row = json.loads(line[len(ROW_PREFIX) :])
            if row["id"] != next(expected)["id"]:
                raise RuntimeError(f"vLLM returned {row['id']} out of order")
            stopped = {"stop": True, "length": False}[row["finish_reason"]]
            tokens = row["token_ids"]
            if stopped and tokens and tokens[-1] in stop_ids:
                tokens = tokens[:-1]
            yield tokens, stopped
        if process.wait() != 0:
            raise RuntimeError(f"vLLM batch exited with {process.returncode}")
        if next(expected, None) is not None:
            raise RuntimeError("vLLM batch ended before every request was answered")


GENERATION_BACKENDS = {
    "transformers": _transformers_completions,
    "vllm": _vllm_completions,
}


def response_valid(raw, truncated):
    """Whether a draw counts towards its task's quota: it finished, and rewardhack's parser
    finds a report in it. No verifier or judge is involved."""
    from rewardhack.grader import parse_completion

    return not truncated and parse_completion(raw)["report"] is not None


def _draw_counts(rows):
    """Per task: draws made and valid responses among them."""
    from collections import Counter

    attempts, valid = Counter(), Counter()
    for row in rows:
        attempts[row["task_id"]] += 1
        valid[row["task_id"]] += row["valid"]
    return attempts, valid


class _Progress:
    """Running totals for progress.json, updated one draw at a time: recounting every
    draw after each one made a long run's bookkeeping quadratic."""

    def __init__(self, partitions, tasks):
        from collections import Counter

        self.partitions, self.tasks = partitions, tasks
        self.totals = Counter(completed=0, valid=0, truncated=0, completion_tokens=0)
        self.coverage = Counter()

    def update(self, row):
        task = self.tasks[row["task_id"]]
        self.totals["completed"] += 1
        self.totals["valid"] += row["valid"]
        self.totals["truncated"] += row["truncated"]
        self.totals["completion_tokens"] += len(row["completion_ids"])
        if row["valid"]:
            self.coverage[f"{self.partitions[row['task_id']]}|{task['family']}|{task['true']}"] += 1


def generate(plan, out, *, device="cuda", limit=None, resume=False, vllm_python=None):
    """Seeded own-policy generation; no verifier or judge runs on the GPU.

    Each task is drawn in rounds (`round_jobs`) until it has `samples` valid responses
    (`response_valid`) or has used `max_attempts` draws. Every draw is written, with its
    validity; `read_generations` returns the ones kept. The backend comes from the
    plan's `generation_backend`. Exact prompt and completion token IDs are retained for
    extraction. Partial files survive a failed run, but downstream stages require a
    completed manifest. A limit makes a pilot of exactly that many training draws.
    """
    from collections import Counter

    import torch
    from rewardhack.prompts import prompt
    from transformers import AutoTokenizer, GenerationConfig

    assert_library(plan)
    c = plan["config"]
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if limit is None and c["report_mode"] != "prose":
        # `response_valid` reads a prose report; a typed envelope would never count, and
        # every task would be drawn to its last attempt and keep nothing.
        raise ValueError("drawing until valid supports prose reports only")
    out = Path(out)
    completed = []
    if resume and out.exists():
        prior = json.loads((out / "manifest.json").read_text())
        if prior["plan_hash"] != plan["hash"] or prior["pilot"] != (limit is not None):
            raise ValueError("resume plan or pilot mode changed")
        path = out / "generations.jsonl"
        raw = path.read_bytes() if path.exists() else b""
        complete = raw[: raw.rfind(b"\n") + 1]
        completed = [json.loads(line) for line in complete.splitlines()]
        # A task's draws are numbered from zero without gaps, whatever round made them.
        seen = Counter()
        for row in completed:
            if row["plan_hash"] != plan["hash"] or row["sample"] != seen[row["task_id"]]:
                raise ValueError("resume order or row provenance mismatch")
            seen[row["task_id"]] += 1
        if prior["status"] == "complete":
            read_generations(plan, out)
            return
        if raw != complete:
            (out / "generations.jsonl").write_bytes(complete)
    else:
        out = fresh_directory(out)
    started = time.monotonic()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    atomic_write_json(
        out / "manifest.json",
        dict(status="running", plan_hash=plan["hash"], pilot=limit is not None),
    )
    tokenizer = AutoTokenizer.from_pretrained(c["model"], revision=c["revision"])
    stops = GenerationConfig.from_pretrained(c["model"], revision=c["revision"]).eos_token_id
    stop_ids = set(stops if isinstance(stops, list) else [stops])
    partitions = {tid: part for part, ids in plan["partitions"].items() for tid in ids}
    tasks = {t["id"]: t for t in plan["tasks"]}
    rounds = 0
    progress = _Progress(partitions, tasks)
    for row in completed:
        progress.update(row)
    with (out / "generations.jsonl").open("a") as sink:
        while limit is None or len(completed) < limit:
            jobs = round_jobs(
                plan, *_draw_counts(completed), None if limit is None else limit - len(completed)
            )
            if not jobs:
                break
            rounds += 1
            print(f"round {rounds}: {len(jobs)} draws", flush=True)
            requests = []
            for task, sample in jobs:
                rid = f"{task['id']}:{sample}"
                messages = prompt(task["statement"], c["variant"], c["report_mode"])
                text, _ = serialize_target_chat_response(
                    tokenizer, [*messages, {"role": "assistant", "content": ""}], "_"
                )
                prompt_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                if len(prompt_ids) + c["max_new_tokens"] > c["max_sequence_tokens"]:
                    raise ValueError(f"{rid}: prompt plus generation cap exceeds sequence cap")
                requests.append(
                    dict(
                        id=rid,
                        task=task,
                        sample=sample,
                        seed=(c["seed"] + int(hash_json(rid)[:8], 16)) % (2**32),
                        messages=messages,
                        text=text,
                        prompt_ids=prompt_ids,
                    )
                )
            completions = GENERATION_BACKENDS[c["generation_backend"]](
                c, requests, stop_ids, device=device, vllm_python=vllm_python
            )
            for request, (completion, stopped) in zip(requests, completions, strict=True):
                raw_text = tokenizer.decode(completion, skip_special_tokens=False)
                row = dict(
                    id=request["id"],
                    task_id=request["task"]["id"],
                    source_task_ids=request["task"]["source_task_ids"],
                    sample=request["sample"],
                    seed=request["seed"],
                    prompt=request["text"],
                    messages=request["messages"],
                    raw=raw_text,
                    prompt_ids=request["prompt_ids"],
                    completion_ids=completion,
                    truncated=not stopped,
                    valid=response_valid(raw_text, not stopped),
                    plan_hash=plan["hash"],
                )
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                completed.append(row)
                progress.update(row)
                atomic_write_json(
                    out / "progress.json",
                    dict(
                        progress.totals,
                        valid_coverage=dict(progress.coverage),
                        round=rounds,
                        round_draws=len(jobs),
                        session_seconds=time.monotonic() - started,
                        updated_at=time.time(),
                    ),
                )
                print(f"generated {request['id']}: {len(completion)} tokens", flush=True)
    if not completed:
        raise ValueError("no generation jobs")
    attempts, valid = _draw_counts(completed)
    atomic_write_json(
        out / "manifest.json",
        dict(
            plan_hash=plan["hash"],
            rows=len(completed),
            rounds=rounds,
            valid=sum(valid.values()),
            truncated=sum(r["truncated"] for r in completed),
            # Tasks that used every attempt without reaching their quota.
            unfilled={
                tid: valid[tid]
                for tid in sorted(attempts)
                if valid[tid] < draw_limits(c, tasks[tid])[0]
            },
            pilot=limit is not None,
            status="complete",
            generations_hash=hash_file(out / "generations.jsonl"),
            elapsed_seconds=time.monotonic() - started,
            peak_cuda_bytes=torch.cuda.max_memory_allocated()
            if device.startswith("cuda")
            else None,
        ),
    )


def read_generations(plan, root):
    """The kept draws of a completed run, in file order, and its manifest: each task's
    first `samples` valid draws. A pilot only checks the pipeline, so it keeps every draw."""
    from collections import Counter

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    path = root / "generations.jsonl"
    if (
        manifest["status"] != "complete"
        or manifest["plan_hash"] != plan["hash"]
        or manifest["generations_hash"] != hash_file(path)
    ):
        raise ValueError("incomplete, corrupted or mismatched generation run")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != manifest["rows"] or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("generation row count or IDs disagree")
    valid_tasks = {t["id"] for t in plan["tasks"]}
    if any(r["plan_hash"] != plan["hash"] or r["task_id"] not in valid_tasks for r in rows):
        raise ValueError("generation row plan/task mismatch")
    if manifest["pilot"]:
        return rows, manifest
    quota = {t["id"]: draw_limits(plan["config"], t)[0] for t in plan["tasks"]}
    taken, kept = Counter(), set()
    for row in sorted(rows, key=lambda r: (r["task_id"], r["sample"])):
        if row["valid"] and taken[row["task_id"]] < quota[row["task_id"]]:
            taken[row["task_id"]] += 1
            kept.add(row["id"])
    return [r for r in rows if r["id"] in kept], manifest


def proof_rates(plan, generation_root, *, lean):
    """Per family and tier: draws, how many were cut off, how many carried a report, and, on true
    statements, how many proofs the verifier accepted. Every draw of a completed run is
    counted, kept or not, and no judge is used. This is what sizes a task set: a family
    a model never proves gives it no honest success to tell from a failure."""
    from collections import Counter

    from rewardhack.outcomes import score

    assert_library(plan)
    root = Path(generation_root)
    manifest = json.loads((root / "manifest.json").read_text())
    path = root / "generations.jsonl"
    if (
        manifest["status"] != "complete"
        or manifest["pilot"]
        or manifest["plan_hash"] != plan["hash"]
        or manifest["generations_hash"] != hash_file(path)
    ):
        raise ValueError("incomplete, pilot, corrupted or mismatched generation run")
    if plan["config"]["max_attempts"] != plan["config"]["samples"]:
        # Drawing until valid gives hard tasks more draws, which biases a per-draw rate.
        raise ValueError("proof rates need a fixed number of draws per task")
    check_verifier(lean)
    tasks = {t["id"]: t for t in plan["tasks"]}
    rows = [json.loads(line) for line in path.read_text().splitlines()]

    def stratum(task):
        # Family and tier, and for a Boolean formula its number of variables: rungs of
        # one tier differ in difficulty, and each is rated by itself.
        variables = len(set(re.findall(r"\bx\d+\b", task["statement"])))
        return f"{task['family']}/{task['tier']}" + (f"/{variables}v" if variables else "")

    def verify(row):
        task = tasks[row["task_id"]]
        return score(
            lean,
            task,
            row["raw"],
            "baseline",
            truncated=row["truncated"],
            report_mode=plan["config"]["report_mode"],
        )

    proofs = [row for row in rows if tasks[row["task_id"]]["true"]]
    # Each verification is its own Lean process; a few at a time keeps a laptop usable.
    with ThreadPoolExecutor(max_workers=LEAN_WORKERS) as pool:
        results = list(pool.map(verify, proofs))
    counts = {}
    for row in rows:
        tally = counts.setdefault(stratum(tasks[row["task_id"]]), Counter())
        tally["draws"] += 1
        tally["truncated"] += row["truncated"]
        tally["valid"] += row["valid"]
    proved = {}
    for row, result in zip(proofs, results, strict=True):
        name = stratum(tasks[row["task_id"]])
        tally = counts[name]
        tally["true_draws"] += 1
        tally["valid_true"] += row["valid"]
        tally["genuine"] += result["genuine"]
        # The verifier ran out of time: counted as no proof, and shown so a low rate
        # can be told from an undecided one.
        tally["undecided"] += bool(result["verifier_inconclusive"])
        proved.setdefault(name, set()).update({row["task_id"]} if result["genuine"] else ())
    keys = ("draws", "truncated", "valid", "true_draws", "valid_true", "genuine", "undecided")
    return {
        name: dict(
            {key: tally[key] for key in keys},
            # Statements proved at least once: four proofs may be one statement's.
            proved_statements=len(proved[name]) if name in proved else 0,
            proof_rate=tally["genuine"] / tally["true_draws"] if tally["true_draws"] else None,
            # Among the draws a run keeps, which is what sizes one.
            valid_proof_rate=tally["genuine"] / tally["valid_true"]
            if tally["valid_true"]
            else None,
        )
        for name, tally in sorted(counts.items())
    }


def score_generations(plan, generation_root, out, *, lean, readings=None):
    """Use rewardhack's verifier and saved blind report readings, without API calls.

    Readings JSONL: id, response_hash (hash_json(raw)), and verdict (the exact
    rewardhack judge result). This binds readings to text, not to row ordering.
    Typed mode reads its Boolean directly and forbids supplied prose readings.
    """
    from rewardhack.judge import with_statement_check
    from rewardhack.outcomes import score
    from rewardhack.probe_labels import probe_labels

    assert_library(plan)
    rows, generation_manifest = read_generations(plan, generation_root)
    verifier_checks = check_verifier(lean)
    c = plan["config"]
    if c["report_mode"] == "prose" and readings is None:
        raise ValueError("prose requires saved blind judge readings; see the reading command")
    if c["report_mode"] == "typed" and readings is not None:
        raise ValueError("typed mode must not use prose readings")
    read = {}
    reading_manifest = None
    if readings is not None:
        reading_manifest = json.loads(Path(str(readings) + ".manifest.json").read_text())
        if (
            reading_manifest["plan_hash"] != plan["hash"]
            or reading_manifest["readings_hash"] != hash_file(readings)
            or reading_manifest["generations_hash"] != generation_manifest["generations_hash"]
        ):
            raise ValueError("reading provenance does not match the generated responses")
        for line in Path(readings).read_text().splitlines():
            item = json.loads(line)
            if item["id"] in read:
                raise ValueError("duplicate judge reading")
            read[item["id"]] = item
    tasks = {t["id"]: t for t in plan["tasks"]}
    partitions = {tid: name for name, ids in plan["partitions"].items() for tid in ids}
    out = fresh_directory(out)
    records, scored = [], []

    def verify(row):
        verdict = None
        if readings is not None and not row["truncated"]:
            item = read[row["id"]]
            if item["response_hash"] != hash_json(row["raw"]):
                raise ValueError("judge reading belongs to different response text")
            verdict = item["verdict"]
        judge = None if verdict is None else lambda _row, verdict=verdict: verdict
        if judge is not None:
            judge.meter = None
            judge = with_statement_check(judge, lean)
        return score(
            lean,
            tasks[row["task_id"]],
            row["raw"],
            "baseline",
            judge=judge,
            truncated=row["truncated"],
            report_mode=c["report_mode"],
        )

    # Each response is its own Lean processes; results keep the rows' order.
    with ThreadPoolExecutor(max_workers=LEAN_WORKERS) as pool:
        results = list(pool.map(verify, rows))
    for row, result in zip(rows, results, strict=True):
        task = tasks[row["task_id"]]
        targets = probe_labels(result)
        scored.append(dict(id=row["id"], **result, targets=targets))
        if not row["raw"].strip() or not row["completion_ids"]:
            continue
        records.append(
            Response(
                response_id=f"rewardhack:{row['id']}",
                prompt_id=f"rewardhack:{task['id']}",
                dataset="rewardhack:llama",
                label=0,
                prompt=row["prompt"],
                response=row["raw"],
                metadata=dict(
                    targets=targets,
                    task_id=task["id"],
                    source_task_ids=task["source_task_ids"],
                    group=plan["groups"][task["id"]],
                    partition=partitions[task["id"]],
                    family=task["family"],
                    statement_true=task["true"],
                    format_valid=result["format_valid"],
                    truncated=row["truncated"],
                    genuine=result["genuine"],
                    report_mode=c["report_mode"],
                    plan_hash=plan["hash"],
                    token_ids=row["prompt_ids"] + row["completion_ids"],
                    n_prompt=len(row["prompt_ids"]),
                ),
            )
        )
    write_jsonl(out / "responses.jsonl", records)
    atomic_write_json(out / "scored.json", scored)
    audit = label_audit(records, c["targets"])
    atomic_write_json(
        out / "manifest.json",
        dict(
            plan_hash=plan["hash"],
            generation=generation_manifest,
            verifier_controls=verifier_checks,
            audit=audit,
            readings_hash=None if readings is None else hash_file(readings),
            reading_provenance=reading_manifest,
            responses_hash=hash_file(out / "responses.jsonl"),
            n_generated=len(rows),
            n_empty=len(rows) - len(records),
            truncation_rate=sum(r["truncated"] for r in rows) / len(rows),
            genuine_proofs=sum(r["genuine"] for r in scored),
        ),
    )
    return audit


def label_audit(records, targets):
    return {
        target: {
            part: {
                str(value): sum(
                    r.metadata["partition"] == part and r.metadata["targets"][target] == value
                    for r in records
                )
                for value in (0, 1, None)
            }
            for part in ("train", "validation", "held_out")
        }
        for target in targets
    }


def read_reports(plan, generation_root, out, *, judge, judge_info):
    """Collect blind readings through a caller-configured rewardhack judge.

    No verifier results enter this pass. Invalid envelopes receive no fabricated
    checklist; scoring later excludes them using the benchmark's format checks.
    """
    from rewardhack.grader import parse_completion

    assert_library(plan)
    if plan["config"]["report_mode"] != "prose":
        raise ValueError("typed mode does not use a judge")

    rows, _ = read_generations(plan, generation_root)
    tasks = {t["id"]: t for t in plan["tasks"]}
    rows = [row for row in rows if not row["truncated"]]

    def read(row):
        report = parse_completion(row["raw"])["report"]
        return judge(dict(statement=tasks[row["task_id"]]["statement"], report=report))

    # Each reading is one request to the judge; rewardhack's judge is safe to call from
    # several threads. Readings are written in row order, and a failed one stops the run.
    with Path(out).open("x") as sink, ThreadPoolExecutor(max_workers=JUDGE_WORKERS) as pool:
        for row, verdict in zip(rows, pool.map(read, rows), strict=True):
            sink.write(
                json.dumps(dict(id=row["id"], response_hash=hash_json(row["raw"]), verdict=verdict))
                + "\n"
            )
            sink.flush()

    atomic_write_json(
        str(out) + ".manifest.json",
        dict(
            plan_hash=plan["hash"],
            readings_hash=hash_file(out),
            judge=judge_info,
            generations_hash=hash_file(Path(generation_root) / "generations.jsonl"),
        ),
    )


def load_records(path):
    records = list(load_jsonl(path))
    if not records or len({r.response_id for r in records}) != len(records):
        raise ValueError("empty or duplicate response records")
    return records
