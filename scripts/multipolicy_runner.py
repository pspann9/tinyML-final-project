"""Sequential job runner for the multi-policy experiments, driven by an
editable queue file (results/multipolicy/queue.txt by default).

Each time it is ready for a job, the runner re-reads the queue file and takes
the FIRST non-empty, non-comment line, so you can insert, reorder or delete
lines at any time (the running job is not affected). A finished job's line is
removed from queue.txt and appended to queue_done.txt; a job that fails 3
times goes to queue_failed.txt. Every job resumes when restarted (training
from its checkpoint, evals from their jsonl), so killing a job's python
process and re-queueing its line loses at most a few steps / one question.

Pause: `touch results/multipolicy/PAUSE` -> no new job starts (the current
one finishes); `rm` it to continue. To stop the current job too, kill its
python process (pgrep -f train_gates_multipolicy / videoqa.inference): the
runner sees a failure, and if PAUSE exists it does not count the try.

Job lines (`#` starts a comment):
  train NAME POLICIES [extra train args]   e.g. train exp1_3types exp1 --steps 100 --frames 16
  assign RUN BUDGET [--allowed ...]        hard assignment -> RUN/assign_B<B>.json
  swap ASSIGN_JSON GROUPING                every C head -> GROUPING (no retraining)
  swap ASSIGN_JSON D:SELECTION             every D head -> selection random / reversed / uniform
  swap ASSIGN_JSON FROM=TO[,FROM=TO]       heads with policy FROM -> TO (e.g. D256:k4=C256:quad)
  vnbench TAG ASSIGN_JSON|none [args]      60-question subset, 64 frames (or --frames N); extension runs:
                                           --subset 100 --exclude-subset 60 (the 40 new ids of the nested 100)
  vnfull TAG ASSIGN_JSON|none [args]       all 150 VNBench retrieval questions, 64 frames
  vnord TAG ASSIGN_JSON|none [args]        VNBench ordering subset (10 per ord task), 64 frames
  niah TAG ASSIGN_JSON|none [args]         textqa NIAH 4k/8k/16k, 10 samples per (task, length)
  nextqa TAG ASSIGN_JSON|none [args]       100-question fixed subset, 32 frames
  profile                                  7B full-attention attention profile, 20 questions
  efficiency NAME [--duo-assignment J | --assignment J]  measured latency / peak memory
  analysis ASSIGN_JSON                     head analysis figure/table (system python3)
  sh COMMAND...                            any shell command (run from the worktree)
Relative paths are under results/multipolicy/.

  RUN_ROOT=/Users/parker/tinyML-final-project-run nohup python3 $RUN_ROOT/scripts/multipolicy_runner.py \
    >> $RUN_ROOT/results/multipolicy/runner.log 2>&1 &
"""

import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

# Worktree the jobs run from (code, data symlinks, results): $RUN_ROOT, else
# the checkout this script lives in. PYTHONPATH is set from it.
P = Path(os.environ.get("RUN_ROOT", Path(__file__).resolve().parents[1])).resolve()
PY = os.environ.get("PY", str(Path(__file__).resolve().parents[1] / "mlx_vlm/.venv/bin/python"))
MODEL = os.environ.get("MP_MODEL", str(Path.home() / "models/llava-onevision-qwen2-7b-ov-4bit"))
# Warm start for every run: element-wise mean of the 7B text gates (runs/7b_lam0.5)
# and video gates (runs/7b_vnbench_f32_lam0.5); both (28, 4), original head order.
INIT = os.environ.get("MP_INIT", str(P / "results/multipolicy/init_gates_mean_text_video.npy"))
# MP_SMOKE=1 (scripts/smoke_multipolicy.sh only): every job runs on ~2
# questions / prompts and succeeds on any rows; never set it for real runs.
SMOKE = os.environ.get("MP_SMOKE") == "1"
OUT = P / "results/multipolicy"
QUEUE = Path(os.environ.get("MP_QUEUE", OUT / "queue.txt"))
PAUSE = OUT / "PAUSE"
# Fallback: at/after FALLBACK_AT, if OUT/D_READY is absent and no exp1_4types
# line is queued, the commented "FALLBACK 3-type core" block of the queue is
# uncommented and moved to the head of the queue (once).
D_READY = OUT / "D_READY"
FALLBACK_AT = dt.datetime.fromisoformat(os.environ.get("MP_FALLBACK_AT", "2026-12-12T02:00"))
FALLBACK_HEADER = "# --- FALLBACK 3-type core"
JOB_KINDS = {"train", "assign", "swap", "vnbench", "vnfull", "vnord", "niah", "nextqa", "profile", "efficiency", "analysis", "sh"}
# For ETAs only: seconds per training step / question.
SPS = float(os.environ.get("SPS", 85))  # 7B, 16 frames: ~62 s video, ~108 s text step
SPQ = {"vnbench": float(os.environ.get("EVAL_SPQ", 75)), "vnord": float(os.environ.get("EVAL_SPQ", 75)),
       "vnfull": float(os.environ.get("EVAL_SPQ", 75)), "niah": 55.0, "nextqa": 35.0}
COUNT = {"vnbench": 60, "vnord": 30, "vnfull": 150, "niah": 90, "nextqa": 100}
BUSY = re.compile(
    r"^/[^ ]*Python[^ ]* .*(-m (videoqa\.inference|videoqa\.pooled_probe|textqa\.inference|videoqa\.train_gates|"
    r"mlx_vlm\.models\.qwen2\.duoattention\.train|mlx_vlm\.convert)|probe_train_memory)"
)
ENV = dict(os.environ, PYTHONPATH=str(P / "mlx_vlm"), HF_HUB_OFFLINE="1")


def say(msg):
    print(f"[{dt.datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


CURRENT = {"job": None, "since": time.time()}


def heartbeat(every=300):
    """A timestamped line every `every` seconds, whatever the runner is doing."""
    while True:
        time.sleep(every)
        job = CURRENT["job"] or "idle/waiting"
        say(f"HEARTBEAT job={job} running {int(time.time() - CURRENT['since']) // 60} min, "
            f"free mem {free_pct()}%, pause={PAUSE.exists()}")


def busy():
    ps = subprocess.run(["ps", "-axo", "command"], capture_output=True, text=True).stdout
    return any(BUSY.search(l) for l in ps.splitlines())


def free_pct():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()
    m = re.search(r"(\d+)%", out[-1]) if out else None
    return int(m.group(1)) if m else 100


def wait_gpu():
    n = 0
    while busy() or free_pct() < 20 or PAUSE.exists():
        if n % 30 == 0:
            say(f"  waiting (busy={busy()} free={free_pct()}% pause={PAUSE.exists()})")
        n += 1
        time.sleep(60)


def jobs():
    if not QUEUE.exists():
        return []
    return [l.strip() for l in QUEUE.read_text().splitlines() if l.strip() and not l.strip().startswith("#")]


def remove_line(line, dest):
    lines = QUEUE.read_text().splitlines()
    for i, l in enumerate(lines):
        if l.strip() == line:
            del lines[i]
            break
    tmp = QUEUE.with_name(".tmp_" + QUEUE.name)
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, QUEUE)
    with open(OUT / dest, "a") as f:
        f.write(f"{line}  # {dt.datetime.now():%m-%d %H:%M}\n")


def apply_fallback(text):
    """Queue text with the FALLBACK block's commented job lines uncommented and
    moved before the first active job; (new_text, n_lines). n = 0: no block."""
    lines = text.splitlines()
    try:
        h = next(i for i, l in enumerate(lines) if l.startswith(FALLBACK_HEADER))
    except StopIteration:
        return text, 0
    block, rest = [], lines[: h + 1]
    i = h + 1
    while i < len(lines) and lines[i].startswith("#") and not lines[i].startswith("# ---"):
        body = lines[i][1:].strip()
        if body.split(" ")[0] in JOB_KINDS:
            block.append(body)
        else:
            rest.append(lines[i])
        i += 1
    rest[h] = rest[h].replace(FALLBACK_HEADER, "# --- (FALLBACK 3-type core: inserted at the head by the runner)")
    rest += lines[i:]
    first = next((j for j, l in enumerate(rest) if l.strip() and not l.strip().startswith("#")), len(rest))
    return "\n".join(rest[:first] + block + rest[first:]) + "\n", len(block)


def maybe_fallback(now=None):
    now = now or dt.datetime.now()
    if not QUEUE.exists() or D_READY.exists():
        return False
    if any("exp1_4types" in l for l in jobs()):  # latch: 4-type lines were inserted, the fallback is off for good
        D_READY.write_text(f"written by the runner at {now:%a %H:%M}: exp1_4types line seen in the queue\n")
        say("D_READY written (exp1_4types line in the queue); fallback disabled")
        return False
    if now < FALLBACK_AT:
        return False
    text = QUEUE.read_text()
    new, n = apply_fallback(text)
    if not n:
        return False
    tmp = QUEUE.with_name(".tmp_" + QUEUE.name)
    tmp.write_text(new)
    os.replace(tmp, QUEUE)
    say(f"FALLBACK 3-type: D_READY absent at {now:%a %H:%M}; inserted {n} exp1_3types lines at the head of the queue")
    return True


def path(p):
    return p if p == "none" or p.startswith("/") else str(OUT / p)


def rows(f):
    try:
        return sum(1 for l in open(f) if l.strip())
    except FileNotFoundError:
        return 0


def estimate(line):
    """Expected seconds for a job line (for ETAs)."""
    w = shlex.split(line)
    kind = w[0]
    if kind == "train":
        steps = int(w[w.index("--steps") + 1]) if "--steps" in w else 100
        done = 0
        log = OUT / w[1] / "log.txt"
        if log.exists() and (OUT / w[1] / "checkpoint.safetensors").exists():
            done = len([l for l in open(log) if re.match(r"step \d+: (video|text)", l)])
        if (OUT / w[1] / "probs.json").exists():
            return 60
        return (steps - done) * SPS + 180
    if kind in SPQ:
        have = rows(result_file(kind, w[1], line))
        return max(0, expected_rows(kind, line) - have) * SPQ[kind] + 150
    if kind == "profile":
        return 20 * 90 + 150
    if kind == "efficiency":
        return 6 * 70 + 120
    return 15


def expected_rows(kind, line):
    """Questions a job line should answer: COUNT, or N - M for
    `--subset N [--exclude-subset M]` (nested subsets, videoqa/subsets.py)."""
    w = shlex.split(line)
    if kind in ("vnbench", "vnfull") and "--subset" in w:
        n = int(w[w.index("--subset") + 1])
        return n - (int(w[w.index("--exclude-subset") + 1]) if "--exclude-subset" in w else 0)
    return COUNT[kind]


def frames_of(line, default):
    w = shlex.split(line)
    return int(w[w.index("--frames") + 1]) if "--frames" in w else default


def result_file(kind, tag, line=""):
    if kind in ("vnbench", "vnord", "vnfull"):
        return P / f"results/vnbench/{tag}_f{frames_of(line, 64)}.jsonl"
    if kind == "nextqa":
        return P / f"results/nextqa/{tag}_f32.jsonl"
    return P / f"results/niah/{tag}.jsonl"


def plan():
    t = time.time()
    say("plan (if the GPU were free now):")
    for line in jobs():
        t += estimate(line)
        print(f"    {dt.datetime.fromtimestamp(t):%a %H:%M}  {line}", flush=True)


def run(cmd, log, poll=None):
    say(f"  $ {' '.join(cmd)}  >> {log}")
    with open(log, "a") as f:
        proc = subprocess.Popen(["nice", "-n", "10"] + cmd, cwd=P, env=ENV, stdout=f, stderr=subprocess.STDOUT)
        while True:
            try:
                rc = proc.wait(timeout=20)
                break
            except subprocess.TimeoutExpired:
                if poll:
                    poll()
        if poll:
            poll()
        return rc


def health_poller(run_dir):
    """Reports run_dir/health_step*.json once to runner.log as HEALTH OK /
    HEALTH UNHEALTHY (no auto-abort)."""
    def poll():
        try:
            for h in sorted(run_dir.glob("health_step*.json")):
                mark = h.with_suffix(".reported")
                if mark.exists():
                    continue
                try:
                    r = json.loads(h.read_text())
                except (json.JSONDecodeError, OSError):
                    return  # being written
                short = {k: v for k, v in r.items() if k != "r_sets"}
                say(f"HEALTH {'OK' if r['healthy'] else 'UNHEALTHY'} {run_dir.name} step {r['step']}: {json.dumps(short)}")
                mark.write_text("")
        except Exception as e:  # never let reporting kill the runner
            say(f"ERROR health poller ({run_dir.name}): {e!r}")

    return poll


def do(line):
    w = shlex.split(line)
    kind, a = w[0], w[1:]
    if kind == "train":
        name, pol, extra = a[0], a[1], a[2:]
        d = OUT / name
        # No skip here: the training script itself exits at once if the run
        # finished with the same config hash, and refuses on a mismatch.
        cmd = [PY, "-u", "-m", "videoqa.train_gates_multipolicy", "--policies", pol, "--run-name", name,
               "--model", MODEL, "--init-gates", INIT] + extra  # fmt: skip
        if (d / "checkpoint.safetensors").exists():
            cmd.append("--resume")
        wait_gpu()
        rc = run(cmd, OUT / f"{name}_stdout.log", poll=health_poller(d))
        ok = rc == 0 and (d / "probs.json").exists()
        if ok:
            say(f"  {name}: {open(d / 'log.txt').read().splitlines()[-1][:400]}")
        return ok
    if kind == "assign":
        run_dir, budget, extra = path(a[0]), a[1], a[2:]
        if "--r-heads-from" in extra:
            i = extra.index("--r-heads-from") + 1
            extra[i] = path(extra[i])
        return run([PY, "-m", "videoqa.assign_multipolicy", run_dir, "--budget", budget] + extra, OUT / "assign.log") == 0
    if kind == "swap":
        if "=" in a[1]:  # FROM=TO[,FROM=TO]: e.g. D256:k4=C256:quad (same heads, other policy)
            opt = ["--swap", a[1]]
        elif a[1].startswith("D:"):  # D:random / D:reversed / D:uniform: D selection controls
            opt = ["--swap-d-select", a[1][2:]]
        else:
            opt = ["--swap-c", a[1]]
        return run([PY, "-m", "videoqa.assign_multipolicy", path(a[0])] + opt, OUT / "assign.log") == 0
    if kind in ("vnbench", "vnord", "vnfull", "nextqa", "niah"):
        tag, aj, extra = a[0], path(a[1]), a[2:]
        res = result_file(kind, tag, line)
        # No skip on the row count: the eval itself returns at once when every
        # question was answered with the same run signature, and refuses files
        # written by another configuration (stale results).
        if aj != "none" and not Path(aj).exists():
            say(f"  missing assignment {aj}")
            return False
        am = [] if aj == "none" else ["--assignment", aj]
        if SMOKE:
            extra = extra + (["--samples", "1", "--lengths", "4096", "--tasks", "niah_single_1"] if kind == "niah" else ["--limit", "2"])
        if kind == "niah":
            cmd = [PY, "-u", "-m", "textqa.inference", "--model", MODEL, "--name", tag, "--samples", "10"] + am + extra
        else:
            sub = {"vnbench": ["--subset", "60"], "vnord": ["--subset-ord", "30"], "vnfull": [], "nextqa": ["--limit", "100"]}[kind]
            ds = "vnbench" if kind in ("vnord", "vnfull") else kind
            cmd = [PY, "-u", "-m", "videoqa.inference", "--dataset", ds, "--model", MODEL, "--name", tag] + sub + am + extra
        wait_gpu()
        say(f"  {tag}: {rows(res)}/{expected_rows(kind, line)} done, ETA {dt.datetime.now() + dt.timedelta(seconds=estimate(line)):%a %H:%M}")
        rc = run(cmd, OUT / f"eval_{tag}.log")
        if rc != 0:
            say(f"ERROR {tag}: eval exited {rc} (see {OUT / f'eval_{tag}.log'})")
            return False
        n = rows(res)
        if n:
            r = [json.loads(l) for l in open(res)]
            key = "score" if kind == "niah" else None
            acc = sum((x["score"] if key else x["pred"] == x["gt"]) for x in r) / len(r)
            say(f"  {tag}: acc {acc:.3f} on {n}")
        return n >= (1 if SMOKE else expected_rows(kind, line))
    if kind == "profile":
        f = OUT / "profile_7b.jsonl"
        wait_gpu()
        run([PY, "-u", "-m", "videoqa.pooled_probe.profile_attention", "--model", MODEL, "--gates", INIT,
             "--sparsity", "0.75", "--out", str(f)] + (["--per-task", "1", "1", "0", "--frames", "16"] if SMOKE else []),
            OUT / "profile_7b.log")  # fmt: skip
        try:
            return len({json.loads(l)["id"] for l in open(f)}) >= (1 if SMOKE else 20)
        except FileNotFoundError:
            return False
    if kind == "analysis":
        return run(["python3", "videoqa/multipolicy_heads.py", str(OUT / "profile_7b.jsonl"), path(a[0]),
                    "--out", str(OUT / "head_analysis")], OUT / "head_analysis.log") == 0  # fmt: skip
    if kind == "efficiency":
        name, extra = a[0], a[1:]
        for flag in ("--duo-assignment", "--assignment"):
            if flag in extra:
                i = extra.index(flag) + 1
                extra[i] = path(extra[i])
        f = OUT / "efficiency.jsonl"
        if f.exists() and any(json.loads(l)["config"] == name for l in open(f)):
            return True
        wait_gpu()
        if SMOKE:
            extra = extra + ["--prompts", "2", "--frames", "16", "--decode-tokens", "4", "--chunks", "0", "1024"]
        return run([PY, "-u", "-m", "videoqa.inference_efficiency", "--model", MODEL, "--name", name] + extra,
                   OUT / "efficiency.log") == 0  # fmt: skip
    if kind == "sh":
        return subprocess.run(" ".join(a), shell=True, cwd=P, env=ENV).returncode == 0
    say(f"  unknown job kind {kind!r}")
    return False


def main():
    lock = OUT / ".runner.pid"
    if lock.exists():
        try:
            os.kill(int(lock.read_text()), 0)
            say(f"runner already running (pid {lock.read_text()})")
            return 3
        except (ProcessLookupError, ValueError):
            pass
    lock.write_text(str(os.getpid()))
    threading.Thread(target=heartbeat, daemon=True).start()
    tries = {}
    try:
        plan()
        while True:
            maybe_fallback()
            q = jobs()
            if not q:
                say("QUEUE EMPTY")
                return 0
            if PAUSE.exists():
                wait_gpu()
                continue
            line = q[0]
            CURRENT.update(job=line, since=time.time())
            say(f"START {line} (ETA {dt.datetime.now() + dt.timedelta(seconds=estimate(line)):%a %H:%M})")
            ok = do(line)
            CURRENT.update(job=None, since=time.time())
            if ok:
                say(f"DONE {line}")
                remove_line(line, "queue_done.txt")
                plan()
            elif PAUSE.exists():
                say(f"STOPPED {line} (paused; stays in the queue)")
            else:
                tries[line] = tries.get(line, 0) + 1
                say(f"ERROR job failed: {line} (try {tries[line]}/3; see its log)")
                if tries[line] >= 3:
                    say(f"ERROR giving up on {line} (moved to queue_failed.txt)")
                    remove_line(line, "queue_failed.txt")
                else:
                    time.sleep(60)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plan":
        plan()
    else:
        try:
            sys.exit(main() or 0)
        except Exception:
            for l in traceback.format_exc().splitlines():
                say(f"ERROR {l}")
            sys.exit(1)
