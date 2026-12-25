#!/usr/bin/env python3
"""Tier-A verification harness (WI-039): run mpidbg --offline over MBB-style programs and score it.

  tests/tier_a_mbb/run_tier_a.py [--corpus DIR ...] [--mpidbg PATH] [--work DIR] [--json OUT] [--only SUBSTR]

Each program is compiled with -g -O0, run as
  mpidbg --offline --agent --hang-timeout 3 --max-time 15 -o <work>/<name> run --msgq -- <launcher> -np N <bin>
and the logbook JSON is compared with the program's expectation (see mbb.py).
Correct programs must end `completed` (anything else is a false positive); buggy programs must end in one of the
accepted outcomes (else false negative; XFAIL if the program carries a KNOWN_GAP marker) and, when error lines are annotated, the report must name a source line
within +-2 of one of them (line localisation).
"""
import argparse, collections, json, os, re, shlex, shutil, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbb

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COMPILERS = {"c": ["mpicc"], "cpp": ["mpicxx"], "fortran": ["mpif90"]}
if os.environ.get("CRAYPE_VERSION"):  # Cray programming environment: compiler wrappers instead of mpicc
    COMPILERS = {"c": ["cc"], "cpp": ["CC"], "fortran": ["ftn"]}
FLAGS = ["-g", "-O0", "-fno-omit-frame-pointer"]


def launcher(np):
    env = os.environ.get("MPIDBG_LAUNCHER")
    if env:
        return shlex.split(env) + [str(np)]
    mpirun = shutil.which("mpirun")
    if mpirun:
        v = subprocess.run([mpirun, "--version"], capture_output=True, text=True).stdout
        if "Open MPI" in v or "OpenRTE" in v:
            extra = ["--mca", "ras", "^slurm", "--mca", "plm", "isolated"] if os.environ.get("SLURM_JOB_ID") else []
            return [mpirun, "--oversubscribe"] + extra + ["-np", str(np)]
        return [mpirun, "-np", str(np)]
    if shutil.which("mpiexec"):
        return ["mpiexec", "-n", str(np)]
    return ["srun", "--overlap", "--overcommit", "-n", str(np)]


def compile_case(c, outdir):
    cc = COMPILERS.get(c.language)
    if not cc or not shutil.which(cc[0]):
        return None, "no compiler for %s" % c.language
    exe = os.path.join(outdir, c.name)
    flags = ["-g", "-O0"] if cc[0] == "ftn" else FLAGS  # Cray ftn rejects -fno-omit-frame-pointer
    if cc[0] in ("cc", "CC"):
        flags = flags + ["-gdwarf-4"]  # LLVM's default DWARF 5 is unreadable for the GDB/binutils on some clusters
    p = subprocess.run(cc + flags + [c.path, "-o", exe], capture_output=True, text=True)
    return (exe, None) if p.returncode == 0 else (None, p.stderr.strip()[:300])


def report_text(lb):
    rc = lb.get("root_cause") or {}
    parts = [lb.get("outcome_detail", ""), rc.get("summary", ""), rc.get("location") or "", rc.get("stack_tree", "")]
    parts += rc.get("details", [])
    return "\n".join(parts)


def mentioned_lines(text, src):
    base = re.escape(os.path.basename(src))
    out = set()
    for m in re.finditer(base + r":(\d+)(?:-(\d+))?", text):
        a = int(m.group(1)); b = int(m.group(2) or a)
        out.update(range(a, b + 1))
    return out


def run_case(c, args, bindir, workdir):
    r = {"name": c.name, "category": c.category, "np": c.np, "expected": c.expect, "ok_program": c.expected_ok}
    exe, err = compile_case(c, bindir)
    if not exe:
        r.update(verdict="SKIP", reason="compile: %s" % err)
        return r
    out = os.path.join(workdir, c.name)
    cmd = [args.mpidbg, "--offline", "--agent", "--hang-timeout", "3", "--max-time", "15", "-o", out,
           "run", "--msgq", "--"] + launcher(c.np) + [exe]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.case_timeout)
        r["exit"] = p.returncode
    except subprocess.TimeoutExpired:
        r.update(verdict="ERROR", outcome="harness_timeout", reason="mpidbg exceeded %ds" % args.case_timeout)
        return r
    r["seconds"] = round(time.time() - t0, 1)
    try:
        lb = json.load(open(out + ".json"))
    except Exception as e:
        r.update(verdict="ERROR", outcome="no_report", reason="no logbook: %s; stderr: %s" % (e, p.stderr.strip()[-200:]))
        return r
    r["outcome"] = lb["outcome"]
    r["detail"] = lb.get("outcome_detail", "")[:160]
    text = report_text(lb)
    r["verdict_as_labelled"] = judge(c, lb["outcome"], text, r, update=False)
    ov = args.overrides.get(c.name)
    if ov:
        r["override"] = ov
        if ov["label"] == "OOS":
            r["verdict"] = "OOS"
            return r
        c.expected_ok = ov["label"] == "OK"
        r["category"] = "Correct" if c.expected_ok else ("Unclassified" if c.category == "Correct" else c.category)
        c.expect = ["completed"] if c.expected_ok else list(mbb.DEFAULT_EXPECT["CallOrdering"])
    r["verdict"] = judge(c, lb["outcome"], text, r, update=True)
    return r


def judge(c, outcome, text, r, update):
    """Verdict for one program; with update=True also record line localisation in r."""
    if c.expected_ok:
        return "TN" if outcome == "completed" else "FP"
    if outcome not in c.expect:
        if c.known_gap:
            if update:
                r["reason"] = "known gap: " + c.known_gap
            return "XFAIL"
        return "FN"
    if update and c.error_lines:
        seen = mentioned_lines(text, c.path)
        r["localized"] = any(abs(s - e) <= 2 for s in seen for e in c.error_lines)
    return "XPASS" if c.known_gap else "TP"


def load_overrides(path):
    """Reviewed label corrections: {name: {"label": "OK"|"NOK"|"OOS", "reason": "..."}} (see overrides.json)."""
    try:
        return json.load(open(path))
    except FileNotFoundError:
        return {}


def collect(dirs, only):
    cases = []
    for d in dirs:
        for dp, _, fs in os.walk(d):
            for f in sorted(fs):
                if os.path.splitext(f)[1].lower() in mbb.LANGS and mbb.LANGS[os.path.splitext(f)[1].lower()] != "python" and (not only or only in f):
                    cases.append(mbb.parse_file(os.path.join(dp, f)))
    return sorted(cases, key=lambda c: c.name)


def scorecard(results):
    cats = collections.OrderedDict()
    for r in results:
        s = cats.setdefault(r["category"], collections.Counter())
        s[r["verdict"]] += 1; s["total"] += 1
        if "localized" in r:
            s["loc_n"] += 1; s["loc_ok"] += 1 if r["localized"] else 0
    lines = ["=== mpidbg Tier-A Verification Scorecard ===",
             "%-22s %5s %4s %4s %4s %4s %5s %4s %4s %4s  %s" % ("Category", "Total", "TP", "TN", "FP", "FN", "XFail", "OOS", "Skip", "Err", "Line-localised")]
    tot = collections.Counter()
    for k, s in cats.items():
        loc = "%5.1f%% (%d/%d)" % (100.0 * s["loc_ok"] / s["loc_n"], s["loc_ok"], s["loc_n"]) if s["loc_n"] else "-"
        lines.append("%-22s %5d %4d %4d %4d %4d %5d %4d %4d %4d  %s" % (k, s["total"], s["TP"], s["TN"], s["FP"], s["FN"], s["XFAIL"], s["OOS"], s["SKIP"], s["ERROR"], loc))
        tot.update(s)
    loc = "%5.1f%% (%d/%d)" % (100.0 * tot["loc_ok"] / tot["loc_n"], tot["loc_ok"], tot["loc_n"]) if tot["loc_n"] else "-"
    lines.append("-" * 87)
    lines.append("%-22s %5d %4d %4d %4d %4d %5d %4d %4d %4d  %s" % ("TOTAL", tot["total"], tot["TP"], tot["TN"], tot["FP"], tot["FN"], tot["XFAIL"], tot["OOS"], tot["SKIP"], tot["ERROR"], loc))
    raw = collections.Counter(r.get("verdict_as_labelled", r["verdict"]) for r in results)
    lines.append("As labelled upstream (no reviewed overrides): TP %d TN %d FP %d FN %d XFAIL %d" % (raw["TP"], raw["TN"], raw["FP"], raw["FN"], raw["XFAIL"]))
    for r in results:
        if r.get("override"):
            lines.append("  override %-44s -> %-3s %s" % (r["name"], r["override"]["label"], r["override"]["reason"]))
    return "\n".join(lines), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="append", help="directory of programs (default: tests/tier_a_mbb/curated)")
    ap.add_argument("--mpidbg", default=os.path.join(ROOT, "target", "debug", "mpidbg"))
    ap.add_argument("--work", default=os.path.join(ROOT, "target", "tier_a"))
    ap.add_argument("--json", default=None, help="scorecard JSON (default: <work>/tier_a_scorecard.json)")
    ap.add_argument("--overrides", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "overrides.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--case-timeout", type=int, default=90)
    ap.add_argument("--no-assert", action="store_true", help="report only; do not fail on FP/FN/localisation")
    ap.add_argument("--min-localized", type=float, default=0.90)
    args = ap.parse_args()
    args.overrides = load_overrides(args.overrides)
    corpus = args.corpus or [os.path.join(ROOT, "tests", "tier_a_mbb", "curated")]
    cases = collect(corpus, args.only)
    bindir = os.path.join(args.work, "bin"); workdir = os.path.join(args.work, "reports")
    os.makedirs(bindir, exist_ok=True); os.makedirs(workdir, exist_ok=True)
    if os.environ.get("SLURM_JOB_ID") or not os.path.isdir(os.environ.get("TMPDIR", "/tmp")):
        # Inside Slurm the per-job /tmp/slurm-<id> directory can disappear when a nested srun step ends (komondor),
        # which breaks the compiler wrappers: keep temporary files in the work directory.
        os.environ["TMPDIR"] = os.path.abspath(os.path.join(args.work, "tmp"))
        os.makedirs(os.environ["TMPDIR"], exist_ok=True)
    results = []
    for c in cases:
        r = run_case(c, args, bindir, workdir)
        results.append(r)
        extra = "" if r["verdict"] in ("TP", "TN") else "  <- %s" % (r.get("reason") or r.get("detail", ""))
        print("%-5s %-28s np=%d outcome=%-18s %5ss loc=%s%s" % (r["verdict"], r["name"], r["np"], r.get("outcome", "-"), r.get("seconds", "-"), r.get("localized", "-"), extra), flush=True)
    text, tot = scorecard(results)
    print(); print(text)
    out = args.json or os.path.join(args.work, "tier_a_scorecard.json")
    json.dump({"results": results, "totals": dict(tot)}, open(out, "w"), indent=1)
    open(out.replace(".json", ".txt"), "w").write(text + "\n")
    rate = tot["loc_ok"] / tot["loc_n"] if tot["loc_n"] else 1.0
    bad = tot["FP"] or tot["FN"] or tot["ERROR"] or tot["XPASS"] or rate < args.min_localized
    print("\nscorecard written to %s" % out)
    if bad and not args.no_assert:
        print("FAIL: FP=%d FN=%d ERROR=%d XPASS=%d (remove its KNOWN_GAP marker) localised=%.2f (min %.2f)" % (tot["FP"], tot["FN"], tot["ERROR"], tot["XPASS"], rate, args.min_localized))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
