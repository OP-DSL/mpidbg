"""Header/annotation parser for MPI-BugBench (MBB/MBI) style test programs (WI-037).

Recognised metadata (any comment style):
    BEGIN_MBB_HEADER | BEGIN_MBI_TESTS | BEGIN_MBB_TESTS ... END_*
        $ mpirun -np 4 ${EXE}        process count (also `-n 4`, `@requires_processes 4`)
        | KNOWN_GAP: text            mpidbg is known to miss this one (scored XFAIL; XPASS once it is fixed)
        | ERROR: CallOrdering        bug class; `| OK` (or no ERROR line + OK name) marks a correct program
    /* MBIERROR */, /* MBIERROR1 */, // ERROR   mark the buggy source lines (1-based)
File names `*-OK.*`, `*_ok.*`, `ok_*`, `Correct-*` also mean "correct program".
"""
import os
import re
from dataclasses import dataclass, field
from typing import List, Optional

DEFAULT_NP = 2
BEGIN = re.compile(r"BEGIN_(MBB_HEADER|MBI_TESTS|MBB_TESTS)")
END = re.compile(r"END_(MBB_HEADER|MBI_TESTS|MBB_TESTS)")
NP_RES = [re.compile(r"-np\s+(\d+)"), re.compile(r"\s-n\s+(\d+)"), re.compile(r"@requires_processes\s+(\d+)")]
ERR_LINE = re.compile(r"MBIERROR\d*|//\s*ERROR\b|!\s*ERROR\b")
LANGS = {".c": "c", ".cc": "cpp", ".cpp": "cpp", ".f90": "fortran", ".f": "fortran", ".py": "python"}

# bug class -> accepted outcomes of `mpidbg --offline` (override with `| EXPECT:`)
DEFAULT_EXPECT = {
    "CallOrdering": ["suspected_deadlock", "fault"],
    "GlobalParameterMissmatch": ["suspected_deadlock", "fault"],
    "GlobalParameterMismatch": ["suspected_deadlock", "fault"],
    "LocalParameterMissmatch": ["suspected_deadlock", "fault"],
    "LocalParameterMismatch": ["suspected_deadlock", "fault"],
    "InvalidParam": ["fault"],
}
CATEGORY = {
    "CallOrdering": "CallOrdering",
    "GlobalParameterMissmatch": "ParameterMismatch",
    "GlobalParameterMismatch": "ParameterMismatch",
    "LocalParameterMissmatch": "ParameterMismatch",
    "LocalParameterMismatch": "ParameterMismatch",
    "InvalidParam": "InvalidParam",
}


@dataclass
class MbbTestCase:
    path: str
    language: str = "c"
    np: int = DEFAULT_NP
    expected_ok: bool = False
    error_class: Optional[str] = None
    error_lines: List[int] = field(default_factory=list)
    expect: List[str] = field(default_factory=list)  # accepted outcomes
    known_gap: Optional[str] = None  # `| KNOWN_GAP: why` -- a documented mpidbg gap, scored XFAIL instead of FN

    @property
    def name(self):
        stem, ext = os.path.splitext(os.path.basename(self.path))
        return stem if ext.lower() == ".c" else "%s-%s" % (stem, ext.lower().lstrip("."))

    @property
    def category(self):
        if self.expected_ok:
            return "Correct"
        return CATEGORY.get(self.error_class or "", self.error_class or "Unclassified")


def _name_says_ok(base):
    b = base.lower()
    return bool(re.search(r"(^|[-_.])ok([-_.]|$)", b)) or b.startswith("correct")


def parse_text(text, path="<text>"):
    base = os.path.basename(path)
    case = MbbTestCase(path=path, language=LANGS.get(os.path.splitext(base)[1].lower(), "c"))
    in_hdr, saw_ok, np_seen = False, False, False
    for n, line in enumerate(text.splitlines(), 1):
        if BEGIN.search(line):
            in_hdr = True
        if in_hdr:
            for rx in NP_RES:
                m = rx.search(line)
                if m and not np_seen:
                    case.np, np_seen = int(m.group(1)), True
            m = re.search(r"\|\s*ERROR:?\s+(.+?)\s*(\*/)?$", line)
            if m:
                case.error_class = m.group(1)
            if re.search(r"\|\s*OK\b", line):
                saw_ok = True
            m = re.search(r"\|\s*EXPECT:\s*([a-z_,\s]+)", line)
            if m:
                case.expect = [x.strip() for x in m.group(1).split(",") if x.strip()]
            m = re.search(r"\|\s*KNOWN_GAP:\s*(.+?)\s*(\*/)?$", line)
            if m:
                case.known_gap = m.group(1)
        if END.search(line):
            in_hdr = False
        if not in_hdr and ERR_LINE.search(line):
            case.error_lines.append(n)
    case.expected_ok = (saw_ok or _name_says_ok(base)) and not case.error_class
    if not case.expected_ok and not case.expect:
        case.expect = list(DEFAULT_EXPECT.get(case.error_class or "", ["suspected_deadlock", "fault"]))
    if case.expected_ok:
        case.expect = ["completed"]
    return case


def parse_file(path):
    with open(path, errors="replace") as f:
        return parse_text(f.read(), path)
