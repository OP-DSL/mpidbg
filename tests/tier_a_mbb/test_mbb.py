import os, sys, unittest
sys.path.insert(0, os.path.dirname(__file__))
from mbb import parse_text


class ParserTests(unittest.TestCase):
    def test_mbi_style_header(self):
        c = parse_text("/* x\n  BEGIN_MBI_TESTS\n   $ mpirun -np 4 ${EXE}\n   | ERROR: CallOrdering\n  END_MBI_TESTS */\nint main(){\n MPI_Recv(); /* MBIERROR1 */\n}\n", "CallOrdering-x-001.c")
        self.assertEqual((c.np, c.error_class, c.error_lines, c.expected_ok), (4, "CallOrdering", [7], False))
        self.assertEqual(c.category, "CallOrdering")
        self.assertIn("suspected_deadlock", c.expect)

    def test_ok_by_name_and_default_np(self):
        c = parse_text("int main(){}\n", "Correct-mpi_send-001.c")
        self.assertTrue(c.expected_ok); self.assertEqual(c.np, 2); self.assertEqual(c.expect, ["completed"])
        self.assertTrue(parse_text("", "halo-OK.c").expected_ok)
        self.assertFalse(parse_text("", "lookup.c").expected_ok)

    def test_ok_by_header(self):
        c = parse_text("/* BEGIN_MBB_HEADER\n $ mpirun -n 3 ${EXE}\n | OK\nEND_MBB_HEADER */\n", "prog.c")
        self.assertTrue(c.expected_ok); self.assertEqual(c.np, 3)

    def test_requires_processes_and_expect_override(self):
        c = parse_text("/* BEGIN_MBB_HEADER\n @requires_processes 6\n | ERROR: InvalidParam\n | EXPECT: fault,completed\nEND_MBB_HEADER */\n", "x.c")
        self.assertEqual((c.np, c.expect, c.category), (6, ["fault", "completed"], "InvalidParam"))

    def test_mbb_code_coverage_header(self):
        c = parse_text("/* x\n\nBEGIN_MBB_TESTS\n  $ mpirun -np 2 ${EXE}\n  | ERROR Array deref\n  | array-deref-NOK\nEND_MBB_TESTS\n*/\n", "clang-tidy-array-deref-NOK.c")
        self.assertEqual((c.np, c.error_class, c.expected_ok), (2, "Array deref", False))
        ok = parse_text("BEGIN_MBB_TESTS\n  $ mpirun -np 3 ${EXE}\n  | OK\nEND_MBB_TESTS\n", "must-gatherv-OK.c")
        self.assertTrue(ok.expected_ok); self.assertEqual(ok.np, 3)

    def test_known_gap_and_names(self):
        c = parse_text("/* BEGIN_MBB_HEADER\n | ERROR: CallOrdering\n | KNOWN_GAP: silent on Open MPI\nEND_MBB_HEADER */\n", "/a/b.f90")
        self.assertEqual(c.known_gap, "silent on Open MPI"); self.assertEqual(c.name, "b-f90")
        self.assertEqual(parse_text("", "/a/b.c").name, "b")

    def test_error_comment_forms_and_fortran(self):
        c = parse_text("program p\n call MPI_Barrier(c, e) ! ERROR\nend\n", "bad.f90")
        self.assertEqual((c.language, c.error_lines), ("fortran", [2]))
        c = parse_text("a;\nb; // ERROR\n", "y.c")
        self.assertEqual(c.error_lines, [2])

    def test_header_without_np_is_not_confused_by_code(self):
        c = parse_text("/* BEGIN_MBB_HEADER\n | ERROR: CallOrdering\nEND_MBB_HEADER */\nint n = 5; // -np 9 in a comment\n", "z.c")
        self.assertEqual(c.np, 2)


if __name__ == "__main__":
    unittest.main()
