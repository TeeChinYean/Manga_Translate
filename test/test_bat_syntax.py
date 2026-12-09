"""start_web_app.bat: an unescaped ( or ) in an echo inside an if-block ends the block early
('. was unexpected at this time')."""
import os
import re
import unittest

from helpers import REPO


class BatSyntaxTests(unittest.TestCase):
    def test_no_bare_parens_in_block_echo(self):
        bad = []
        for n, line in enumerate(open(os.path.join(REPO, "start_web_app.bat"), encoding="utf-8"), 1):
            if line.startswith((" ", "\t")) and line.strip().lower().startswith("echo"):
                if re.search(r"(?<!\^)[()]", line.strip()[4:]):
                    bad.append(f"{n}: {line.strip()}")
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
