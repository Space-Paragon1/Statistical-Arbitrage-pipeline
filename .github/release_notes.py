"""Print the CHANGELOG section for a tag, with relative links made absolute.

Usage: python .github/release_notes.py v1.0.0 owner/repo
"""

import re
import sys
from pathlib import Path

tag, repo = sys.argv[1], sys.argv[2]
version = tag.removeprefix("v")
text = Path("CHANGELOG.md").read_text(encoding="utf-8")
match = re.search(rf"^## {re.escape(version)}:.*?(?=^## |\Z)", text, re.S | re.M)
if match is None:
    raise SystemExit(f"No CHANGELOG section for {version}")
base = f"https://github.com/{repo}/blob/{tag}/"
print(re.sub(r"\]\((?!https?:|#)([^)]+)\)", lambda m: f"]({base}{m.group(1)})", match.group(0)))
