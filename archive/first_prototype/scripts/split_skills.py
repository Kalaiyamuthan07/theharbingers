"""Split skills.md into .agents/skills/<name>/SKILL.md folders.

Usage: python scripts/split_skills.py skills.md .agents/skills
"""
import re
import sys
from pathlib import Path

MARKER = re.compile(r"^<!-- skill: ([a-z0-9-]+) -->\s*$", re.MULTILINE)


def main(src: str, out_dir: str) -> None:
    text = Path(src).read_text(encoding="utf-8")
    matches = list(MARKER.finditer(text))
    if not matches:
        sys.exit("No skill markers found")
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end():end].strip()
        body = re.sub(r"\n---\s*$", "", body).strip() + "\n"
        if not body.startswith("---"):
            sys.exit(f"Skill {m.group(1)} has no frontmatter")
        folder = Path(out_dir) / m.group(1)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(body, encoding="utf-8")
        print(f"wrote {folder / 'SKILL.md'}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
