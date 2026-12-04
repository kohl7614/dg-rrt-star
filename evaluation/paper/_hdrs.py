import re
lines = open("tables.md", encoding="utf-8").read().split("\n")
headers = set()
for i, ln in enumerate(lines):
    if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[-: |]+\|$", lines[i+1]):
        for c in ln.strip("|").split("|"):
            headers.add(c.strip())
print(len(headers), "unique headers")
for h in sorted(headers):
    print("  ", h)
