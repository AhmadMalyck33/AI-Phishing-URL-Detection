from pathlib import Path

p = Path('backend/config.py')
text = p.read_text(encoding='utf-8')

old = "str(PROJECT_ROOT / 'frontend' / 'index.html')"
new = "str(Path(__file__).resolve().parents[1] / 'frontend' / 'index.html')"

if old in text:
    p.write_text(text.replace(old, new), encoding='utf-8')
    print("Fixed!")
else:
    print("Line not found")
    print(text[:300])