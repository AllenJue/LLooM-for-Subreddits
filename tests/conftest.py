import sys
from pathlib import Path

# Allow `import reddit_scrape` when running pytest from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
