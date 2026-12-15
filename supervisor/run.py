"""Entry point: ``python supervisor/run.py [--config supervisor/supervisor.toml]``.

Run it with system Python 3.12, not the app's venv.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from supervisor.core import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
