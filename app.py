import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_APP = os.path.join(ROOT_DIR, "frontend", "app.py")

with open(FRONTEND_APP, "r", encoding="utf-8") as f:
    code = f.read()

exec(compile(code, FRONTEND_APP, "exec"), {"__name__": "__main__", "__file__": FRONTEND_APP})
