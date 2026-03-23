import os

for root, dirs, files in os.walk("..", topdown=True):
    # Ignore venvs and hidden dirs
    dirs[:] = [d for d in dirs if d not in ("eval_env", ".venv", "__pycache__", ".git")]
    level = root.count(os.sep)
    indent = " " * 4 * (level)
    print(f"{indent}{os.path.basename(root)}/")
    subindent = " " * 4 * (level + 1)
    for f in files:
        print(f"{subindent}{f}")