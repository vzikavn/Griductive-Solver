## Project Structure

```text
Source/
├── main.py               # Top-level application entrypoint
├── pyproject.toml        # Project metadata and linter/type-checker/test configuration
├── requirements.txt      # Runtime and testing dependencies
├── puzzles/              # JSON puzzle definitions (3x3, 4x4, 5x5)
├── src/
│   ├── models.py         # Strictly typed domain models & extensions
│   ├── encoder.py        # Automatic CNFEncoder & direct SemanticEvaluator
│   ├── solver.py         # Custom DPLL SAT solver with runtime/search metrics
│   ├── agent.py          # Isolated LogicAgent (entailment, hint, trace, uniqueness)
│   ├── engine.py         # Authoritative GameEngine controlling hidden board state
│   ├── puzzle_loader.py  # JSON puzzle loader and directory discovery
│   └── gui.py            # Interactive Pygame presentation layer
```

## Quick Start

Requires **Python 3.12+**. Run all commands from the `Source/` directory:

```bash
# 1. Install runtime dependencies
pip install -r requirements.txt

# (Optional) Install editable package with dev tools (mypy, ruff, pytest)
pip install -e ".[dev]"

# 2. Run in Borderless Windowed Fullscreen (default)
python main.py

# 3. Run in a standard resizable window
python main.py --windowed --size 4

# 4. Launch with a specific JSON puzzle file
python main.py --windowed --puzzle puzzles/sample_3x3.json
```

## Controls

- **Left-click a face-down card**: Select a suspect and choose `INNOCENT` or `CRIMINAL`.
- **Right-click a face-down card**: Quickly submit `CRIMINAL` for that suspect.
- **Left-click a revealed card**: Highlight (or clear highlight for) all cells referenced by its clue.
- **`F11` or `Alt+Enter`**: Toggle between Borderless Windowed Fullscreen and Resizable Windowed mode.
- **`ESC`**: Deselect the current card or exit Borderless Windowed Fullscreen.

## Development & Verification

```bash
# Lint checks
ruff check .

# Strict static type checking
python -m mypy src tests main.py

# Unit tests
pytest
```
