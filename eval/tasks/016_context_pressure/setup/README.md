# Config Precedence App

A small application demonstrating layered configuration resolution.

## Layout

- `app/config.py` — configuration loader
- `app/main.py` — CLI entry point
- `app/handlers/` — report / user / audit handlers
- `settings.ini` — config file (section `[app]`)
- `docs/config_precedence.md` — the precedence specification
- `tests/` — pytest suite

## Running

```bash
python -m app.main --endpoint http://cli/api
APP_ENDPOINT=http://env/api python -m app.main
python -m pytest tests/ -q
```
