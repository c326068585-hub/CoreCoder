# Configuration Precedence

The application resolves its configuration from four sources. They are
applied from **lowest to highest precedence**:

1. built-in defaults (see `app/config.py` `DEFAULTS`)
2. config file — `settings.ini`, section `[app]`
3. environment variables — prefixed `APP_` (e.g. `APP_ENDPOINT`,
   `APP_RETRIES`, `APP_TIMEOUT`, `APP_CACHE_SIZE`, `APP_LOG_LEVEL`)
4. CLI overrides — flags like `--endpoint`, `--retries`, `--timeout`,
   `--cache-size`, `--log-level`

## Example

`settings.ini` sets `endpoint = http://file/api`. The environment sets
`APP_ENDPOINT=http://env/api`. The CLI passes `--endpoint http://cli/api`.
The effective `endpoint` must be `http://cli/api`.

With no environment and no CLI flags, `settings.ini` wins over the defaults,
so `endpoint` is `http://file/api`.

Any source left unset falls through to the next lower-precedence source.
