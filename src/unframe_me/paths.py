import os
from pathlib import Path

from platformdirs import user_config_dir, user_data_dir

APP_NAME = "unframe-me"
LEGACY_APP_NAME = "bg-remover"


def _directory(variable, resolve):
    override = os.environ.get(variable)

    def base(name):
        return Path(override) / name if override else Path(resolve(name, False))

    current, legacy = base(APP_NAME), base(LEGACY_APP_NAME)
    # The project was renamed from bg-remover; carry existing data over once.
    if not current.exists() and legacy.is_dir():
        try:
            legacy.rename(current)
        except OSError:
            return legacy
    return current


def data_directory():
    return _directory("XDG_DATA_HOME", user_data_dir)


def config_directory():
    return _directory("XDG_CONFIG_HOME", user_config_dir)
