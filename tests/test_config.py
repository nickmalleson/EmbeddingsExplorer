from embedding_explorer import config


def test_default_is_repo_data(monkeypatch, tmp_path):
    monkeypatch.delenv(config.DATA_ENV_VAR, raising=False)
    monkeypatch.setattr(config, "LOCAL_SETTINGS", tmp_path / "missing.toml")
    assert config.data_dir() == config.REPO_ROOT / "data"


def test_local_settings_file(monkeypatch, tmp_path):
    monkeypatch.delenv(config.DATA_ENV_VAR, raising=False)
    s = tmp_path / "settings.local.toml"
    s.write_text(f'data_dir = "{tmp_path / "from_file"}"\n')
    monkeypatch.setattr(config, "LOCAL_SETTINGS", s)
    assert config.data_dir() == tmp_path / "from_file"


def test_env_var_wins(monkeypatch, tmp_path):
    s = tmp_path / "settings.local.toml"
    s.write_text('data_dir = "/nonexistent/elsewhere"\n')
    monkeypatch.setattr(config, "LOCAL_SETTINGS", s)
    monkeypatch.setenv(config.DATA_ENV_VAR, str(tmp_path / "from_env"))
    assert config.data_dir() == tmp_path / "from_env"


def test_missing_dir_is_created(monkeypatch, tmp_path):
    target = tmp_path / "new" / "drive"
    monkeypatch.setenv(config.DATA_ENV_VAR, str(target))
    assert config.data_dir().is_dir()
