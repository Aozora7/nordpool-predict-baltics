"""Tests for static GitHub Pages site assembly."""

import pytest

from nordpool_predict_baltics.site_builder import build_site


def _seed_site(site_dir):
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "index.html").write_text("<h1>Test</h1>\n", encoding="utf-8")
    (site_dir / "style.css").write_text("body {}\n", encoding="utf-8")
    (site_dir / "CNAME").write_text("nordpool.aozora.one\n", encoding="utf-8")
    (site_dir / ".nojekyll").write_text("", encoding="utf-8")


def test_build_site_copies_assets_and_excludes_backtest(tmp_path):
    site_dir = tmp_path / "site"
    out_dir = tmp_path / "output"
    dest_dir = tmp_path / "_site"

    _seed_site(site_dir)
    (out_dir / "lv").mkdir(parents=True)
    (out_dir / "ee").mkdir(parents=True)
    (out_dir / "backtest").mkdir(parents=True)
    (out_dir / "backtest-winter-2026").mkdir(parents=True)

    (out_dir / "index.json").write_text("{}\n", encoding="utf-8")
    (out_dir / "lv" / "forecast.json").write_text("{}\n", encoding="utf-8")
    (out_dir / "lv" / "history.json").write_text("{}\n", encoding="utf-8")
    (out_dir / "ee" / "forecast.json").write_text("{}\n", encoding="utf-8")
    (out_dir / "backtest" / "backtest_report.html").write_text("secret\n", encoding="utf-8")
    (out_dir / "backtest-winter-2026" / "backtest_report.json").write_text("{}\n", encoding="utf-8")

    # Seed a stale file in dest_dir to confirm clean rebuild
    dest_dir.mkdir(parents=True)
    (dest_dir / "stale.txt").write_text("old\n", encoding="utf-8")

    result = build_site(site_dir, out_dir, dest_dir)
    assert result == dest_dir.resolve()
    assert not (dest_dir / "stale.txt").exists()
    assert (dest_dir / "index.html").exists()
    assert (dest_dir / "CNAME").read_text(encoding="utf-8").strip() == "nordpool.aozora.one"
    assert (dest_dir / ".nojekyll").exists()
    assert (dest_dir / "index.json").exists()
    assert (dest_dir / "lv" / "forecast.json").exists()
    assert (dest_dir / "lv" / "history.json").exists()
    assert (dest_dir / "ee" / "forecast.json").exists()
    assert not (dest_dir / "backtest").exists()
    assert not (dest_dir / "backtest-winter-2026").exists()


def test_build_site_missing_data_flag(tmp_path):
    site_dir = tmp_path / "site"
    out_dir = tmp_path / "empty_output"
    dest_dir = tmp_path / "_site"

    _seed_site(site_dir)
    out_dir.mkdir(parents=True)

    with pytest.raises(FileNotFoundError):
        build_site(site_dir, out_dir, dest_dir)

    build_site(site_dir, out_dir, dest_dir, allow_missing_data=True)
    assert (dest_dir / "index.html").exists()
    assert (dest_dir / "CNAME").exists()
    assert not (dest_dir / "index.json").exists()
