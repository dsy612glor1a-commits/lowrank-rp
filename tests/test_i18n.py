from app.i18n import LANGUAGES, TRANSLATIONS, t


def test_all_languages_have_identical_keys():
    base_keys = set(TRANSLATIONS["en"].keys())
    assert set(LANGUAGES.keys()) == set(TRANSLATIONS.keys())
    for code, table in TRANSLATIONS.items():
        assert set(table.keys()) == base_keys, f"Key mismatch in language '{code}'"


def test_parameterized_templates_format_cleanly():
    for code in LANGUAGES:
        assert "21" in t(code, "rebal_fmt", d=21)
        assert "8" in t(
            code,
            "live_status",
            n=8,
            days=756,
            start="2024-01-01",
            end="2026-12-27",
        )
        assert "3" in t(code, "scree_title", k=3)
        body = t(
            code,
            "thm_body",
            kappa_exact="1.0500",
            kappa_bound="1.1200",
            mu_min="0.0000",
            mu_max="0.1200",
            exact_shift="1.23e-02",
            ift_shift="1.25e-02",
            avg_pcg="2.00",
        )
        assert "1.0500" in body
        assert "1.25e-02" in body
        assert "126" in t(code, "bt_title", lookback=126, rebal=21)
