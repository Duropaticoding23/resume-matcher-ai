import json

import pytest

from matcher.taxonomy.normalizer import (SkillNormalizer, extract_skills,
                                         load_taxonomy)


def canon(text):
    return extract_skills(text)["canonical_skills"]


# ---- punctuation skills -------------------------------------------------
def test_cpp_and_csharp_with_symbols():
    assert canon("Experienced in C++ and C#.") == ["cpp", "csharp"]


def test_dotnet_leading_dot():
    assert canon("Built services on .NET and ASP.NET") == ["dotnet"]


def test_nodejs_variants_all_map_to_one_skill():
    for t in ["Node.js", "NodeJS", "node js", "NODE.JS"]:
        assert canon(t) == ["nodejs"], t


def test_messy_resume_vs_job_description_agree():
    resume = canon("NodeJS, Vue 3, C++, sklearn")
    job = canon("Node.js, Vue.js, C++, scikit-learn")
    assert resume == job == ["cpp", "nodejs", "scikit-learn", "vue"]


def test_skill_at_end_of_sentence_matches():
    assert canon("I mostly write Python.") == ["python"]


def test_cicd_with_slash():
    assert canon("Set up CI/CD with GitHub Actions") == ["ci-cd", "github-actions"]


# ---- duplicates / ordering ---------------------------------------------
def test_duplicates_collapse_to_unique_sorted():
    out = extract_skills("python, Python, PYTHON3 and py; sklearn, scikit learn")
    assert out["canonical_skills"] == ["python", "scikit-learn"]
    assert out["canonical_skills"] == sorted(set(out["canonical_skills"]))


def test_matched_aliases_report_found_aliases():
    out = extract_skills("SKLearn and Postgres")
    assert out["matched_aliases"] == ["postgres", "sklearn"]
    assert out["canonical_skills"] == ["postgresql", "scikit-learn"]


def test_multiword_alias_across_newline_and_extra_spaces():
    assert canon("machine   learning\nand deep\nlearning") == ["deep-learning", "machine-learning"]


def test_longest_alias_wins_react_native_vs_react():
    assert canon("React Native") == ["react-native"]
    assert canon("React Native and React") == ["react", "react-native"]


# ---- empty / invalid input ---------------------------------------------
def test_empty_and_whitespace_text():
    empty = {"canonical_skills": [], "matched_aliases": []}
    assert extract_skills("") == empty
    assert extract_skills("   \n\t ") == empty
    assert extract_skills(None) == empty


def test_non_string_raises_type_error():
    with pytest.raises(TypeError):
        extract_skills(123)


# ---- false-positive traps ----------------------------------------------
def test_go_not_matched_in_google_or_good():
    assert canon("Google Sheets & good leadership") == []


def test_go_only_matches_capital_go_or_golang():
    assert canon("Wrote services in Go") == ["go"]
    assert canon("Golang developer") == ["go"]
    assert canon("ready to go home") == []


def test_r_not_matched_inside_react_or_rd():
    assert canon("React developer") == ["react"]
    assert canon("Worked in R&D") == []
    assert canon("Statistics in R and Python") == ["python", "r"]


def test_java_is_not_javascript_and_sql_is_not_mysql():
    assert canon("JavaScript") == ["javascript"]
    assert canon("MySQL") == ["mysql"]
    assert canon("Java and SQL") == ["java", "sql"]


def test_go_mod_and_node_extension_not_matched():
    assert canon("see go.mod and app.jsx") == []


# ---- taxonomy file ------------------------------------------------------
def test_taxonomy_size_requirements():
    tax = load_taxonomy()
    assert len(tax) >= 60
    assert sum(len(a) for a in tax.values()) >= 80


def test_every_alias_maps_back_to_its_own_canonical_skill():
    n = SkillNormalizer()
    for canonical, aliases in load_taxonomy().items():
        for alias in aliases:
            text = {"go": "Go", "r": "R", "c": "C"}.get(alias, alias)
            assert extract_skills(text)["canonical_skills"] == [canonical], alias


def test_duplicate_alias_across_skills_is_rejected(tmp_path):
    bad = tmp_path / "t.json"
    bad.write_text(json.dumps({"a": ["x"], "b": ["x"]}))
    with pytest.raises(ValueError):
        load_taxonomy(bad)


def test_custom_taxonomy_is_used():
    n = SkillNormalizer({"foo": ["foo", "f00"]})
    assert n.extract("F00 rocks")["canonical_skills"] == ["foo"]
