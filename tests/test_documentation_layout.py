"""Project override: docs is literature-only, not a planning-tool workspace."""
from pathlib import Path


ROOT=Path(__file__).resolve().parents[1]


def test_docs_has_no_planning_tool_directories():
    forbidden={'superpowers','plans','specs'}
    offenders=[str(p.relative_to(ROOT)) for p in (ROOT/'docs').rglob('*')
               if p.is_dir() and p.name.lower() in forbidden]
    assert not offenders, f'Move planning artifacts to .superpowers/: {offenders}'


def test_superpowers_override_is_documented_in_root_contract():
    text=(ROOT/'AGENTS.md').read_text()
    assert '`docs/` **只存放与项目相关的文献**' in text
    assert '.superpowers/plans/' in text and '.superpowers/specs/' in text


def test_literature_directory_is_not_blanket_ignored():
    patterns={line.strip() for line in (ROOT/'.gitignore').read_text().splitlines()}
    assert not patterns & {'docs','docs/','docs/*','docs/**','/docs/','/docs/**'}
