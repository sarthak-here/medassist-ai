import pytest

from medassist.cli import build_parser


def test_counts_must_be_positive():
    parser = build_parser()
    assert parser.parse_args(["ingest", "--max-results", "50"]).max_results == 50
    for argv in (["ingest", "--max-results", "0"], ["retrieve", "q", "--top-k", "-1"], ["ask", "q", "--top-k", "x"]):
        with pytest.raises(SystemExit):
            parser.parse_args(argv)
