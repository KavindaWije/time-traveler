from timetraveler.tools import ToolBox
from timetraveler.verifier import extract_hash_candidates, verify_answer


def test_extract_ignores_words_and_dates():
    text = "Changed on 20240315 by decade-old code, see a1b2c3d and deadbeef12 and facade"
    assert extract_hash_candidates(text) == ["a1b2c3d", "deadbeef12"]


def test_real_hash_seen_in_tools_is_verified(sample_repo):
    box = ToolBox(sample_repo)
    box.run("git_log", {"path": "client.py"})
    short = sample_repo.hashes[1][:8]
    v = verify_answer(f"Retries were added in {short} (client.py:3).", sample_repo, box)
    assert v.ok and v.verified_commits == [short]


def test_fabricated_hash_is_flagged(sample_repo):
    v = verify_answer("It was added in abc1234.", sample_repo, ToolBox(sample_repo))
    assert v.unknown_commits == ["abc1234"] and not v.ok


def test_real_hash_never_returned_by_tools_is_flagged(sample_repo):
    short = sample_repo.hashes[0][:8]
    v = verify_answer(f"See {short}.", sample_repo, ToolBox(sample_repo))
    assert v.unseen_commits == [short] and not v.ok


def test_unknown_file_flagged_but_real_file_ok(sample_repo):
    v = verify_answer("See client.py:2 and ghost.py:10.", sample_repo, ToolBox(sample_repo))
    assert v.unknown_files == ["ghost.py"]
