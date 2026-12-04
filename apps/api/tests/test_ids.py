from moderation_api.ids import new_id


def test_new_id_format():
    rid = new_id("req")
    assert rid.startswith("req_") and len(rid) == 4 + 26
    assert new_id("req") != rid
