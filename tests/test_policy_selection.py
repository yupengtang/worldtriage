from scripts.select_policy import choose_policy, parse_policy_key


def test_parse_separate_router_thresholds():
    key = ("typed_noise_threshold_0.8_conflict_threshold_0.95_"
           "noise_blend_0.25_conflict_blend_0.75")
    assert parse_policy_key(key) == (0.8, 0.95, 0.25, 0.75)


def test_parse_legacy_shared_threshold():
    assert parse_policy_key(
        "typed_threshold_0.9_noise_0.25_conflict_0.75") == (
            0.9, 0.9, 0.25, 0.75)


def test_identity_is_fail_safe_when_all_repairs_have_negative_dev_gain():
    key = ("typed_noise_threshold_0.8_conflict_threshold_0.95_"
           "noise_blend_0.25_conflict_blend_0.75")
    result = {"partition": "dev", "families": {
        family: {key: [-.01, -.015, -.005]}
        for family in ("delay", "stale", "noise", "conflict")}}

    policy = choose_policy(result)

    assert policy["identity"] is True
    assert policy["noise_threshold"] > 1
    assert policy["conflict_threshold"] > 1
