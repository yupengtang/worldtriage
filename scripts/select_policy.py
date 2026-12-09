"""Freeze a typed repair policy using development-video results."""
import argparse
import json
import re


NEW_KEY = re.compile(
    r"typed_noise_threshold_([^_]+)_conflict_threshold_([^_]+)"
    r"_noise_blend_([^_]+)_conflict_blend_([^_]+)$")
OLD_KEY = re.compile(
    r"typed_threshold_([^_]+)_noise_([^_]+)_conflict_([^_]+)$")


def parse_policy_key(key):
    match = NEW_KEY.fullmatch(key)
    if match:
        return tuple(float(value) for value in match.groups())
    match = OLD_KEY.fullmatch(key)
    if match:
        threshold, noise_blend, conflict_blend = (
            float(value) for value in match.groups())
        return threshold, threshold, noise_blend, conflict_blend
    raise ValueError(f"unrecognized policy key: {key}")


def choose_policy(result, max_worst_drop=.02,
                  target_families=("noise", "conflict"), source=None):
    if result.get("partition") != "dev":
        raise ValueError("policy selection requires development results")
    families = sorted(result["families"])
    targets = list(target_families)
    if not set(targets).issubset(families):
        raise ValueError("target families must occur in the development result")
    common = set.intersection(*(set(result["families"][f]) for f in families))
    # The exact identity path is a real policy, not just rhetoric.  It is always
    # feasible and prevents calibration from selecting a negative-gain repair
    # merely because every nonidentity point is worse.
    candidates = [(0.0, 0.0, "identity",
                   [[0.0, 0.0, 0.0] for _ in families])]
    for key in common:
        estimates = [result["families"][f][key] for f in families]
        means = {family: result["families"][family][key][0]
                 for family in families}
        lower = {family: result["families"][family][key][1]
                 for family in families}
        if min(lower.values()) >= -max_worst_drop:
            target_mean = sum(means[family] for family in targets) / len(targets)
            candidates.append((target_mean, min(lower.values()), key, estimates))
    macro, worst, key, estimates = max(candidates)
    identity = key == "identity"
    if identity:
        noise_threshold, conflict_threshold = 2.0, 2.0
        noise_blend, conflict_blend = 0.0, 0.0
    else:
        noise_threshold, conflict_threshold, noise_blend, conflict_blend = (
            parse_policy_key(key))
    chosen = {"noise_threshold": noise_threshold,
              "conflict_threshold": conflict_threshold,
              "noise_blend": noise_blend, "conflict_blend": conflict_blend,
              "identity": identity, "source": source,
              "criterion": ("max target-family mean over typed candidates plus identity, "
                            "subject to every family CI lower bound >= -max_worst_drop"),
              "max_worst_drop": max_worst_drop, "dev_macro_gain": macro,
              "dev_worst_lower_bound": worst, "families": families,
              "target_families": targets,
              "dev_estimates": estimates}
    if result.get("support_threshold") is not None:
        chosen["support_threshold"] = float(result["support_threshold"])
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result")
    parser.add_argument("--max-worst-drop", type=float, default=.02)
    parser.add_argument("--target-families", default="noise,conflict")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = json.load(open(args.result))
    chosen = choose_policy(
        result, args.max_worst_drop,
        tuple(family.strip() for family in args.target_families.split(",")),
        source=args.result)
    with open(args.out, "w") as handle:
        json.dump(chosen, handle, indent=2)
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
