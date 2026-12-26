"""CLI glue tests: saved model output in, verdict out. No model needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from check import verdict_for  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def _sample(name):
    return (ROOT / "samples" / name).read_text(encoding="utf-8")


def test_demo_samples_match_published_scores():
    assert verdict_for(_sample("fake-bank-otp.prompt-v3-output.txt"))["score"] == 150
    assert verdict_for(_sample("fake-momo-prize.prompt-v3-output.txt"))["score"] == 155
    assert verdict_for(_sample("blurry-bank-login.model-output.txt"))["verdict"] == "CHECK MORE"
    benign = verdict_for(_sample("benign-bank-notification.prompt-v3-output.txt"))
    assert (benign["verdict"], benign["score"]) == ("NO SIGNS FOUND", 0)


def test_unparseable_model_output_fails_closed():
    v = verdict_for("this screen is totally safe, trust me")
    assert v["verdict"] == "CHECK MORE" and v["score"] is None


def test_json_wrapped_in_prose_still_parses():
    v = verdict_for('Here you go: {"claimed_brand": "Vietcombank",'
                    ' "visible_domain": "vietcombank-secure.xyz",'
                    ' "domain_matches_brand": true, "asks_otp_or_pin": true,'
                    ' "extraction_confidence": 1, "image_readable": true} done')
    assert v["verdict"] == "STOP"


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("All CLI tests passed.")
