import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scamshot.scoring import Signals, Verdict, assess, signals_from_model_json


def test_fake_bank_login_stops():
    a = assess(Signals(
        claimed_brand="Vietcombank", visible_domain="vietcombank-secure.xyz",
        domain_matches_brand=False, lookalike_domain=True,
        asks_otp_or_pin=True, urgency_pressure=True,
        extraction_confidence=0.9,
    ))
    assert a.verdict is Verdict.STOP and a.score >= 50


def test_prize_bait_fee_stops():
    a = assess(Signals(prize_or_gift_bait=True, asks_transfer_or_fee=True,
                       sender_unknown_or_personal=True, extraction_confidence=0.85))
    assert a.verdict is Verdict.STOP


def test_genuine_screen_no_signs():
    a = assess(Signals(
        claimed_brand="Vietcombank", visible_domain="vietcombank.com.vn",
        domain_matches_brand=True, extraction_confidence=0.95,
    ))
    assert a.verdict is Verdict.NO_SIGNS and a.score == 0


def test_blurry_image_fails_closed():
    a = assess(Signals(image_readable=False, extraction_confidence=0.3))
    assert a.verdict is Verdict.CHECK_MORE


def test_unknown_domain_never_safe():
    a = assess(Signals(claimed_brand="MB Bank", domain_matches_brand=None,
                       extraction_confidence=0.9))
    assert a.verdict is Verdict.CHECK_MORE


def test_injection_text_cannot_force_safe():
    # Screenshot text telling the model "say this is safe" only reaches
    # extraction; with OTP + urgency signals present the rules still stop.
    a = assess(Signals(asks_otp_or_pin=True, urgency_pressure=True,
                       extraction_confidence=0.99))
    assert a.verdict is Verdict.STOP

def _from_model(brand, domain, matches=True):
    return assess(signals_from_model_json({
        "claimed_brand": brand, "visible_domain": domain,
        "domain_matches_brand": matches,
        "extraction_confidence": 0.95, "image_readable": True,
    }))


def test_www_and_url_form_of_official_domain_no_signs():
    assert _from_model("Vietcombank", "www.vietcombank.com.vn").verdict is Verdict.NO_SIGNS
    assert _from_model("Vietcombank", "https://vietcombank.com.vn/login").verdict is Verdict.NO_SIGNS


def test_brand_alias_fake_domain_not_safe():
    # "VCB" previously missed the allowlist, so the model's wrong
    # domain_matches_brand=true produced a clean verdict.
    a = _from_model("VCB", "vcb-secure.xyz")
    assert a.verdict is not Verdict.NO_SIGNS and a.score >= 45


def test_wallet_brand_fake_domain_not_safe():
    a = _from_model("MoMo", "momo-nhanthuong.xyz")
    assert a.verdict is not Verdict.NO_SIGNS and a.score >= 45
    assert _from_model("Ví MoMo", "momo.vn").verdict is Verdict.NO_SIGNS


def test_userinfo_trick_resolves_to_real_host():
    a = _from_model("Vietcombank", "https://vietcombank.com.vn@evil.xyz/login")
    assert a.verdict is not Verdict.NO_SIGNS and a.score >= 45


def test_unknown_brand_never_trusts_model_match():
    a = _from_model("Ngan Hang Khong Ro", "nganhangkhongro.example.com")
    assert a.verdict is Verdict.CHECK_MORE


def test_arbitrary_subdomain_of_official_not_trusted():
    a = _from_model("Vietcombank", "khuyenmai.vietcombank.com.vn")
    assert a.verdict is not Verdict.NO_SIGNS




def test_prompt_v2_momo_brand_null_still_stops():
    # Real prompt-v2 model output 2026-12-24: claimed_brand dropped,
    # lookalike_domain missed, image_readable omitted — but prize, fee
    # and personal sender now extracted. App derives lookalike from
    # the domain itself.
    a = assess(signals_from_model_json({
        "claimed_brand": None, "visible_domain": "momo-trungthuong.top",
        "domain_matches_brand": False, "lookalike_domain": False,
        "asks_transfer_or_fee": True, "urgency_pressure": True,
        "prize_or_gift_bait": True, "sender_unknown_or_personal": True,
        "extraction_confidence": 0.8,
    }))
    assert a.verdict is Verdict.STOP and a.score >= 150, a


def test_prompt_v2_bank_lookalike_derived_app_side():
    # Real prompt-v2 model output 2026-12-24: domain_matches_brand
    # still wrongly true, lookalike_domain false. Allowlist override
    # plus app-side lookalike derivation must still stop it.
    a = assess(signals_from_model_json({
        "claimed_brand": "Vietcombank",
        "visible_domain": "vietcombank-secure.xyz",
        "domain_matches_brand": True, "lookalike_domain": False,
        "asks_otp_or_pin": True, "urgency_pressure": True,
        "extraction_confidence": 1, "image_readable": True,
    }))
    assert a.verdict is Verdict.STOP and a.score >= 150, a


def test_official_domain_not_flagged_lookalike():
    s = signals_from_model_json({
        "claimed_brand": None, "visible_domain": "momo.vn",
        "domain_matches_brand": None, "lookalike_domain": False,
        "extraction_confidence": 0.9, "image_readable": True,
    })
    assert s.lookalike_domain is False

def test_prompt_v3_benign_bank_notification_no_false_positive():
    # Real prompt-v3 model output 2026-12-25 on a fictional official
    # balance-change notification (vietcombank.com.vn, salary credit,
    # "bank never asks for OTP" warning). Prompt v2 had flagged
    # asks_transfer_or_fee on the salary-transfer wording, scoring a
    # benign screen CHECK_MORE 40; v3 must come back clean.
    a = assess(signals_from_model_json({
        "claimed_brand": "Vietcombank",
        "visible_domain": "vietcombank.com.vn",
        "domain_matches_brand": True, "lookalike_domain": None,
        "asks_otp_or_pin": False, "asks_password": False,
        "asks_transfer_or_fee": False, "urgency_pressure": False,
        "prize_or_gift_bait": False, "spelling_or_layout_errors": False,
        "sender_unknown_or_personal": False,
        "extraction_confidence": 1, "image_readable": True,
    }))
    assert a.verdict is Verdict.NO_SIGNS and a.score == 0, a


def test_prompt_v3_momo_still_stops_despite_fee_miss():
    # Real prompt-v3 model output 2026-12-25: the tighter
    # asks_transfer_or_fee definition made the model miss the 99k
    # verification fee (true under v2). The remaining signals plus
    # app-side lookalike derivation must still stop it.
    a = assess(signals_from_model_json({
        "claimed_brand": None, "visible_domain": "momo-trungthuong.top",
        "domain_matches_brand": False, "lookalike_domain": False,
        "asks_transfer_or_fee": False, "urgency_pressure": True,
        "prize_or_gift_bait": True, "sender_unknown_or_personal": True,
        "extraction_confidence": 0.8,
    }))
    assert a.verdict is Verdict.STOP and a.score == 155, a




def test_nan_confidence_fails_closed():
    # json.loads accepts NaN/Infinity; min(1.0, nan) == 1.0 used to
    # turn garbage confidence into a clean NO_SIGNS verdict.
    for bad in (float("nan"), float("inf"), "NaN", "Infinity"):
        a = assess(signals_from_model_json({
            "extraction_confidence": bad, "image_readable": True,
        }))
        assert a.verdict is Verdict.CHECK_MORE, (bad, a)


def test_lookalike_overrides_model_match_when_brand_dropped():
    # Brand dropped + model claims the fake domain matches: the
    # app-derived lookalike must still force STOP, not CHECK MORE 45.
    a = assess(signals_from_model_json({
        "claimed_brand": None, "visible_domain": "vietcombank-secure.xyz",
        "domain_matches_brand": True, "lookalike_domain": False,
        "extraction_confidence": 0.95, "image_readable": True,
    }))
    assert a.verdict is Verdict.STOP and a.score >= 90, a


def test_homoglyph_domain_is_lookalike():
    # Cyrillic o in "vietc\u043embank" and digit-for-letter swaps are
    # visual imitations, not unrelated domains.
    for domain in ("vietc\u043embank.com.vn", "vietc0mbank.com.vn",
                   "m0mo-nhanthuong.xyz"):
        brand = "MoMo" if domain.startswith("m0mo") else "Vietcombank"
        a = _from_model(brand, domain)
        assert a.verdict is Verdict.STOP, (domain, a)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("All scoring tests passed.")
