from src.normalizers import amount, dates_in, spoken_phone


def test_dates_and_numbers():
    assert dates_in("vendredi, le 20 novembre ou قبل 2 أيام", "2026-12-05") == [
        "2026-12-04", "2026-11-20", "2026-12-03"
    ]
    assert dates_in("samedi", "2026-12-05") == ["2026-11-28"]
    assert amount("1.500") == 1500
    assert amount("250,50") == 250.50
    assert amount("alf w khamsmya") == 1500
    assert amount("سبع آلاف و ميتين") == 7200
    assert amount("سبع آلاف و تلتمية و خمسين") == 7350
    assert dates_in("كانت نهار 4 مارس", "2026-12-05") == ["2026-03-04"]
    assert spoken_phone("sifr setta jouj reb3a tlata tmenya tes3a seb3a khamsa wa7d") == "0624389751"
