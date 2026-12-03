from calendar_data import calendar_for_day


def test_calendar_derives_day_year_and_season_from_one_based_day():
    assert calendar_for_day(1) == {
        "currentYear": 1,
        "dayOfYear": 1,
        "currentSeason": "spring",
    }
    assert calendar_for_day(90)["currentSeason"] == "spring"
    assert calendar_for_day(91)["currentSeason"] == "summer"
    assert calendar_for_day(180)["currentSeason"] == "summer"
    assert calendar_for_day(181)["currentSeason"] == "fall"
    assert calendar_for_day(270)["currentSeason"] == "fall"
    assert calendar_for_day(271)["currentSeason"] == "winter"
    assert calendar_for_day(360)["currentSeason"] == "winter"
    assert calendar_for_day(361) == {
        "currentYear": 2,
        "dayOfYear": 1,
        "currentSeason": "spring",
    }
