# Contributing

Bug reports, gesture tuning notes and new course ideas are welcome.

1. Use Python 3.11 or 3.12 and `pip install -r requirements.txt`.
2. Run the tests (plain assert scripts, no webcam needed): `python test_drone.py`, `test_hands.py`, `test_rosio.py`, `test_game.py`, `test_courses.py`, `test_city.py`, `test_delivery.py`, `test_editor.py`.
3. New logic gets a test, including negative cases: gesture misfires are the main risk.
4. Say in your pull request what you could not test without a real hand or webcam.
