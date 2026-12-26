import unittest
from backend_utils.env_config import env_choice, env_float

class TypedConfigTests(unittest.TestCase):
    def test_float_finite_and_bounds(self):
        self.assertEqual(env_float({"RATE": "0.25"}, "RATE", minimum=0, maximum=1), .25)
        self.assertEqual(env_float({}, "RATE", minimum=0, maximum=1, default=.5), .5)
        for raw in ("nan", "inf", "2", "private token"):
            with self.subTest(raw=raw), self.assertRaises(ValueError) as caught:
                env_float({"RATE": raw}, "RATE", minimum=0, maximum=1)
            self.assertNotIn(raw, str(caught.exception))

    def test_exact_choices_and_defaults(self):
        self.assertEqual(env_choice({"MODE": "prod"}, "MODE", choices=("dev", "prod")), "prod")
        self.assertEqual(env_choice({}, "MODE", choices=("dev", "prod"), default="dev"), "dev")
        with self.assertRaises(ValueError):
            env_choice({"MODE": "PROD"}, "MODE", choices=("dev", "prod"))
