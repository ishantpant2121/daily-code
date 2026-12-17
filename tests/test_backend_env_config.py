import unittest
from backend_utils.env_config import env_bool, env_int
class ConfigTests(unittest.TestCase):
    def test_bool(self):
        self.assertTrue(env_bool({"FLAG":" YES "},"FLAG"))
        self.assertFalse(env_bool({},"FLAG",default=False))
        with self.assertRaises(ValueError): env_bool({"FLAG":"perhaps"},"FLAG")
    def test_integer(self):
        self.assertEqual(env_int({"PORT":"8080"},"PORT",minimum=1,maximum=65535),8080)
        self.assertEqual(env_int({},"PORT",minimum=1,maximum=65535,default=80),80)
        for x in ["65536","not-an-int"]:
            with self.assertRaises(ValueError): env_int({"PORT":x},"PORT",minimum=1,maximum=65535)
    def test_secret_not_in_error(self):
        with self.assertRaisesRegex(ValueError,"KEY must be an integer"):
            env_int({"KEY":"secret"},"KEY",minimum=1,maximum=2)
