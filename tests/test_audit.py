import unittest
from src.audit import read_manifest, duplicate_audit, pixel_digest


class AuditTests(unittest.TestCase):
    def test_prompt_groups_do_not_mix(self):
        rows = read_manifest('model,steps,prompt_id,seed,filename\na,4,p,0,a.png\na,4,p,1,b.png\na,4,q,0,c.png\n')
        result = duplicate_audit(rows, {'a.png': 'same', 'b.png': 'same', 'c.png': 'same'})
        self.assertEqual(result[0]['duplicate_fraction'], .5)
        self.assertFalse(result[1]['comparable'])

    def test_duplicate_seed_rejected(self):
        with self.assertRaises(ValueError):
            read_manifest('model,steps,prompt_id,seed,filename\na,4,p,0,a.png\na,4,p,0,b.png\n')

    def test_missing_image_rejected(self):
        rows = read_manifest('model,steps,prompt_id,seed,filename\na,4,p,0,a.png\n')
        with self.assertRaises(ValueError):
            duplicate_audit(rows, {})

    def test_dimensions_are_part_of_digest(self):
        self.assertNotEqual(pixel_digest(1, 2, b'123456'), pixel_digest(2, 1, b'123456'))


if __name__ == '__main__':
    unittest.main()
