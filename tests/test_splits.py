import unittest

from utils.data_loaders import stratified_split_indices


class TestStratifiedSplit(unittest.TestCase):
    def test_800_split_is_400_400_and_stratified(self):
        file_list = []
        cats = [str(i) for i in range(8)]
        for c in cats:
            for j in range(100):
                file_list.append({'taxonomy_id': c, 'model_id': f'{c}_{j}'})
        val, test = stratified_split_indices(file_list, 0.5, seed=0)
        self.assertEqual(len(val), 400)
        self.assertEqual(len(test), 400)
        self.assertEqual(set(val) & set(test), set())
        for c in cats:
            n_val = sum(1 for i in val if file_list[i]['taxonomy_id'] == c)
            n_test = sum(1 for i in test if file_list[i]['taxonomy_id'] == c)
            self.assertEqual((n_val, n_test), (50, 50))

    def test_deterministic(self):
        file_list = [{'taxonomy_id': str(i % 4), 'model_id': str(i)} for i in range(40)]
        a = stratified_split_indices(file_list, 0.5, seed=3)
        b = stratified_split_indices(file_list, 0.5, seed=3)
        self.assertEqual(a, b)

    def test_ratio_one_has_no_test(self):
        file_list = [{'taxonomy_id': str(i % 2), 'model_id': str(i)} for i in range(20)]
        val, test = stratified_split_indices(file_list, 1.0, seed=0)
        self.assertEqual(len(val), 20)
        self.assertEqual(len(test), 0)


if __name__ == '__main__':
    unittest.main()
