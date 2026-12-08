import unittest
import numpy as np
from sklearn.model_selection import GroupKFold
from nalchik_ml.data import FEATURES, audit, build_features
from nalchik_ml.modeling import ranking_metrics
from nalchik_ml.spatial import morans_i, shannon_index


class PipelineTests(unittest.TestCase):
    def test_features_and_target(self):
        row = {'_group': 'fictional_a', '_facade': 'fictional_a|face', 'Сторона': 'face',
               'Ряд_окон': '1', 'Этаж': '1', 'Этажность': '5', 'Бал': '1', 'Ком': '1',
               'ЛК': '0', 'Бок': '1'}
        stair = dict(row, Ряд_окон='2', ЛК='1')
        records = build_features([row, stair])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['y'], 1)
        self.assertEqual(records[0]['relative_floor'], .2)
        self.assertEqual(records[0]['h_position'], 0)
        self.assertEqual(audit([row])['form_records'], 2)
        self.assertNotIn('group', FEATURES)
        self.assertNotIn('y', FEATURES)
        self.assertNotIn('Бок', FEATURES)

    def test_group_disjointness(self):
        groups = np.repeat(np.arange(5), 3)
        seen = []
        for train, test in GroupKFold(5).split(np.zeros((15, 1)), groups=groups):
            self.assertFalse(set(groups[train]) & set(groups[test]))
            seen.extend(test.tolist())
        self.assertEqual(sorted(seen), list(range(15)))

    def test_ranking_metrics(self):
        result = ranking_metrics([1, 0, 1, 0, 0], [.9, .8, .7, .2, .1], .2)
        self.assertEqual(result, {'precision': 1.0, 'recall': .5, 'lift': 2.5})

    def test_morans_i(self):
        cells = [('a', i, 1) for i in range(4)]
        self.assertAlmostEqual(morans_i(cells, [0, 0, 1, 1]), 1/3)
        self.assertAlmostEqual(morans_i(cells, [0, 1, 0, 1]), -1)
        self.assertTrue(np.isnan(morans_i(cells, [1, 1, 1, 1])))
        with self.assertRaises(ValueError):
            morans_i([cells[0], cells[0]], [0, 1])
        self.assertAlmostEqual(shannon_index([1, 1, 1, 1]), np.log(4))


if __name__ == '__main__':
    unittest.main()
