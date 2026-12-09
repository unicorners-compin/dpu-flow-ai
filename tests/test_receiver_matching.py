import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from receiver_detector import matched_confidences


class MatchingTests(unittest.TestCase):
    def test_wrong_class_and_location_are_not_target_confidence(self):
        targets = [[1, 0, 0, 10, 10]]
        predictions = [dict(class_=0, confidence=.99, xyxy=[0,0,10,10]),
                       dict(class_=1, confidence=.98, xyxy=[20,20,30,30])]
        predictions = [dict(**{'class':p['class_']}, confidence=p['confidence'], xyxy=p['xyxy']) for p in predictions]
        result = matched_confidences(predictions, targets)
        self.assertEqual(result['target_confidences'], [0.])
        self.assertEqual(result['max_unmatched_confidence'], .99)

    def test_one_detection_cannot_match_two_targets(self):
        p = [{'class':1, 'confidence':.8, 'xyxy':[0,0,10,10]}]
        result = matched_confidences(p, [[1,0,0,10,10], [1,1,1,11,11]])
        self.assertEqual(result['target_confidences'], [.8, 0.])


if __name__ == '__main__':
    unittest.main()
