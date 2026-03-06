import unittest
from unittest.mock import patch, MagicMock
import sys
import os

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from detectors.resemble_detect import ResembleDetector

class TestResembleDetector(unittest.TestCase):
    def setUp(self):
        self.config = {
            "enabled": True,
            "api_key": "test_key",
            "model_types": ["audio"],
            "callback_url": ""
        }
        self.detector = ResembleDetector(self.config)

    @patch('requests.post')
    def test_analyze_success(self, mock_post):
        # Mock successful response
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "results": [
                {"model_type": "audio", "score": 0.2} # 0.2 synthetic likelihood
            ]
        }
        mock_post.return_value = mock_response

        score = self.detector.analyze("https://example.com/audio.wav")
        self.assertEqual(score, 0.8) # 1.0 - 0.2 = 0.8 Real

    @patch('requests.post')
    def test_analyze_failure(self, mock_post):
        # Mock API error
        mock_post.side_effect = Exception("API Down")
        
        score = self.detector.analyze("https://example.com/audio.wav")
        self.assertEqual(score, 0.5) # Default score on failure

    def test_disabled_detector(self):
        self.detector.enabled = False
        score = self.detector.analyze("https://example.com/audio.wav")
        self.assertEqual(score, 0.5)

if __name__ == '__main__':
    unittest.main()
