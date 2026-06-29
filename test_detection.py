"""
Unit tests for the AI Image Forensics Agent scoring engine.
Tests scenarios: real camera photo, screenshot, AI-generated image,
edited image, uncertain images, and visual pattern recognition checks.
"""

import os
import tempfile
import unittest

import numpy as np
from PIL import Image
from app import (
    compute_score,
    check_frequency_domain, check_noise_pattern,
    check_color_uniformity, check_edge_coherence,
    check_texture_uniformity, check_gradient_distribution,
    check_jpeg_artifacts, check_spectral_regularity,
    check_saturation_distribution,
    check_error_level_analysis, check_noise_inconsistency,
    check_double_compression, check_editing_software,
)


def assert_probabilities_sum_100(test_case, result):
    """Helper: verify all probabilities sum to 100."""
    total = (result["ai_probability"] + result["real_probability"] +
             result["screenshot_probability"] + result["edited_probability"])
    test_case.assertEqual(total, 100, f"Probabilities sum to {total}, expected 100")


class TestCameraImage(unittest.TestCase):
    """A real camera photo should be classified as 'Real Photograph'."""

    def setUp(self):
        self.tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img = Image.new("RGB", (4032, 3024))
        img.save(self.tmpfile.name)
        img.close()
        self.tmpfile.close()

        self.exif = {
            "Make": "Apple",
            "Model": "iPhone 14 Pro",
            "Software": "16.1",
            "DateTimeOriginal": "2024:06:15 14:30:00",
            "ExposureTime": "1/120",
            "FNumber": "1.78",
            "ISOSpeedRatings": "64",
            "FocalLength": "6.86",
            "Flash": "16",
            "WhiteBalance": "0",
            "GPSInfo": "37.7749,-122.4194",
        }

    def tearDown(self):
        os.unlink(self.tmpfile.name)

    def test_classified_as_real(self):
        result = compute_score(self.tmpfile.name, 4032, 3024, self.exif)
        self.assertEqual(result["classification"], "Real Photograph")
        self.assertGreater(result["real_probability"], result["ai_probability"])
        assert_probabilities_sum_100(self, result)

    def test_no_ai_indicators(self):
        result = compute_score(self.tmpfile.name, 4032, 3024, self.exif)
        self.assertEqual(result["ai_indicator_count"], 0)

    def test_has_reasoning(self):
        result = compute_score(self.tmpfile.name, 4032, 3024, self.exif)
        self.assertGreaterEqual(len(result["reasoning"]), 1)


class TestScreenshot(unittest.TestCase):
    """A desktop/mobile screenshot should be classified as 'Screenshot'."""

    def setUp(self):
        self.tmpfile = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img = Image.new("RGB", (1920, 1080))
        img.save(self.tmpfile.name)
        img.close()
        self.tmpfile.close()

    def tearDown(self):
        os.unlink(self.tmpfile.name)

    def test_screenshot_by_software_tag(self):
        exif = {"Software": "Snipping Tool"}
        result = compute_score(self.tmpfile.name, 1920, 1080, exif)
        self.assertEqual(result["classification"], "Screenshot")
        self.assertGreater(result["screenshot_probability"], 50)
        assert_probabilities_sum_100(self, result)

    def test_screenshot_by_resolution(self):
        result = compute_score(self.tmpfile.name, 1920, 1080, {})
        self.assertNotEqual(result["classification"], "AI-Generated")

    def test_macos_screenshot(self):
        exif = {"Software": "macOS screencapture"}
        result = compute_score(self.tmpfile.name, 2880, 1800, exif)
        self.assertEqual(result["classification"], "Screenshot")

    def test_android_screenshot(self):
        exif = {"Software": "Android Screenshot"}
        result = compute_score(self.tmpfile.name, 1080, 2400, exif)
        self.assertEqual(result["classification"], "Screenshot")


class TestAIGeneratedImage(unittest.TestCase):
    """An AI-generated image should be classified as 'AI-Generated'."""

    def setUp(self):
        self.tmpfile = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img = Image.new("RGB", (1024, 1024))
        img.save(self.tmpfile.name)
        img.close()
        self.tmpfile.close()

    def tearDown(self):
        os.unlink(self.tmpfile.name)

    def test_stable_diffusion(self):
        exif = {"Software": "Stable Diffusion WebUI"}
        result = compute_score(self.tmpfile.name, 1024, 1024, exif)
        self.assertEqual(result["classification"], "AI-Generated")
        self.assertGreater(result["ai_probability"], 50)
        assert_probabilities_sum_100(self, result)

    def test_midjourney(self):
        exif = {"Software": "Midjourney v6"}
        result = compute_score(self.tmpfile.name, 1024, 1024, exif)
        self.assertEqual(result["classification"], "AI-Generated")

    def test_dalle(self):
        exif = {"Software": "DALL-E 3"}
        result = compute_score(self.tmpfile.name, 1024, 1024, exif)
        self.assertEqual(result["classification"], "AI-Generated")

    def test_needs_multiple_indicators(self):
        """An AI resolution alone (no software tag) should NOT trigger AI label."""
        result = compute_score(self.tmpfile.name, 1024, 1024, {})
        self.assertNotEqual(result["classification"], "AI-Generated")


class TestEditedImage(unittest.TestCase):
    """An edited image should show editing indicators."""

    def setUp(self):
        self.tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img = Image.new("RGB", (800, 600))
        img.save(self.tmpfile.name)
        img.close()
        self.tmpfile.close()

    def tearDown(self):
        os.unlink(self.tmpfile.name)

    def test_editing_software_detected(self):
        exif = {"Software": "Adobe Photoshop CC 2024"}
        result = compute_score(self.tmpfile.name, 800, 600, exif)
        self.assertGreater(result["edited_probability"], 0)
        assert_probabilities_sum_100(self, result)

    def test_editing_software_check(self):
        exif = {"Software": "Adobe Photoshop CC 2024"}
        weight, note, is_edit = check_editing_software(exif)
        self.assertGreater(weight, 0)
        self.assertTrue(is_edit)

    def test_non_editing_software(self):
        exif = {"Software": "16.1"}
        weight, note, is_edit = check_editing_software(exif)
        self.assertEqual(weight, 0)
        self.assertFalse(is_edit)

    def test_noise_inconsistency_on_spliced_image(self):
        """An image with different noise levels in different regions."""
        arr = np.zeros((256, 256), dtype=np.uint8)
        # Left half: low noise
        arr[:, :128] = np.clip(128 + np.random.normal(0, 2, (256, 128)), 0, 255).astype(np.uint8)
        # Right half: high noise
        arr[:, 128:] = np.clip(128 + np.random.normal(0, 20, (256, 128)), 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "L").convert("RGB")
        weight, note, is_edit = check_noise_inconsistency(img)
        # Should detect noise mismatch
        self.assertGreater(weight, 0, f"Expected noise mismatch: {note}")


class TestUncertainImage(unittest.TestCase):
    """An image with no metadata and non-AI resolution should not be AI."""

    def setUp(self):
        self.tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img = Image.new("RGB", (800, 600))
        img.save(self.tmpfile.name)
        img.close()
        self.tmpfile.close()

    def tearDown(self):
        os.unlink(self.tmpfile.name)

    def test_no_metadata_not_ai(self):
        result = compute_score(self.tmpfile.name, 800, 600, {})
        self.assertNotEqual(result["classification"], "AI-Generated")
        assert_probabilities_sum_100(self, result)

    def test_web_downloaded_image(self):
        exif = {"Software": "Adobe Photoshop CC 2024"}
        result = compute_score(self.tmpfile.name, 800, 600, exif)
        self.assertNotEqual(result["classification"], "AI-Generated")


class TestVisualPatternRecognition(unittest.TestCase):
    """Test the visual pattern recognition checks."""

    def test_frequency_smooth_image(self):
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        weight, note, is_ai = check_frequency_domain(img)
        self.assertGreater(weight, 0, f"Expected positive weight for smooth image: {note}")
        self.assertTrue(is_ai)

    def test_frequency_noisy_image(self):
        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        weight, note, is_ai = check_frequency_domain(img)
        self.assertLessEqual(weight, 0, f"Expected non-positive: {note}")

    def test_noise_smooth_image(self):
        img = Image.new("RGB", (256, 256), color=(100, 150, 200))
        weight, note, _ = check_noise_pattern(img)
        self.assertGreaterEqual(weight, 0, f"Expected non-negative: {note}")

    def test_noise_random_image(self):
        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        weight, note, _ = check_noise_pattern(img)
        self.assertLessEqual(weight, 0, f"Expected non-positive: {note}")

    def test_color_uniform_image(self):
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        weight, note, is_ai = check_color_uniformity(img)
        self.assertGreater(weight, 0, f"Expected positive weight: {note}")

    def test_color_varied_image(self):
        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        weight, note, _ = check_color_uniformity(img)
        self.assertLessEqual(weight, 0, f"Expected non-positive: {note}")

    def test_edge_smooth_image(self):
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        weight, note, _ = check_edge_coherence(img)
        self.assertGreaterEqual(weight, 0, f"Expected non-negative: {note}")

    def test_edge_detailed_image(self):
        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        weight, note, _ = check_edge_coherence(img)
        self.assertLessEqual(weight, 0, f"Expected non-positive: {note}")

    def test_texture_uniform_image(self):
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        weight, note, _ = check_texture_uniformity(img)
        self.assertGreaterEqual(weight, 0, f"Expected non-negative: {note}")

    def test_texture_varied_image(self):
        arr = np.zeros((256, 256), dtype=np.uint8)
        arr[:128, :128] = 128
        arr[:128, 128:] = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        arr[128:, :128] = np.tile(np.linspace(0, 255, 128, dtype=np.uint8), (128, 1))
        checker = np.indices((128, 128)).sum(axis=0) % 2
        arr[128:, 128:] = (checker * 255).astype(np.uint8)
        img = Image.fromarray(arr, "L").convert("RGB")
        weight, note, _ = check_texture_uniformity(img)
        self.assertLessEqual(weight, 0, f"Expected non-positive: {note}")

    def test_gradient_smooth_image(self):
        arr = np.zeros((256, 256), dtype=np.uint8)
        for i in range(256):
            arr[i, :] = i
        img = Image.fromarray(arr, "L").convert("RGB")
        weight, note, is_ai = check_gradient_distribution(img)
        self.assertGreaterEqual(weight, 0, f"Expected non-negative: {note}")

    def test_gradient_noisy_image(self):
        arr = np.ones((256, 256), dtype=np.uint8) * 128
        arr[50:200, 80:180] = 30
        arr[100:150, 20:240] = 220
        noise = np.random.normal(0, 8, arr.shape).astype(np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "L").convert("RGB")
        weight, note, _ = check_gradient_distribution(img)
        self.assertLessEqual(weight, 0, f"Expected non-positive: {note}")

    def test_jpeg_artifact_png(self):
        tmpfile = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        img.save(tmpfile.name)
        tmpfile.close()
        try:
            weight, note, _ = check_jpeg_artifacts(img, tmpfile.name)
            self.assertGreater(weight, 0, f"Expected positive for PNG: {note}")
        finally:
            img.close()
            os.unlink(tmpfile.name)

    def test_saturation_uniform(self):
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        weight, note, _ = check_saturation_distribution(img)
        self.assertGreaterEqual(weight, 0, f"Expected non-negative: {note}")

    def test_saturation_varied(self):
        arr = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        img = Image.fromarray(arr, "RGB")
        weight, note, _ = check_saturation_distribution(img)
        self.assertLessEqual(weight, 0, f"Expected non-positive: {note}")


class TestOutputFormat(unittest.TestCase):
    """Verify the output format matches the forensic agent spec."""

    def test_all_fields_present(self):
        tmpfile = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        img.save(tmpfile.name)
        tmpfile.close()
        try:
            result = compute_score(tmpfile.name, 256, 256, {}, image=img)
            required_fields = [
                "classification", "confidence_score",
                "ai_probability", "real_probability",
                "screenshot_probability", "edited_probability",
                "reasoning", "details", "width", "height",
            ]
            for field in required_fields:
                self.assertIn(field, result, f"Missing field: {field}")
        finally:
            img.close()
            os.unlink(tmpfile.name)

    def test_probabilities_sum_to_100(self):
        tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img = Image.new("RGB", (800, 600))
        img.save(tmpfile.name)
        tmpfile.close()
        try:
            result = compute_score(tmpfile.name, 800, 600, {}, image=img)
            assert_probabilities_sum_100(self, result)
        finally:
            img.close()
            os.unlink(tmpfile.name)

    def test_classification_is_valid(self):
        tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img = Image.new("RGB", (800, 600))
        img.save(tmpfile.name)
        tmpfile.close()
        try:
            result = compute_score(tmpfile.name, 800, 600, {}, image=img)
            valid = {"AI-Generated", "Real Photograph", "Screenshot", "Edited"}
            self.assertIn(result["classification"], valid)
        finally:
            img.close()
            os.unlink(tmpfile.name)

    def test_reasoning_is_list(self):
        tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img = Image.new("RGB", (800, 600))
        img.save(tmpfile.name)
        tmpfile.close()
        try:
            result = compute_score(tmpfile.name, 800, 600, {}, image=img)
            self.assertIsInstance(result["reasoning"], list)
            self.assertGreaterEqual(len(result["reasoning"]), 1)
        finally:
            img.close()
            os.unlink(tmpfile.name)

    def test_visual_checks_increase_detail_count(self):
        tmpfile = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        img.save(tmpfile.name)
        tmpfile.close()
        try:
            # With image: metadata(8) + visual(9) + editing(3) = 20 checks
            result = compute_score(tmpfile.name, 256, 256, {}, image=img)
            self.assertGreaterEqual(len(result["details"]), 19)
        finally:
            img.close()
            os.unlink(tmpfile.name)


class TestRealisticScenarios(unittest.TestCase):
    """Test with more realistic synthetic images."""

    def test_ai_smooth_image_with_tag(self):
        arr = np.zeros((1024, 1024, 3), dtype=np.uint8)
        for i in range(1024):
            arr[i, :, 0] = int(80 + 120 * (i / 1024))
            arr[i, :, 1] = int(60 + 100 * (i / 1024))
            arr[i, :, 2] = int(100 + 80 * (i / 1024))
        y, x = np.ogrid[:1024, :1024]
        circle = ((y - 500) ** 2 + (x - 500) ** 2) < 200 ** 2
        arr[circle] = [200, 120, 100]
        img = Image.fromarray(arr, "RGB")
        tmpfile = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img.save(tmpfile.name)
        tmpfile.close()

        try:
            exif = {"Software": "Stable Diffusion WebUI"}
            result = compute_score(tmpfile.name, 1024, 1024, exif, image=img)
            self.assertEqual(result["classification"], "AI-Generated")
            self.assertGreater(result["ai_probability"], 50)
            assert_probabilities_sum_100(self, result)
        finally:
            img.close()
            os.unlink(tmpfile.name)

    def test_noisy_photo_not_ai(self):
        np.random.seed(42)
        arr = np.zeros((800, 600, 3), dtype=np.uint8)
        arr[:300, :, :] = [135, 180, 235]
        arr[300:, :, :] = [34, 100, 34]
        arr[200:500, 100:200] = [80, 50, 30]
        arr[250:450, 300:500] = [200, 180, 160]
        noise = np.random.normal(0, 12, arr.shape).astype(np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "RGB")
        tmpfile = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img.save(tmpfile.name, quality=85)
        tmpfile.close()

        try:
            result = compute_score(tmpfile.name, 800, 600, {}, image=img)
            self.assertNotEqual(result["classification"], "AI-Generated")
            assert_probabilities_sum_100(self, result)
        finally:
            img.close()
            os.unlink(tmpfile.name)


if __name__ == "__main__":
    unittest.main()
