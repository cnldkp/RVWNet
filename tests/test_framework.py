import unittest

try:
    import torch
except ImportError:
    torch = None
else:
    from rvwnet import CircularConv2d, RVWNet, build_range_features, masked_cross_entropy


@unittest.skipIf(torch is None, "PyTorch is required")
class RangeImageFrameworkTests(unittest.TestCase):
    def test_convolution_wraps_around_azimuth(self):
        conv = CircularConv2d(1, 1)
        with torch.no_grad():
            conv.conv.weight.zero_()
            conv.conv.weight[0, 0, 1, 2] = 1
        image = torch.zeros(1, 1, 1, 2)
        image[0, 0, 0, 0] = 1

        output = conv(image)

        self.assertEqual(output[0, 0, 0, -1].item(), 1.0)

    def test_features_include_geometry_and_zero_invalid_pixels(self):
        ranges = torch.tensor([[[[1.0, 0.0]]]])
        xyz = torch.tensor([[[[1.0, float("nan")]], [[2.0, 3.0]], [[3.0, 4.0]]]])

        features = build_range_features(ranges, xyz, torch.tensor([[[[0.5, 0.7]]]]))

        self.assertEqual(tuple(features.shape), (1, 6, 1, 2))
        self.assertTrue(torch.equal(features[0, :, 0, 1], torch.zeros(6)))
        self.assertTrue(torch.equal(features[0, -1, 0], torch.tensor([1.0, 0.0])))

    def test_model_preserves_range_image_dimensions(self):
        model = RVWNet(in_channels=5, num_classes=4, width=8)
        logits = model(torch.randn(2, 5, 8, 16))

        self.assertEqual(tuple(logits.shape), (2, 4, 8, 16))

    def test_masked_loss_ignores_invalid_pixels_and_empty_masks(self):
        logits = torch.randn(1, 3, 2, 2, requires_grad=True)
        labels = torch.tensor([[[0, 1], [2, 0]]])
        mask = torch.tensor([[[True, False], [True, False]]])
        loss = masked_cross_entropy(logits, labels, mask)
        expected = torch.nn.functional.cross_entropy(logits[:, :, :, :][:, :, :, [0]], labels[:, :, [0]])

        self.assertTrue(torch.allclose(loss, expected))
        empty_loss = masked_cross_entropy(logits, labels, torch.zeros_like(mask))
        self.assertEqual(empty_loss.item(), 0.0)
        empty_loss.backward()


if __name__ == "__main__":
    unittest.main()
