# Final inference weights

* [model.pt](model.pt) is the PyTorch checkpoint exported after validation selection and temperature fitting. It includes the split, geometry and state dictionary. Load this file in the notebook's evaluation mode.
* [model.onnx](model.onnx) is the browser export with input shape (1, 10, 192, 256). It takes consecutive normalized grayscale frames in chronological order. The motion transform is folded into the exported model. Applying differences again would change the input.
* [settings.json](settings.json) stores the epoch and spatial temperature for the browser.

The network outputs two location maps and two view logits. Index 0 is transverse and index 1 is longitudinal. The predicted view selects a map. A softmax-weighted centroid over the peak's 3 × 3 neighborhood gives the position. The location score sums temperature-scaled heatmap probability within 1 mm of that position. It does not guarantee correctness.

For a newly trained model, replace model.pt in a separate checkout and follow the [browser rebuild instructions](../06_local_html/README.md).
