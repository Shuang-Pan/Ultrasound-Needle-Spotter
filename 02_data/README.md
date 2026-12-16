# Dataset and access

The [four example archives](examples/) are from held-out prefix `lhs036`. Keep the filenames intact. Each view has its own original and crop 0. Drag one ZIP at a time into the offline HTML.

## Full training data

The three Google Drive folders together hold about 14 GB of simulation data. The links require permission from the dataset owner. If access is restricted, request viewer access using the Google account you use in Colab. No Drive access is needed for the included examples or analysis.

| Drive source | ZIPs used | Image size |
|---|---:|---|
| [data](https://drive.google.com/drive/folders/1rx3W214-rvdWmGLy2umDl7gs56Dih3hU) | 194 | 750 × 562 |
| [cropped_data_transverse](https://drive.google.com/drive/folders/1AkcX1kK0C6T7HzcsdWqSAJ6_x5iaPusO) | 970 | 512 × 384 |
| [cropped_data_inplane](https://drive.google.com/drive/folders/1Mvgzs7VtgEcUg4P0NGlYc58c2ZoRsa14) | 970 | 512 × 384 |

[manifest.csv](manifest.csv) records archive names, MD5 checksums and assignments. For a private copy, preserve names and use one folder per row. Set the three folder IDs in the notebook. The original folder is required for all 97 prefixes in both views, even for crop verification. The examples alone cannot train the model.

## Reading annotations

Each ZIP contains grayscale PNGs and `needle_position.csv`. Join the PNG stem to `key`. Use `frame` for simulation step and `sim_time_s` for time. Transverse targets use `centre_px_col` and `centre_px_row`. In-plane (longitudinal) targets use the corresponding tip columns. Coordinates start at the top-left corner of the top-left pixel. Columns increase rightward and rows downward. Raw spacing is 18.75 pixels/mm.

The suffix `_0` through `_9` identifies a fixed crop for the sequence. Cropping shifts image coordinates while preserving physical spacing. The notebook verifies pixel alignment against the parent and recovers translations for unchanged labels by matching images. A target is in frame when both coordinates fall in [0, width) and [0, height), respectively. A sequence can contain both eligible and excluded targets.

For an image of width W, the lateral coordinate in the results is (column − W/2) / 18.75 mm. Depth is row / 18.75 mm. These axes move with the crop. The CSV's physical probe coordinates refer to the original geometry.
