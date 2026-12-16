# Offline viewer

Download [ultrasound_needle_tracking.html](ultrasound_needle_tracking.html) or open it from a clone in recent desktop Chrome or Edge. GitHub's source preview cannot run the app. The single HTML embeds the model and runtime. Drop a ZIP from [examples](../02_data/examples) and wait for the video and CSV links. Processing stays in the browser.

The first nine saved frames supply context. The circle marks the prediction and the cross marks ground truth when available. X and Y report the prediction. The view score refers to the predicted class and the location score to the selected heatmap. The HTML assumes the team's spacing, image dimensions and filename convention. offsets.json stores crop translations used for annotation overlays.

## Optional developer build

From the repository root with Python 3.11, PyTorch 2.6 or later, ONNX, Node.js 22+ and Chrome installed, run the following. Skip the Python line to use the included ONNX file. Export overwrites model.onnx and settings.json. The build overwrites the HTML.

```sh
python 06_local_html/source/export.py
cd 06_local_html/source
npm ci
node build.cjs
node test.cjs
```

The test uses Playwright with installed Chrome in offline mode. Dependencies are pinned by package-lock.json. The browser bundle includes ONNX Runtime Web, fflate and Mediabunny.
