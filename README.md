# DisasterVision AI

Compare satellite imagery before and after a disaster, inspect possible roof damage and export a human-reviewed assessment. This Java 21 implementation of IAMPro P93 runs on a local machine without a cloud account, API keys or a separate Python inference service.

**Research prototype.** The default random forest learns from simulated changes to synthetic roof patches. Its estimates have no established field accuracy. Do not use them for emergency dispatch, safety clearance or resource allocation.

## Run on Windows

Install a full JDK 21 and Git. Check that both `java -version` and `javac -version` report 21. In PowerShell run

~~~powershell
git clone https://github.com/itsroshan09/DisasterVision-AI.git
Set-Location DisasterVision-AI
.\run.cmd
~~~

Open [the workspace](http://127.0.0.1:8080) after the server prints its address. Stop with Ctrl+C. If port 8080 is busy, set `$env:PORT="9090"` before launching and open port 9090.

On Linux or macOS with JDK 21, run `sh run.sh` in the repository. Alternatively, use Docker from the repository root.

~~~sh
docker build -t disastervision .
docker run --rm -p 127.0.0.1:8080:8080 disastervision
~~~

## Try a complete assessment

1. Open the generated Riverside district scene. The client renders two synthetic images and sends them through the same analysis endpoint as uploads.
2. Choose **Compare** and move the slider. Check that roads and intact roofs line up. Inspect the reported pixel offset and residual. A high residual can indicate damage, misalignment or lighting variation.
3. Switch between **Damage** for individual outlines and **Heatmap** for a smoothed view of predicted classes. The heatmap covers detected regions only.
4. Click a candidate or its row number. Remove false detections, draw missing roofs and assign review labels. Review labels stay separate from the original predictions and counts.
5. Save CSV or JSON for all tiles, PNG for the current view, or use Print report for the current tile and filtered rows. Export before refreshing, resetting or starting another assessment. Reviews are held in browser memory.
6. Choose **New assessment** to supply your own tiles. Use PNG or JPEG with matching dimensions, 64–2048 pixels per side. Select up to eight pairs sorted by filename. Verify the pairing list before submitting. Each pair allows 23 MiB of source files. For large scenes, tile externally and maintain a mapping to the source coordinates.

Use north-up images at the same pixel scale and extent. Convert geospatial rasters to matching display tiles first. Coordinates are pixels from the top left of the before image. Georeferencing, perspective correction, cloud masking, raw SAR processing and satellite retrieval are outside this implementation.

## How the analysis works

| Stage | Implementation | Important constraint |
| --- | --- | --- |
| Registration | Search integer translations up to 32 px or 10% of the smaller side. Compare capped RGB differences in a common window. | Keeps the original alignment for low texture or less than 3% improvement. Excludes boxes outside overlap. |
| Localization | Adaptive brightness mask, connected components and size, color and compactness filters. Retains up to 1,000 candidates by area. | Favors bright, compact roofs. Dark structures can be missed and vegetation or vehicles can be included. |
| Classification | 35 bagged randomized decision trees over ten change, brightness and texture features. | The four outputs are no damage, minor damage, major damage and destroyed. Vote count measures tree agreement. |
| Optional radar | Provide two normalized SAR display images already registered to the optical before grid for one tile. | Mean absolute channel change divided by 255 contributes to ranking only. This is a heuristic combination, without learned multimodal fusion. |
| Review | Sort by class index + 0.3 × changed pixel fraction + 0.5 × radar change, with missing radar treated as zero. | A changed pixel has mean absolute RGB difference above 25. This ordering prioritizes inspection only. |

The default training run uses seed 2026 to simulate 2,400 patches, varying brightness and the fraction replaced with darker pixels. This biases the model toward detecting visible surface change. Shadows, snow, floodwater and seasonal variation can trigger false positives. Structural damage hidden by an intact roof may be invisible.

## Train and evaluate with xBD

Obtain authorized xBD data separately. Keep raw data under the ignored `data/` directory. Use disjoint events for training and evaluation to limit leakage. Each split should contain sibling `images/` and `labels/` folders. The importer matches `*_post_disaster.json` with identically named PNGs and corresponding `*_pre_disaster.png` files.

After the first build, stop the server. With Python 3 available for the import step, run these commands in PowerShell.

~~~powershell
python tools/xbd.py data/train data/train.tsv
python tools/xbd.py data/test data/test.tsv
java -Xmx2g -cp out Train train data/train.tsv data/xbd.model
java -Xmx2g -cp out Train eval data/test.tsv data/xbd.model
$env:MODEL="data/xbd.model"
.\run.cmd
~~~

Clear the override with `Remove-Item Env:MODEL` before restarting to return to the synthetic baseline. On Unix use `MODEL=data/xbd.model sh run.sh`.

The importer skips unknown labels and converts pixel polygons to rectangular bounds. The TSV has no header and contains before path, after path, x, y, width, height and zero-based class. Use registered images. Java clips bounds and skips regions smaller than three pixels per side. Training requires at least two usable samples per class and fits at most 6,000 bootstrap samples per tree. Evaluate on independent data before interpreting results. The confusion matrix, per-class F1, accuracy and macro-F1 measure classification on supplied boxes. Evaluate localization separately against annotated footprints before drawing conclusions about the entire pipeline.

## Local API

- `GET /api/health` reports readiness and whether a custom checkpoint was loaded.
- `POST /api/analyze` accepts `application/octet-stream` with five UTF-8 fields separated by four LF characters. Fields are base64 before, base64 after, optional base64 SAR before, optional base64 SAR after and optional rectangles. Keep empty fields. Use `x,y,width,height` separated by semicolons for multiple boxes. Providing boxes replaces automatic detection for that request.
- The response includes image dimensions, post-image sampling offset dx/dy, residual error, model flag, skipped count and regions. A radar value of -1 means absent. Request limit is 32 MiB. Two analyses can run concurrently. Excess concurrent requests return 429.

Example with Python standard library from a directory with two matching files

~~~python
import base64, json, pathlib, urllib.request
def encoded(path):
    return base64.b64encode(pathlib.Path(path).read_bytes())
body = b"\n".join([encoded("before.png"), encoded("after.png"), b"", b"", b""])
request = urllib.request.Request("http://127.0.0.1:8080/api/analyze", data=body,
                                 headers={"Content-Type": "application/octet-stream"})
with urllib.request.urlopen(request) as response:
    print(json.load(response))
~~~

The server serves a vanilla JavaScript canvas client and processes images in memory. Keep the default loopback binding. The service has no authentication or TLS. Avoid exposing it publicly.


## 🎬 Project Demonstration

Explore DisasterVision AI through a conceptual demonstration
and a real application walkthrough.

### 01. Project Overview & Working

An animated demonstration explaining the problem statement,
satellite image comparison, AI-based damage classification,
and human-assisted verification.

https://github.com/user-attachments/assets/dee24e25-b3a1-49fe-abca-aa102cc084c2

---

### 02. Live Application Walkthrough

A real-time demonstration of the application covering:

- Pre-disaster and post-disaster image uploads
- Automatic image alignment
- AI-powered damage classification
- Interactive damage heatmaps
- Manual region selection and verification
- Assessment report generation


---

## 🛰️ Sample Disaster Assessment

| Before Disaster | After Disaster |
|:---:|:---:|
| <img width="1254" height="1254" alt="Florida Gulf Coast Neighborhood Aerial View" src="https://github.com/user-attachments/assets/f2f30020-adb9-4b47-a455-e2e4457ab9b5" /> |
| <img width="1254" height="1254" alt="Tornado damage across suburban homes" src="https://github.com/user-attachments/assets/381af3a5-d92f-495e-a858-7e3a02619ecd" />
|

> Synthetic tornado imagery used for functional demonstration.

### Sample Analysis Results

| Metric | Result |
|---|---:|
| Candidate regions | 36 |
| No damage | 19 |
| Minor damage | 12 |
| Major damage | 2 |
| Destroyed | 3 |
| Decision trees | 35 |

## Verification

With JDK 21 in the repository root run

~~~sh
javac -encoding UTF-8 -d out src/*.java tests/Checks.java
java -cp out Checks
~~~

The checks exercise alignment, low-texture fallback, candidate detection, blank scenes, unchanged and removed roofs, radar change, overlap, malformed input, dimensional limits and checkpoint loading. Generated fixtures are useful for verifying software behavior. They cannot establish accuracy on real disasters.
