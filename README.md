# DisasterVision AI

**Compare satellite images, inspect suspected roof damage and export a reviewed assessment.**

![Java 21](https://img.shields.io/badge/Java-21-ED8B00)
![JavaScript](https://img.shields.io/badge/JavaScript-Canvas-245B8A)
![Random forest](https://img.shields.io/badge/ML-Random%20Forest-136F63)
![Docker](https://img.shields.io/badge/Docker-optional-2496ED)
![Research prototype](https://img.shields.io/badge/Status-Research%20prototype-67469B)

DisasterVision AI grew out of project P93 in the IEEE Computer Society Bangalore Chapter’s IAMPro 2026 program. This Java 21 implementation runs locally. You can try the built-in scene without a cloud account, API key, Python service or external dataset.

[Demo](#project-demonstration) · [Sample results](#sample-analysis-results) · [Architecture](#system-architecture) · [Setup](#installation-and-setup) · [API](#api-documentation) · [Testing](#testing)

> [!IMPORTANT]
> The default model trains on synthetic roof patches. Its field accuracy is unknown. Do not use its predictions for emergency dispatch, safety clearance or resource allocation.

## Project demonstration

### Animated demo

Watch the white roof just below the bend in the road. The animation follows it through a simulated tornado, an automatic assessment and a second look by a reviewer. The numbers come from running the image pair below through the Java application.

https://github.com/user-attachments/assets/dee24e25-b3a1-49fe-abca-aa102cc084c2

### Live application walkthrough

<!-- Paste the GitHub attachment URL for the screen recording here on its own line. -->

After [starting the application](#installation-and-setup), open [the local workspace](http://127.0.0.1:8080). The default Riverside scene uses the same analysis endpoint as uploaded images. To reproduce the video, use the two images below instead.

1. Select **New assessment** and upload the before and after images in their respective fields.
2. Choose **Analyze imagery**, then drag the **Compare** slider. Check that roads and intact roofs line up.
3. Switch between **Damage** for individual outlines and **Heatmap** for a smoothed view of the classified regions.
4. Select a row in the **Review queue** to locate its region. Remove false detections or use **Draw region** to outline a missed roof.
5. Assign a review label. The application preserves the original prediction alongside the reviewer’s judgment.
6. Export **CSV** or **JSON** for the batch, download an **Image** of the current view, or use **Print report** for the current tile and filtered rows.

> Export your work before refreshing or opening another assessment. Reviews live in browser memory. Resetting a tile discards its edits.

## Sample disaster assessment

Both images show the same simulated neighborhood at 1,254 × 1,254 pixels. Open either image to save it at full resolution.

| Before the tornado | After the tornado |
| :---: | :---: |
| [![Intact roofs around a curved intersection](https://github.com/user-attachments/assets/f2f30020-adb9-4b47-a455-e2e4457ab9b5)](https://github.com/user-attachments/assets/f2f30020-adb9-4b47-a455-e2e4457ab9b5) | [![Debris and partially exposed roofs around the same intersection](https://github.com/user-attachments/assets/381af3a5-d92f-495e-a858-7e3a02619ecd)](https://github.com/user-attachments/assets/381af3a5-d92f-495e-a858-7e3a02619ecd) |

### Sample analysis results

The default model classified **36 candidate regions**. A region can cover part of a roof or an unrelated object. Multiple regions can belong to the same building.

| Predicted class | Regions | Share |
| --- | ---: | ---: |
| 🟢 No damage | 19 | 52.8% |
| 🟡 Minor damage | 12 | 33.3% |
| 🟠 Major damage | 2 | 5.6% |
| 🔴 Destroyed | 3 | 8.3% |
| **Total** | **36** | **100%** |

**What the automatic pass missed.** The white roof near the bend had disappeared, but the detector drew no box around it. A reviewer selected the rectangle at `x=665, y=483` with a width of 114 pixels and a height of 104 pixels. In that separate assessment, **88.66% of pixels changed** and **31 of 35 trees** voted for *Destroyed*.

The table excludes this manual region. The pixel percentage measures visible change inside the box. Tree votes measure agreement among classifiers. Neither establishes the probability of structural damage.

## Problem statement

A reviewer comparing large image pairs has to find changed areas, distinguish possible damage from changes in lighting or vegetation, and record what still needs verification. DisasterVision AI gives the reviewer a starting list of regions and keeps the original imagery available for checking missed detections.

## Key features

- **Batch analysis** processes up to eight optical image pairs in filename order.
- **Image alignment** estimates horizontal and vertical shifts and reports the residual difference.
- **Damage visualization** combines a comparison slider, class filters, outlines and a heatmap.
- **Manual review** supports additional regions, false detection removal and independent labels.
- **Optional radar evidence** helps order the review queue for a single optical pair.
- **Offline training** supports local xBD annotations, reusable checkpoints and evaluation by class.

## System architecture

```mermaid
flowchart TD
    A["Browser · JavaScript and Canvas"] -->|Image pair| B["Java HTTP server"]
    B --> C["Validate and align images"]
    C --> D{"Regions supplied?"}
    D -->|No| E["Find candidate roofs"]
    D -->|Yes| F["Check manual bounds"]
    E --> G["Extract ten optical features"]
    F --> G
    G --> H["Random forest · 35 trees"]
    H --> I["Rank regions for review"]
    J["Optional aligned SAR pair"] --> I
    I -->|JSON| K["Browser · inspect and label"]
    K --> L["CSV, JSON, PNG or print"]
```

The server processes uploads in memory. The browser handles visualization, review labels and exports. Python is only needed to convert xBD annotations for offline training.

## AI and ML pipeline

| Stage | Implementation | Important constraint |
| --- | --- | --- |
| Registration | Search integer translations up to 32 px or 10% of the smaller side. Compare capped RGB differences in a common window. | Keeps the original alignment for low texture or less than 3% improvement. Excludes boxes outside overlap. |
| Localization | Adaptive brightness mask, connected components and size, color and compactness filters. Retains up to 1,000 candidates by area. | Favors bright, compact roofs. Dark structures can be missed and vegetation or vehicles can be included. |
| Classification | 35 bagged randomized decision trees over ten change, brightness and texture features. | The four outputs are no damage, minor damage, major damage and destroyed. Vote count measures tree agreement. |
| Optional radar | Provide two normalized SAR display images already registered to the optical before grid for one tile. | Mean absolute channel change divided by 255 contributes to ranking only. This is a heuristic combination, without learned multimodal fusion. |
| Review | Sort by class index + 0.3 × changed pixel fraction + 0.5 × radar change, with missing radar treated as zero. | A changed pixel has mean absolute RGB difference above 25. This ordering prioritizes inspection only. |

The default model generates 2,400 synthetic training patches with seed `2026`. It varies brightness and replaces different fractions of each patch with darker pixels. A custom checkpoint can replace this baseline at startup.

## Technology stack

| Component | Implementation | Source |
| --- | --- | --- |
| Browser interface | JavaScript, HTML Canvas, CSS | [web/](web/) |
| Local HTTP API | Java 21, JDK HTTP server, ImageIO | [Server.java](src/Server.java) |
| Image processing | Registration, connected components, feature extraction | [Vision.java](src/Vision.java) |
| Classifier | Randomized decision trees, voting and checkpoint storage | [Forest.java](src/Forest.java) |
| Training and evaluation | Java and a Python 3 annotation importer | [Train.java](src/Train.java) · [xbd.py](tools/xbd.py) |
| Optional container | Eclipse Temurin 21 | [Dockerfile](Dockerfile) |

## Installation and setup

### Windows PowerShell

Install Git and a full JDK 21. Confirm that both `java -version` and `javac -version` report version 21.

~~~powershell
git clone https://github.com/itsroshan09/DisasterVision-AI.git
Set-Location DisasterVision-AI
.\run.cmd
~~~

Open [the workspace](http://127.0.0.1:8080) after the server prints its address. Stop with Ctrl+C. If port 8080 is busy, set `$env:PORT="9090"` before launching and open port 9090.

### Linux and macOS

~~~sh
git clone https://github.com/itsroshan09/DisasterVision-AI.git
cd DisasterVision-AI
sh run.sh
~~~

### Docker

Run these commands from the repository root.

~~~sh
docker build -t disastervision .
docker run --rm -p 127.0.0.1:8080:8080 disastervision
~~~

All three options use [http://127.0.0.1:8080](http://127.0.0.1:8080) by default. Keep the service local. It has no authentication or TLS.

### Image requirements

| Input | Requirement |
| --- | --- |
| Optical images | PNG or JPEG, matching dimensions, 64–2,048 pixels per side |
| Coverage | Same extent, orientation and pixel scale, preferably north-up |
| Batch | Up to eight pairs, 23 MiB of source files per assessment in the browser |
| Optional SAR | Two normalized display images registered to the optical before image, single assessment only |
| Coordinates | Pixel offsets from the top-left corner of the before image |

Check the filename pairing before submitting. Convert geospatial rasters to matching display tiles first. For large scenes, keep a separate mapping between tile pixels and source coordinates.

<details>
<summary><strong>Train and evaluate a custom model with xBD</strong></summary>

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

</details>

## API documentation

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Reports readiness and whether a custom checkpoint is loaded. |
| `POST /api/analyze` | Returns alignment diagnostics and predictions for one image pair. |

Send `application/octet-stream` with five UTF-8 fields separated by exactly four LF characters. Preserve empty fields, including the final one.

| Field | Value |
| ---: | --- |
| 1 | Base64-encoded before image |
| 2 | Base64-encoded after image |
| 3 | Optional base64-encoded SAR before image |
| 4 | Optional base64-encoded SAR after image |
| 5 | Optional rectangles in `x,y,width,height` format, separated by semicolons |

Supplying rectangles replaces automatic detection for that request. The server accepts up to 32 MiB per encoded request and runs at most two analyses concurrently.

### Example request

Save the sample images as `before.png` and `after.png`. Run the following Python 3 example while the server is running.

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

To reproduce the manually inspected roof, replace the last empty field with `b"665,483,114,104"`.

### Reading the response

- `width`, `height`, `dx`, `dy` and `error` describe the reference image and alignment. A high residual can result from misalignment, damage or lighting changes.
- `custom` identifies whether a checkpoint was loaded. `skipped` counts regions outside the overlap.
- Each entry in `regions` contains `x`, `y`, `w`, `h`, `level`, `votes`, `change` and `sar`. Levels 0–3 follow the class order in the results table. A SAR value of `-1` means no radar pair was supplied.

| HTTP status | What to check |
| --- | --- |
| 400 | Image format, dimensions, complete SAR pair and rectangle bounds |
| 405 | Use POST for analysis |
| 413 | Reduce encoded payload size |
| 415 | Set the content type to `application/octet-stream` |
| 429 | Wait for an active analysis to finish before retrying |

## Testing

Run the [Java checks](tests/Checks.java) from the repository root with JDK 21.

~~~sh
javac -encoding UTF-8 -d out src/*.java tests/Checks.java
java -cp out Checks
~~~

The suite contains 15 checks covering translation, low-texture fallback, candidate detection, empty scenes, unchanged and removed roofs, radar evidence, overlap, input validation and checkpoint round trips.

## Limitations

- Bright, compact objects can produce false detections. Dark or irregular roofs may be missed. The heatmap covers classified regions only.
- Shadows, snow, floodwater and seasonal changes can alter pixels without structural damage. An intact roof can conceal damage below it.
- Alignment handles translation only. The application does not perform georeferencing, perspective correction, cloud masking, satellite retrieval or raw SAR processing.
- The sample results demonstrate software behavior on simulated imagery. Real-world detection and classification performance remain unverified.

## Future enhancements

- Measure roof detection precision and recall against annotated building footprints.
- Evaluate damage classification on held-out disaster events and publish per-class F1 scores.
- Compare the current detector with building segmentation models, especially for dark and irregular roofs.
- Investigate learned optical and SAR fusion and georeferenced exports for GIS workflows.
