# xBD readiness check

Use these instructions from the DisasterVision-AI repository root in Windows PowerShell. Keep the raw dataset and generated reports under the ignored data directory. Check dataset permissions before use.

## While the archives download

Run a self-contained check with Python 3 and Pillow. The virtual environment lives outside the Git repository.

~~~powershell
python -m venv "$HOME\dv-audit"
$py = "$HOME\dv-audit\Scripts\python.exe"
& $py -m pip install Pillow
& $py tests/test_audit_xbd.py -v
~~~

The seven tests create temporary PNGs and annotations. They check detection of bad inputs and agreement with the existing importer on simple rectangles. They do not measure model accuracy.

## Verify both archives

Place each original archive under data/archives. The following script accepts either a .tar or .tar.gz filename. It expects the original compressed bytes documented in [TorchGeo's xBD metadata](https://github.com/torchgeo/torchgeo/blob/main/torchgeo/datasets/xbd.py). A repackaged archive can have different bytes even if the extracted content is similar. Investigate a mismatch before proceeding.

~~~powershell
$expected = @{
    train = 'a5941b7a3e523eafc4aeaa740a1c83f1af6a18c894e7e8c62dd830a76921ecd4'
    test  = '0fcdbfe3ee7d0842729dd2230217e74b2f12be35546ff666df4dae5388e2541c'
}
$verified = @()
foreach ($split in 'train','test') {
    $files = @(Get-ChildItem .\data\archives -File |
        Where-Object { $_.Name -in @("${split}_images_labels_targets.tar", "${split}_images_labels_targets.tar.gz") })
    if ($files.Count -ne 1) { throw "Expected one archive for $split" }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $files[0].FullName).Hash
    if ($hash -ne $expected[$split]) { throw "Checksum mismatch for $split" }
    $verified += $files[0].FullName
    Write-Output "$split verified"
}
~~~

If the archives are already extracted, skip this next block. Use an empty destination for a new extraction.

~~~powershell
if ($verified.Count -ne 2) { throw "Verify both archives first" }
if (Test-Path .\data\raw) {
    if (Get-ChildItem .\data\raw -Force) { throw "Destination is not empty" }
}
New-Item -ItemType Directory -Force .\data\raw | Out-Null
foreach ($archive in $verified) {
    tar -xzf $archive -C .\data\raw
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed for $archive" }
}
Get-ChildItem .\data\raw
~~~

## Audit before generating manifests

Each split should contain images/ and labels/ as sibling folders, optionally nested under event folders. Supply the actual split paths if they differ. A full scan decodes every PNG. It prints progress every 250 tiles.

~~~powershell
$py = "$HOME\dv-audit\Scripts\python.exe"
& $py tools/audit_xbd.py --train data/raw/train --test data/raw/test
if ($LASTEXITCODE -ne 0) { throw "Inspect data/audit/issues.csv or the error above before training" }
~~~

| Output under data/audit | Interpretation |
| --- | --- |
| summary.json | Split totals, four usable class counts, issue counts and shared event names |
| events.csv | Tile and annotation counts per event inferred by stripping the final numeric tile suffix |
| issues.csv | Per-tile warnings and errors, including identical decoded pixels under different filenames |

Files are replaced on each run. Keep a dated copy for each dataset revision. Missing pre-event annotations trigger warnings because the existing classifier importer only reads post-event labels. Resolve them before a footprint evaluation. Counts include usable features even when other features on the same tile fail. Treat counts as provisional until errors are resolved.

Exact repeated images across splits trigger an error. Inspect blank or uniform tiles individually. A shared event name alone is informational in the official benchmark. The scan cannot detect every geographic overlap, near duplicate or annotation error. Geometry checks cover single-ring WKT, finite coordinates, closure, nonzero signed area and image intersection. They do not prove topological validity. Target masks are outside this audit.

## Generate the development manifest

After resolving errors and inspecting warnings, use the training split only.

~~~powershell
New-Item -ItemType Directory -Force .\data\processed | Out-Null
& $py tools/xbd.py data/raw/train data/processed/train.tsv
~~~

Record the archive digests, Git revision, Python and Pillow versions, excluded records and reasons. Reserve validation events from training before tuning. Freeze the experiment configuration before scoring the test set. Report official-split results separately from event-disjoint results. Evaluate localization separately from classification on supplied boxes.
