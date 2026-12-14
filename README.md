# FaceVault

Sort your photos into one folder per person, without storing any photo twice. A group photo appears in every person's folder, but the file is saved only once.

![People view: one folder per person](resources/screenshot_people.png)

## Using the interface

1. **Add photos.** Open **Ingest** and upload images, or upload a whole folder (with its subfolders). To try it, upload the `demo_photos` folder. Photos already in the vault are skipped.
2. **Browse people.** **People** shows one folder per person. Open a folder to see that person's photos, including group photos shared with others. Photos with no recognised face go to **Unsorted**. **View** on any photo shows it full screen; **X** closes it.
3. **Remove a photo.** **Delete** on any photo removes it from the vault and from every folder it appears in.
4. **Start over.** **Reset App** deletes every photo and folder from the vault after you confirm.

![Ingest view: upload photos or a whole folder](resources/screenshot_ingest.png)

## Folder structure

```
FaceVault/
├── app/
│   ├── app.py                       Streamlit interface (People, Ingest)
│   ├── styles.css                   Interface styling
│   ├── src/
│   │   ├── dip_stages/              Low-light enhancement, face alignment, blur check
│   │   ├── pretrained_models/       InsightFace face detector and recogniser
│   │   ├── sorting_pipeline/        Photo processing, clustering, vault of links
│   │   └── settings.py              Thresholds, paths and colours
│   └── tests/                       pytest suite
├── benchmark/                       Ablation benchmark (code and results)
├── demo_photos/                     200 labelled photos of 10 actors (IMDb)
├── resources/                       Screenshots and README diagrams
├── .streamlit/config.toml           Interface theme
├── Project_and_Benchmark_Report.pdf Design, evaluation and results
├── requirements.txt
├── TEAM.md
├── LICENSE
└── NOTICE
```

## App architecture

![FaceVault architecture](resources/architecture.png)

The interface sends each photo through our image-processing stages and the pretrained InsightFace models, then the sorting pipeline groups the faces by person and records them in the vault.

## Image life cycle

![Image life cycle](resources/image_lifecycle.png)

Each photo is saved once in `vault/originals/`. Each person's folder in `vault/people/` holds only links to it, so a group photo of three people takes the space of one. The links are symbolic links; where the system does not allow them (Windows without Developer Mode), hard links are used instead, which also take no extra space.

## Installation and setup

**Requirements:** Python 3.10–3.12. Building `insightface` may also need a C++ compiler.

1. Get the code and install the dependencies:

   ```bash
   git clone https://github.com/hassanmemonexe/FaceVault.git
   cd FaceVault
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Start the app from the repository root, so the theme in `.streamlit/` is applied:

   ```bash
   streamlit run app/app.py
   ```

   Then open http://localhost:8501. The first run downloads the two face models it needs (about 175 MB) into `app/models/`, with a progress screen.

3. Optional: run the tests and the benchmark:

   ```bash
   pytest app
   python benchmark/run_ablation_benchmark.py demo_photos --save-dir benchmark/results
   ```

## Team and license

Developed by Areeba Muhammad and Muhammad Hassan; see [TEAM.md](TEAM.md). The code is licensed under the [Apache License 2.0](LICENSE). The InsightFace models are not included and are covered by their own license, which allows non-commercial research use only.
