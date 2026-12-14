# ReadMe - Ai-vian: An Avian Audio Classifier
```misc/Ai-vian_concept.pdf``` - Early concept slide deck in Ai-vian/misc
```misc/Ai-vian_results.pdf``` - End of semester results presentation

```src/aivian/``` - Pipeline downloading dataset, accessing path, cleaning, building
    - `config.py` feeds `data.py` feeds `clean_df.py` feeds `build_train.py`
```notebooks/demo.ipynb``` - Basic Walkthrough

### Installing Dependencies
#### With uv (recommended but not required):

```bash
uv sync
```
Reads `pyproject.toml` and `uv.lock`, creates a `.venv`, and installs the exact versions
#### Without uv (possible via requirements.txt)

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Creates and activate a virtual environment, then installs dependencies with pip
---
### Building our Dataframe
The workflow we decided to go with is reflective in `notebooks/demo.ipynb` but this section will be a brief overview of the internal processes

- Initializing our builder `Train_DF()` starts a series of events (first run takes 30 minutes +/-):
    1) calls upon our class from `clean_df` to construct our initial xeno-canto a-z dataframe `az_df`
    2) to do so our clean_df calls `get_csv_paths()` 
    3) `get_csv_paths()` initiates a Kagglehub download that will download our xeno-canto datasets from kaggle to a local dir in `user/cache/Kagglehub/... etc`
    4) that path is returned to our clean_df and we construct our `az_df` in our builder class
    5) builder builds a column of paths to recording (`root/cache/Kagglehub/.../x****.mp3`) per row and constructs a column of YAMNET embeddings
        - root is the path that `get_csv_paths` returns to us
    6) columns are added to `az_df` and is saved as `embeddings_df`
    7) users can run `get_df()` to return a df to reference in a notebook then train any classification model

30 min first run (mostly the Kaggle download)
YAMNet embedding itself takes ~8 min

### Filters
#### Regional - build_train.py 'sf_sac_filter()'
Most of the features from the original dataset are preserved. However, of our specific samples, keeps recordings that were captured in a longitude/latitude spread that captures San Francisco and Sacramento. 

This is in part to focus on a specific region for our model, but this also reduces the number of clips for our Yamnet model to iterate over.

Function also applies a filter to select recordings with a rating of 3.5 or better.
#### Minimum Recording Count - build_train.py 'min_50_trim()'
Selects species of bird that have at least 50 unique recordings. This totals us out to about 50 species. (Greatly contributes to reducing the time Yamnet takes to produce scores and embeddings)

Also assists with requiring recordings to be sampled at 16khz due to Yamnet limitations.

#### Train/Test split
Final size: 2,500 recordings across 50 species, split 70/30 (1,750 train / 750 test)
---
### Features 
For a pure sound classificationm we build our model on:
- mean_pooling - the average of our embedding's numerical descriptors of audio in a frame
- std_pooling - the variation of our audio in a frame
- bird_to_frames - the fraction of bird frames to the total frames in an audio clip
- bouts_ps - how many bouts or segments of bird call per second in an audio clip
    - starts from: weak bird frame to strong bird frame
    - ends at strong bird frame to weak bird frame
- avg_bout_len - the average length of our bouts in seconds
- avg_gap_len - the average length of the gaps between bouts in seconds

### About Our Model
Our model of choice for audio classification was google's YAMNet (built on the MobileNet v1 architecture). And it's called upon in our `Train_DF` class. The model's dependencies are accessible and can be downloaded with methods from tensorflow-hub and Kagglehub; however, tensorflow-hub relies on certain dependencies in tensorflow but isn't always compatible with newer versions. Kagglehub, on the other hand, has no such issues.

1) Performs short-time Fourier transform, and log mel binning, to transform the audio into characterizable spectrograms (2D/frequency over time) for our YAMNET model to create embeddings on.
2) YAMNET outputs one 1024-dimensional embedding per frame (0.96s windows). Each embedding is a learned summary of the sound in that window rather than a raw frequency measurement.
    - These features come from YAMNET's training on Google's AudioSet: about 2 million 10-second YouTube clips labeled across 521 sound classes.
    - Each dimension is an unlabeled characterization of the sound. 
        ie: "high pitched", "repeating", etc
    - Color Ex: Red is represented in three dimensions of red, green, and blue -> [255, 0, 0]

#### Why are we training a logistic regression model in our demo.ipynb notebook?

YAMNET can produce embeddings and it can produce scores. Scores are represented as an array with the shape (frames, 521) similar to how our embeddings have the shape (frames, 1024). However each score correlates by index to some class (dog, cat, bird, etc) that's packaged with YAMNET.  

While a few of those classifications (bird call, chirping, tweet, etc) can be used to validate moments of sound versus moments of silence, they're not specific enough for us to accurately train and predict species. Hence, why we train our own classification model on the mean across frames embeddings *. Logistic regression happened to be familiar and simple to use.
###### *or the average across frames (one 1024-dimension array per recording) embedding: (frame, 1024) becomes (1024,)

---
### /results
`baselines.png` is a visual of models trained purely on embeddings
`compare_models.png` compares models tested against each other trained on Features mentioned above

### Practical Notes
- Python 3.13 or newer is required.
- The first run takes about 30 minutes and downloads a lot of data.
- .pkl files are gitignored

#### About KAGGLEHUB_CACHE in config.py
- kagglehub caches downloads under ~/.cache/kagglehub by default
- Setting the KAGGLEHUB_CACHE env var lets you redirect that
- cache to:
-   - /kaggle/input  (implicitly, when running inside an actual Kaggle
-     Notebook -- the dataset is already attached there, see data.py)
-   - an external drive or a mounted cloud volume when running locally
-   - a project-local "data/" folder if you don't mind the bloat, e.g. on a
-     disposable cloud VM
- Example (bash):
```export KAGGLEHUB_CACHE=/mnt/external-drive/kagglehub-cache```