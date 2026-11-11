#### ReadMe to be Updated - Most recently updated 11/11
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
### Building our Training Data
The workflow we decided to go with is reflective in `notebooks/test.ipynb` but this section will be a brief overview of the internal processes

- Initializing our builder `Train_DF()` starts a series of events (first run takes 30 minutes +/-):
    1) calls upon our class from `clean_df` to construct our initial xeno-canto a-z dataframe `az_df`
    2) to do so our clean_df calls `get_csv_paths()` 
    3) `get_csv_paths()` initiates a Kagglehub download that will download our xeno-canto datasets from kaggle to a local dir in `user/cache/Kagglehub/... etc`
    4) that path is returned to our clean_df and we construct our `az_df` in our builder class
    5) builder builds a column of paths to recording (`root/cache/Kagglehub/.../x****.mp3`) per row and constructs a column of YAMNET embeddings
        - root is the path that `get_csv_paths` returns to us
    6) columns are added to `az_df` and is saved as `embeddings_df`
    7) users can run `get_embedding_df()` to reference `embeddings_df` in a notebook then train any classification model
### About Our Model
Our model of choice for audio classification was google's YAMNET (yet another mobile net) M1 model. And it's called upon in our `Train_DF` class. The model's dependencies are accessible and can be downloaded with methods from tensorflow-hub and Kagglehub; however, tensorflow-hub relies on certain dependencies in tensorflow but isn't always compatible with newer versions. Kagglehub, on the other hand, has no such issues.

1) Performs short-time Fourier transform, and log mel binning, to transform the audio into characterizable spectrograms (2D/frequency over time) for our YAMNET model to create embeddings on.
2) YAMNET outputs one 1024-dimensional embedding per frame (0.96s windows). Each embedding is a learned summary of the sound in that window rather than a raw frequency measurement.
    - These features come from YAMNET's training on Google's AudioSet: about 2 million 10-second YouTube clips labeled across 521 sound classes.
    - Each dimension is an unlabeled characterization of the sound. 
        ie: "high pitched", "repeating", etc
    - Color Ex: Red is represented in three dimensions of red, green, and blue -> [255, 0, 0]

#### Why are we training a logistic regression model in our test.ipynb notebook?

YAMNET can produce embeddings and it can produce scores. Scores are represented as an array with the shape (frames, 521) similar to how our embeddings have the shape (frames, 1024). However each score correlates by index to some class (dog, cat, bird, etc) that's packaged with YAMNET. See also: `notebooks/from_tensorflow/tensorflow_blog.ipynb` Cell 3.  

(this is from my first attempts to understand YAMNET and where I encountered issues with tensorflow_hub before replacing it with Kagglehub)

While a few of those classifications (bird call, chirping, tweet, etc) can be used to validate moments of sound versus moments of silence, they're not specific enough for us to accurately train and predict species. Hence, why we train our own classification model on the mean across frames embeddings *. Logistic regression happened to be familiar and simple to use.

###### *or the average across frames (one 1024-dimension array per recording) embedding: (frame, 1024) becomes (1024)