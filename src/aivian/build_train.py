import librosa
import pandas as pd
import tensorflow as tf
import kagglehub
from aivian.clean_df import AZ_DF
from aivian.data import get_dataset_path
import numpy as np

yamnet_classes = pd.read_csv("yamnet_classes.csv")
BIRD_NAMES = [
    "Bird", "Bird vocalization, bird call, bird song", "Chirp, tweet", "Squawk",
    "Pigeon, dove", "Coo", "Crow", "Caw", "Owl", "Hoot", "Animal", "Wild animals", #raven recordings tend to lose frames as their deeper calls are treated as animal or wild_animal sounds
    "Duck", "Quack", "Goose", "Honk",          # so Canada Goose isn't filtered out
]

BIRD_IDX = yamnet_classes.loc[yamnet_classes["display_name"].isin(BIRD_NAMES), "index"].to_numpy()
SILENCE_IDX = int(yamnet_classes.loc[yamnet_classes["display_name"] == "Silence", "index"].iloc[0])
FRAME_HOP_S = 0.48      # YAMNet starts a new 0.96 s frame every 0.48 s
FALLBACK_K = 3          # if no frame passes bird scoring, keep this clip's top 3 frames

class Train_DF():

    def __init__(self):
        """init function calls a cleaner to get us our clean a-z xeno canto dataset
        as well as call our get_dataset_path to find the local path to our cache/kagglehub folders"""
        cleaner = AZ_DF()
        self.az_df = cleaner.get_az()
        self.df = None
        self.roots = {"A-M": get_dataset_path("A-M"), "N-Z": get_dataset_path("N-Z")}

    def get_embedding_df(self):
        """orchestra function that applies filters, builds our recording directory, and the actual train data"""
        self.sf_sac_filter()
        self.min_50_trim()
        self.add_paths()
        self.add_train_data()

        return self.df

    def save_embedding_as_pickle(self, pkl_name="./df.pkl"):
        self.df.to_pickle(pkl_name) #saves pickle to local dir

    def get_embedding_from_pickle(self, pkl_name="./df.pkl"):
        self.df = pd.read_pickle(pkl_name)  #loads pickle from local dir

    def sf_sac_filter(self):
        """applies regional filters from sf-sac to df"""
        df = self.az_df

        in_region = df["latitude"].between(37.2, 39.8) & df["longitude"].between(-123.0, -119.5)
        region_species = df.loc[in_region, "ebird_code"].unique()

        self.df = df[df["ebird_code"].isin(region_species) & (df["rating"] >= 3.5)]

    def min_50_trim(self):
        """of the eligible birds, chooses species with at least 50 unique recordings"""
        eligible = self.df[(self.df["sampling_rate_hz"] >= 16000)]

        counts = eligible["ebird_code"].value_counts()
        keep = counts[counts >= 50].index
        eligible = eligible[eligible["ebird_code"].isin(keep)]

        selected_df = (
            eligible
            .assign(
                is_mono=eligible["channels"].eq(1),
                is_16k=eligible["sampling_rate_hz"].eq(16000),
            )
            .sample(frac=1, random_state=42)
            .sort_values(["is_mono", "is_16k", "rating"], ascending=False, kind="stable")
            .groupby("ebird_code")
            .head(50)
            .drop(columns=["is_mono", "is_16k"])
            .reset_index(drop=True)
        )

        self.df = selected_df

    def get_path(self, row):
        """add_path helper"""
        split = "A-M" if row["ebird_code"][0].lower() <= "m" else "N-Z"
        
        recording_path = f"{split}/{row['ebird_code']}/{row['filename']}"

        return self.roots[split] / recording_path
    
    def add_paths(self):
        """builds e-bird/bird recording path"""
        self.df['recording_path'] = self.df.apply(self.get_path, axis=1)

    def select_frames(self, row, score_threshold=0.3):
        """Return (this clip's bird-frame embeddings, raw bird mask for cadence)."""
        scores = row["frame_scores"]            # (n_frames, 521)
        embeds = row["all_embeds"]              # (n_frames, 1024), same rows as scores
        n = len(scores)

        value = scores[:, BIRD_IDX].max(axis=1)
        raw = value >= score_threshold

        # raw:  frames that passed the bird test (used for cadence; never changed)
        # keep: frames to pool; same as raw, unless nothing passed (then top 3)
        if raw.any():
            keep = raw
        else:
            keep = np.zeros(n, bool)            # fallback: best few frames
            keep[np.argsort(value)[-FALLBACK_K:]] = True

        return embeds[keep], raw                # filter applied here
    
    def get_scores_embeddings(self, yamnet_model, row):
        """runs yamnet model on recoring loaded from recording path and returns scores and embeddings of each frame
        helper to add_train_data"""
        waveform, _ = librosa.load(row['recording_path'], sr=16000, mono=True)
        scores, embedding, _ = yamnet_model(waveform)
        return scores.numpy(), embedding.numpy()

    def pool_embeds(self, row):
        """pools our embedding data into a form that we can train scikit learn models on"""
        to_pool = row['bird_frames']
        mean_pool = np.mean(to_pool, axis=0)
        std_pool = np.std(to_pool, axis=0)

        return mean_pool, std_pool

    def get_cadence(self, row):
        """returns our cadence features"""
        if not row['mask'].any():
            bird_to_frame = 0
            bouts_ps = 0
            avg_bird = 0
            avg_gap = 0
            return bird_to_frame, bouts_ps, avg_bird, avg_gap
        
        mask = row['mask'].astype(int)          # True/False -> 1/0
        clip_len = len(mask) * FRAME_HOP_S      # clip length in seconds

        # bout edges (written with Claude): a start is where 0 turns to 1, an end is where 1 turns to 0
        starts = np.flatnonzero(np.diff(np.r_[0, mask]) == 1)
        ends = np.flatnonzero(np.diff(np.r_[mask, 0]) == -1)

        #fraction of frame that's bird
        bird_to_frame = row['bird_frames'].shape[0]/row['all_embeds'].shape[0]
        #bouts (runs of bird frames there are, divided by the clip length in seconds) per second
        bouts_ps = len(starts) / clip_len
        #avg bout len
        avg_bird = ((ends - starts + 1) * FRAME_HOP_S).mean()
        #avg gap len
        gaps = (starts[1:] - ends[:-1] - 1) * FRAME_HOP_S
        avg_gap = gaps.mean() if len(gaps) else 0   # one bout means no gaps

        return bird_to_frame, bouts_ps, avg_bird, avg_gap

    def add_train_data(self):
        """loads yamnet model to run in helper: get_scores_embeddings and appendd to return df"""
        yamnet_path = kagglehub.model_download("google/yamnet/tensorFlow2/yamnet")
        yamnet = tf.saved_model.load(yamnet_path)
        
        self.df['frame_scores'], self.df['all_embeds'] = zip(*self.df.apply(lambda row: self.get_scores_embeddings(yamnet, row), axis=1))
        self.df['bird_frames'], self.df['mask'] = zip(*self.df.apply(lambda row: self.select_frames(row), axis=1))
        self.df['mean_pooling'], self.df['std_pooling'] = zip(*self.df.apply(lambda row: self.pool_embeds(row), axis=1))
        self.df['bird_to_frames'], self.df['bouts_ps'], self.df['avg_bout len'], self.df['avg_gap'] = zip(*self.df.apply(lambda row: self.get_cadence(row), axis=1))