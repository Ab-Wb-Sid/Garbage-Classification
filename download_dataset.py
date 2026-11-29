"""
Download the COMPLETE TrashBusters/combined dataset (about 2 GB) to a local folder.

You do NOT need this to run the notebook (the notebook downloads the data itself).
Use it when you want a local copy, e.g. for the Google Classroom submission.

    pip install huggingface_hub
    python download_dataset.py

The folder is listed in .gitignore, so it will never be committed to GitHub.
"""
from huggingface_hub import snapshot_download

path = snapshot_download(repo_id="TrashBusters/combined", repo_type="dataset", local_dir="dataset")
print("Dataset downloaded to:", path)
