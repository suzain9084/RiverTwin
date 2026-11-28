from google.cloud import storage

# Connect anonymously to the public bucket
client = storage.Client.create_anonymous_client()
bucket = client.bucket("sen1floods11")

blobs = bucket.list_blobs(prefix="v1.1/data/flood_events/HandLabeled/S1Hand/India_")

for blob in blobs:
    filename = blob.name.split("/")[-1]
    print(f"Downloading {filename}...")
    blob.download_to_filename(filename)

print("Done!")
