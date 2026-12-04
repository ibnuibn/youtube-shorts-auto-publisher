import os
import json
import re
import time
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from google import genai
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload, MediaFileUpload


SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/youtube.upload",
]

# Keep this model setting unchanged until the current model ID is verified
# against the Gemini API models available to your API key.
MODEL = "gemini-3.8-flash"
TIMEZONE = ZoneInfo("Asia/Kolkata")
PUBLISH_HOUR = 18
STATE_FILE = Path("processed.json")


def get_credentials():
    client_json = json.loads(os.environ["GOOGLE_OAUTH_CLIENT_JSON"])
    config = client_json.get("installed") or client_json.get("web")
    if not config:
        raise ValueError("Invalid Google OAuth client JSON.")

    credentials = Credentials(
        token=None,
        refresh_token=os.environ["GOOGLE_REFRESH_TOKEN"],
        token_uri=config["token_uri"],
        client_id=config["client_id"],
        client_secret=config["client_secret"],
        scopes=SCOPES,
    )
    credentials.refresh(Request())
    return credentials


def load_processed():
    if not STATE_FILE.exists():
        return []
    data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("processed.json must contain a JSON list of Drive file IDs.")
    return data


def save_processed(processed):
    # Atomic replace avoids leaving a truncated state file if the runner stops.
    temp_file = STATE_FILE.with_suffix(".json.tmp")
    temp_file.write_text(json.dumps(processed, indent=2), encoding="utf-8")
    temp_file.replace(STATE_FILE)


def get_next_video(drive, folder_id, processed):
    """Read every page, then choose the oldest unprocessed video."""
    videos = []
    page_token = None

    while True:
        kwargs = {
            "q": f"'{folder_id}' in parents and trashed=false and mimeType contains 'video/'",
            "orderBy": "createdTime",
            "pageSize": 1000,
            "fields": "nextPageToken,files(id,name,mimeType,createdTime,size)",
        }
        if page_token:
            kwargs["pageToken"] = page_token

        response = drive.files().list(**kwargs).execute()
        videos.extend(response.get("files", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            break

    processed_ids = set(processed)
    for video in videos:
        if video["id"] not in processed_ids:
            return video
    return None


def download_video(drive, file_id, filename):
    request = drive.files().get_media(fileId=file_id)
    with open(filename, "wb") as output:
        downloader = MediaIoBaseDownload(output, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    return filename


def generate_metadata(client, video_path):
    uploaded = client.files.upload(file=video_path)
    try:
        deadline = time.time() + 600
        while not uploaded.state or uploaded.state.name != "ACTIVE":
            if uploaded.state and uploaded.state.name == "FAILED":
                raise RuntimeError("Gemini video processing failed.")
            if time.time() > deadline:
                raise TimeoutError("Gemini video processing timed out.")
            time.sleep(5)
            uploaded = client.files.get(name=uploaded.name)

        prompt = """
Analyse this video carefully and create YouTube Shorts metadata.

Requirements:
- Understand the actual video before writing.
- Detect the language and subject of the video.
- Create an engaging, accurate title.
- Keep the title below 100 characters.
- Write a concise, relevant description.
- Add relevant hashtags to the description.
- Provide up to 15 relevant YouTube tags.
- Do not invent names, events or facts.
- Return ONLY valid JSON in this format:
{
  "title": "Video title",
  "description": "Description with hashtags",
  "tags": ["tag1", "tag2"]
}
"""

        response = None
        for attempt in range(5):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=[uploaded, prompt],
                )
                break
            except Exception as exc:
                status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                error_text = str(exc).upper()
                temporary_error = (
                    status in (408, 429, 500, 502, 503, 504)
                    or any(code in error_text for code in (
                        "429", "500", "502", "503", "504",
                        "RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL",
                        "DEADLINE_EXCEEDED",
                    ))
                )
                if not temporary_error or attempt == 4:
                    raise
                delay = min(60, 5 * (2 ** attempt))
                print(f"Gemini temporary error (attempt {attempt + 1}/5). Retrying in {delay}s...")
                time.sleep(delay)

        if response is None or not response.text:
            raise ValueError("Gemini returned an empty response.")

        raw = response.text.strip()
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
        metadata = json.loads(raw)

        title = str(metadata["title"]).strip()
        description = str(metadata["description"]).strip()
        tags = metadata.get("tags", [])
        if not title or not description:
            raise ValueError("Gemini returned empty metadata.")
        if not isinstance(tags, list):
            raise ValueError("Gemini tags must be a list.")

        return {
            "title": title[:100],
            "description": description[:5000],
            "tags": [str(tag)[:100] for tag in tags[:15]],
        }
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def next_publish_time(now=None):
    now = now or datetime.now(TIMEZONE)
    publish = now.astimezone(TIMEZONE).replace(
        hour=PUBLISH_HOUR, minute=0, second=0, microsecond=0
    )
    if now.astimezone(TIMEZONE) >= publish:
        publish += timedelta(days=1)
    return publish


def upload_short(youtube, video_path, metadata, publish_time):
    body = {
        "snippet": {
            "title": metadata["title"],
            "description": metadata["description"],
            "tags": metadata["tags"],
            "categoryId": "22",
        },
        "status": {
            "privacyStatus": "private",
            "publishAt": publish_time.astimezone(ZoneInfo("UTC")).isoformat().replace("+00:00", "Z"),
        },
    }
    media = MediaFileUpload(video_path, mimetype="video/*", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"Upload progress: {int(status.progress() * 100)}%")
    print("YouTube video ID:", response["id"])
    print("Scheduled for:", publish_time.isoformat())
    return response["id"]


def main():
    required = [
        "GOOGLE_OAUTH_CLIENT_JSON",
        "GOOGLE_REFRESH_TOKEN",
        "GOOGLE_DRIVE_FOLDER_ID",
        "GEMINI_API_KEY",
    ]
    for name in required:
        if not os.environ.get(name):
            raise ValueError(f"Missing GitHub secret: {name}")

    credentials = get_credentials()
    drive = build("drive", "v3", credentials=credentials, cache_discovery=False)
    youtube = build("youtube", "v3", credentials=credentials, cache_discovery=False)
    gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    processed = load_processed()
    video = get_next_video(drive, os.environ["GOOGLE_DRIVE_FOLDER_ID"], processed)
    if not video:
        print("No unprocessed videos found in Drive.")
        return

    print("Selected video:", video["name"])

    with tempfile.TemporaryDirectory() as temp_dir:
        safe_name = Path(video["name"]).name
        video_path = os.path.join(temp_dir, safe_name)
        download_video(drive, video["id"], video_path)
        metadata = generate_metadata(gemini, video_path)

        print("\nGenerated metadata:")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))

        if os.environ.get("DRY_RUN", "true").lower() == "true":
            print("\nDRY RUN: No YouTube upload performed and no state changed.")
            return

        # Calculate immediately before upload so publishAt is always in the
        # future. If Gemini processing runs past 6 PM IST, this safely targets
        # 6 PM the following day.
        publish_time = next_publish_time()
        print("Target publish time:", publish_time.isoformat())

        # IMPORTANT: a crash after YouTube accepts the upload but before the
        # GitHub state commit can still cause a retry/duplicate. See setup note.
        youtube_id = upload_short(youtube, video_path, metadata, publish_time)
        processed.append(video["id"])
        save_processed(processed)
        print("\nSUCCESS!")
        print("Uploaded and scheduled:", youtube_id)


if __name__ == "__main__":
    main()
