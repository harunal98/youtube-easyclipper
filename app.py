from flask import Flask, request, jsonify, send_file, render_template
import yt_dlp
import subprocess
import os
import uuid
import threading
import time
import cv2
import google.generativeai as genai
import json
import re
import traceback
from dotenv import load_dotenv
from flask_cors import CORS
from urllib.parse import urlparse

load_dotenv()

app = Flask(__name__)

# CORS: Allow configurable origins for production
allowed_origins = os.environ.get('CORS_ORIGINS', 'http://localhost:3000,http://localhost:3001').split(',')
CORS(app, origins=allowed_origins)

OUTPUT_DIR = "temp_clips"
os.makedirs(OUTPUT_DIR, exist_ok=True)
tasks = {}

# print("Loading Whisper AI model... (please wait)")
# whisper_model = whisper.load_model("base") # Diganti ke Gemini AI

# =====================================================================
# CONFIG & SECURITY
# =====================================================================
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY not set. AI analysis will fail.")
    print("Set it with: export GEMINI_API_KEY=YOUR_GEMINI_API_KEY")
else:
    genai.configure(api_key=GEMINI_API_KEY)

llm_model = genai.GenerativeModel('gemini-2.5-flash')

def validate_url(url: str) -> bool:
    """Basic URL validation for supported video platforms"""
    if not url:
        return False
    try:
        parsed = urlparse(url)
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except Exception:
        return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok", "service": "EasyClipper API"})

def extract_transcript_from_youtube(video_url):
    """Extract subtitles/transcript from YouTube without downloading audio.
    This is MUCH faster than downloading audio + uploading to Gemini."""
    try:
        ydl_opts = {
            'skip_download': True,
            'writesubtitles': True,
            'writeautomaticsub': True,
            'subtitleslangs': ['en', 'id', 'auto'],
            'source_address': '0.0.0.0',
            'socket_timeout': 30,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            video_title = info.get('title', 'EasyClipper_clip')
            duration = info.get('duration', 0)
            
            # Try to get subtitles
            subs = info.get('subtitles', {}) or {}
            auto_subs = info.get('automatic_captions', {}) or {}
            
            # Find best available subtitle
            transcript_text = None
            for lang in ['en', 'id']:
                for sub_source in [subs, auto_subs]:
                    if lang in sub_source:
                        # Get json3 or vtt format for timestamps
                        for fmt in sub_source[lang]:
                            if fmt.get('ext') in ['json3', 'vtt', 'srv1', 'srv2', 'srv3']:
                                sub_url = fmt.get('url')
                                if sub_url:
                                    import urllib.request
                                    with urllib.request.urlopen(sub_url) as resp:
                                        raw = resp.read().decode('utf-8')
                                    transcript_text = raw
                                    break
                    if transcript_text:
                        break
                if transcript_text:
                    break
            
            # If no subs found, try any available language
            if not transcript_text:
                for sub_source in [auto_subs, subs]:
                    for lang, formats in sub_source.items():
                        for fmt in formats:
                            if fmt.get('ext') in ['json3', 'vtt', 'srv1']:
                                sub_url = fmt.get('url')
                                if sub_url:
                                    import urllib.request
                                    with urllib.request.urlopen(sub_url) as resp:
                                        raw = resp.read().decode('utf-8')
                                    transcript_text = raw
                                    break
                        if transcript_text:
                            break
                    if transcript_text:
                        break
            
            # Clean the transcript - extract just the text
            if transcript_text:
                # Try parsing as JSON3
                try:
                    sub_json = json.loads(transcript_text)
                    lines = []
                    for event in sub_json.get('events', []):
                        segs = event.get('segs', [])
                        start_ms = event.get('tStartMs', 0)
                        start_s = start_ms / 1000.0
                        text = ''.join(s.get('utf8', '') for s in segs).strip()
                        if text and text != '\n':
                            lines.append(f"[{start_s:.1f}s] {text}")
                    transcript_text = '\n'.join(lines)
                except (json.JSONDecodeError, KeyError):
                    # VTT format - strip timestamps and keep text
                    clean_lines = []
                    for line in transcript_text.split('\n'):
                        line = line.strip()
                        if not line or line.startswith('WEBVTT') or '-->' in line or line.isdigit():
                            continue
                        # Remove VTT tags
                        line = re.sub(r'<[^>]+>', '', line)
                        if line:
                            clean_lines.append(line)
                    transcript_text = ' '.join(clean_lines)
            
            return {
                'title': video_title,
                'duration': duration,
                'transcript': transcript_text,
            }
    except Exception as e:
        print(f"Error extracting transcript: {e}")
        traceback.print_exc()
        return None

def find_viral_moments_from_transcript(transcript_text, duration, custom_prompt):
    """Use Gemini to analyze a text transcript and find the best clip moments.
    This is MUCH faster than uploading audio files."""
    print("1. Sending transcript to Gemini for analysis...")
    
    # Truncate very long transcripts to stay within token limits
    max_chars = 30000
    if len(transcript_text) > max_chars:
        transcript_text = transcript_text[:max_chars] + "\n[transcript truncated]"
    
    system_prompt = f"""You are a professional video clipper AI. Analyze the following transcript and find 2-3 of the best moments based on this instruction: "{custom_prompt}".
    
The video is {duration} seconds long. Each clip should be 30-60 seconds.

Transcript:
{transcript_text}

Return ONLY a valid JSON array like this (no markdown, no explanations):
[
  {{
    "title": "Catchy Title for the Clip",
    "start_time": 10.5,
    "end_time": 45.0,
    "reason": "Why this section matches the instruction"
  }}
]"""
    
    try:
        response = llm_model.generate_content(system_prompt)
        raw_text = response.text.strip()
        print("=== AI Response ===")
        print(raw_text[:500])
        print("==================")
        
        clean_text = raw_text.replace('```json', '').replace('```', '').strip()
        start_idx = clean_text.find('[')
        end_idx = clean_text.rfind(']')
        
        if start_idx != -1 and end_idx != -1:
            json_string = clean_text[start_idx:end_idx+1]
            viral_clips = json.loads(json_string)
            # Validate timestamps are within video duration
            for clip in viral_clips:
                clip['start_time'] = max(0, min(clip.get('start_time', 0), duration))
                clip['end_time'] = max(clip['start_time'] + 5, min(clip.get('end_time', 60), duration))
            print(f"2. Successfully found {len(viral_clips)} clips!")
            return viral_clips
        else:
            print("ERROR: No JSON array found in AI response.")
            return []
    except json.JSONDecodeError as e:
        print(f"ERROR parsing JSON: {e}")
        return []
    except Exception as e:
        print(f"ERROR Gemini connection: {e}")
        traceback.print_exc()
        return []

@app.route('/api/analyze', methods=['POST'])
def analyze_video():
    """Endpoint for AI Make Magic - analyzes video and suggests clip moments.
    Uses transcript extraction (fast) instead of audio download (slow)."""
    data = request.json
    if not data:
        return jsonify({"error": "Request body is required"}), 400
    
    video_url = data.get('url')
    user_prompt = data.get('prompt', 'Create an engaging short video highlighting the best moments')

    if not video_url or not validate_url(video_url):
        return jsonify({"error": "A valid video URL is required"}), 400

    try:
        print(f"\n=== ANALYZE: Starting for {video_url} ===")
        
        # FAST PATH: extract transcript without downloading
        result = extract_transcript_from_youtube(video_url)
        
        if not result:
            return jsonify({"error": "Could not extract video info. Check the URL."}), 400
        
        video_title = re.sub(r'[\\/*?:\"<>|]', '', result['title']).strip()
        duration = result['duration']
        transcript = result.get('transcript')
        
        if not transcript or len(transcript.strip()) < 20:
            # FALLBACK: If no subtitles, generate basic suggestions from video duration
            print("No transcript available. Generating time-based suggestions.")
            suggestions = []
            clip_len = min(60, max(30, duration // 4))
            offsets = [0, duration // 3, duration * 2 // 3]
            for i, offset in enumerate(offsets):
                if offset + clip_len <= duration:
                    suggestions.append({
                        "title": f"Clip {i+1} - {video_title[:40]}",
                        "start_time": round(offset, 1),
                        "end_time": round(min(offset + clip_len, duration), 1),
                        "reason": "Auto-generated segment (no transcript available for AI analysis)"
                    })
            return jsonify({"suggestions": suggestions[:3], "video_title": video_title})
        
        # MAIN PATH: Send transcript to Gemini
        suggestions = find_viral_moments_from_transcript(transcript, duration, user_prompt)
        
        print(f"=== ANALYZE: Complete. Found {len(suggestions)} clips ===")
        return jsonify({"suggestions": suggestions, "video_title": video_title})

    except Exception as e:
        print("=== ERROR FATAL DI BACKEND ===")
        traceback.print_exc() 
        print("==============================")
        return jsonify({"error": str(e)}), 500
    
def get_smart_crop_filter(video_path):
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
        ret, frame = cap.read()
        cap.release()
        if not ret: return "crop=ih*9/16:ih"

        height, width = frame.shape[:2]
        crop_width = int(height * 9 / 16)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

        if len(faces) == 0: return "crop=ih*9/16:ih"
        faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
        x, y, w, h = faces[0]
        crop_x = (x + w // 2) - (crop_width // 2)
        if crop_x < 0: crop_x = 0
        if crop_x + crop_width > width: crop_x = width - crop_width
        return f"crop={crop_width}:{height}:{crop_x}:0"
    except Exception: return "crop=ih*9/16:ih"

def get_gaming_stack_filter(video_path):
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
        ret, frame = cap.read()
        cap.release()
        if not ret: return "crop=ih*9/16:ih"

        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))

        game_w = width
        game_h = int(width * (16/9) / 2)
        if game_h > height: game_h = height // 2
        filter_str = f"[0:v]crop={game_w}:{game_h}:(in_w-{game_w})/2:0,scale=720:640[game];"

        if len(faces) == 0:
            cam_filter = f"[0:v]crop=iw/2:ih/2:iw/4:ih/2,scale=720:640[cam];"
        else:
            faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
            x, y, w, h = faces[0]
            cam_size = int(h * 2.5)
            if cam_size > height // 2: cam_size = height // 2
            cam_x = x + w // 2 - cam_size // 2
            cam_y = y + h // 2 - cam_size // 2
            if cam_x < 0: cam_x = 0
            if cam_y < 0: cam_y = 0
            if cam_x + cam_size > width: cam_x = width - cam_size
            if cam_y + cam_size > height: cam_y = height - cam_size
            cam_filter = f"[0:v]crop={cam_size}:{cam_size}:{cam_x}:{cam_y},scale=720:640[cam];"

        filter_str += cam_filter + "[game][cam]vstack=inputs=2[stacked]"
        return filter_str
    except Exception: return "crop=ih*9/16:ih"

def get_podcast_stack_filter(video_path):
    """Mendeteksi 2 wajah (Depan & Samping) dan menumpuknya atas-bawah"""
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Ambil frame di pertengahan video
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
        ret, frame = cap.read()
        cap.release()

        if not ret: return "crop=ih*9/16:ih"

        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 1. Inisiasi 2 Model AI (Wajah Depan & Wajah Samping)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')

        # 2. Cari wajah menggunakan kedua model
        faces_front = list(face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(40, 40)))
        faces_profile = list(profile_cascade.detectMultiScale(gray, 1.1, 4, minSize=(40, 40)))
        
        # Gabungkan semua wajah yang terdeteksi
        all_faces = faces_front + faces_profile
        print(f"=== Deteksi Podcast: Menemukan {len(all_faces)} wajah di frame ini ===")

        # Jika yang terdeteksi kurang dari 2, balik ke mode 1 wajah
        if len(all_faces) < 2:
            print("Wajah kurang dari 2. Kembali ke mode Clipper Biasa.")
            return get_smart_crop_filter(video_path)

        # Ambil 2 wajah paling besar
        all_faces = sorted(all_faces, key=lambda x: x[2]*x[3], reverse=True)[:2]
        # Urutkan berdasarkan posisi X (Siapa yang di kiri, siapa di kanan)
        all_faces = sorted(all_faces, key=lambda x: x[0])
        
        x1, y1, w1, h1 = all_faces[0] # Orang Kiri
        x2, y2, w2, h2 = all_faces[1] # Orang Kanan

        # Buat ukuran kotak setengah dari tinggi video asli
        box_size = height // 2
        
        # Hitung Titik Potong Wajah 1 (Kiri) -> Ditaruh Atas
        cam1_x = max(0, x1 + w1 // 2 - box_size // 2)
        cam1_y = max(0, y1 + h1 // 2 - box_size // 2)
        # Kunci agar tidak keluar batas Kanan dan Bawah (Mencegah FFmpeg Error)
        if cam1_x + box_size > width: cam1_x = width - box_size
        if cam1_y + box_size > height: cam1_y = height - box_size 
        
        # Hitung Titik Potong Wajah 2 (Kanan) -> Ditaruh Bawah
        cam2_x = max(0, x2 + w2 // 2 - box_size // 2)
        cam2_y = max(0, y2 + h2 // 2 - box_size // 2)
        # Kunci agar tidak keluar batas Kanan dan Bawah
        if cam2_x + box_size > width: cam2_x = width - box_size
        if cam2_y + box_size > height: cam2_y = height - box_size 

        # Rangkai filter untuk FFmpeg
        filter_str = f"[0:v]crop={box_size}:{box_size}:{cam1_x}:{cam1_y},scale=720:640[top]; "
        filter_str += f"[0:v]crop={box_size}:{box_size}:{cam2_x}:{cam2_y},scale=720:640[bottom]; "
        filter_str += "[top][bottom]vstack=inputs=2[stacked]"
        
        return filter_str

    except Exception as e:
        print("Error deteksi podcast:", e)
        # Fallback ke tengah kalau ada yang gagal
        return "crop=ih*9/16:ih"
    
# =====================================================================
# 2. FASE 1: DOWNLOAD & EKSTRAK KATA (PREPARE)
# =====================================================================
def prepare_video_task(job_id, video_url, start_time, end_time, resolution):
    try:
        # TAKTIK BULLETPROOF: Kunci format agar PASTI memiliki Video (vcodec) dan Audio (acodec)
        # Ini mencegah yt-dlp mengunduh video 1080p bisu dari YouTube.
        format_query = 'best[ext=mp4][acodec!=none][vcodec!=none]/best[acodec!=none][vcodec!=none]'
        
        raw_path = os.path.join(OUTPUT_DIR, f"raw_{job_id}.mp4")

        ydl_opts = {
            'format': format_query,
            'outtmpl': raw_path,
            'source_address': '0.0.0.0',    # Paksa jalur IPv4 yang stabil
            'socket_timeout': 60,           # Anti Timeout 60 detik
            'retries': 10,                  # Ngotot coba ulang jika putus
            'fragment_retries': 10,
            # 'cookiefile': 'cookies.txt',  # Hapus tanda # jika Anda pakai file cookies
            'download_ranges': yt_dlp.utils.download_range_func(None, [(float(start_time), float(end_time))]),
            'force_keyframes_at_cuts': True,

            'external_downloader_args': {
                'ffmpeg_i': [
                    '-reconnect', '1',
                    '-reconnect_streamed', '1',
                    '-reconnect_delay_max', '5'
                ]
            }
        }
        

        
        
        print(f"Mulai mendownload klip utuh (Audio+Video) dari detik {start_time} ke {end_time}...")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])

        # Pastikan file tidak kosong (ukuran lebih dari 10KB)
        if not os.path.exists(raw_path) or os.path.getsize(raw_path) < 10000:
            raise Exception("Video gagal diunduh atau diputus YouTube. File terlalu kecil/kosong.")

        print("Mengekstrak subtitle dengan Gemini AI...")
        # Upload to Gemini
        audio_file = genai.upload_file(path=raw_path)
        
        import time
        while audio_file.state.name == "PROCESSING":
            time.sleep(1)
            audio_file = genai.get_file(audio_file.name)

        # Ask Gemini for word-level timestamps in JSON
        transcription_prompt = """
        Transcribe this audio word by word with start and end timestamps for each word.
        Return in pure JSON format (array of objects) like this:
        [
          {"word": "Hello", "start": 0.5, "end": 0.8},
          {"word": "friends", "start": 0.9, "end": 1.5}
        ]
        IMPORTANT: Do not provide any other text besides the JSON array. If the audio is long, provide the full transcript.
        """
        
        response = llm_model.generate_content([audio_file, transcription_prompt])
        raw_text = response.text.strip()
        
        # Clean markdown if present
        clean_json = raw_text.replace('```json', '').replace('```', '').strip()
        # Find start and end of array
        s_idx = clean_json.find('[')
        e_idx = clean_json.rfind(']')
        
        if s_idx != -1 and e_idx != -1:
            words_data = json.loads(clean_json[s_idx:e_idx+1])
        else:
            print("Gagal mengekstrak kata dari AI, menggunakan fallback transkrip kosong")
            words_data = []

        # Clean up Gemini file
        genai.delete_file(audio_file.name)

        tasks[job_id]["status"] = "prepared"
        tasks[job_id]["words"] = words_data
        print("Selesai! Menunggu user mengedit teks...")

    except Exception as e:
        print("=== ERROR FATAL DI FASE PREPARE ===")
        traceback.print_exc()
        print("===================================")
        tasks[job_id]["status"] = "failed"
        tasks[job_id]["error"] = str(e)

@app.route('/api/prepare', methods=['POST'])
def prepare_clip():
    data = request.json
    if not data:
        return jsonify({"error": "Request body is required"}), 400
    
    video_url = data.get('url')
    start_time = data.get('start')
    end_time = data.get('end')
    resolution = data.get('resolution', '720')
    video_title = data.get('video_title', 'EasyClipper_clip')

    if not video_url or not validate_url(video_url):
        return jsonify({"error": "A valid video URL is required"}), 400
    if start_time is None or end_time is None:
        return jsonify({"error": "Start and end times are required"}), 400
    if float(end_time) <= float(start_time):
        return jsonify({"error": "End time must be greater than start time"}), 400
    if float(end_time) - float(start_time) > 600:
        return jsonify({"error": "Maximum clip duration is 10 minutes"}), 400

    job_id = uuid.uuid4().hex[:8]
    tasks[job_id] = {"status": "processing_ai", "video_title": video_title}
    threading.Thread(target=prepare_video_task, args=(job_id, video_url, start_time, end_time, resolution)).start()
    return jsonify({"job_id": job_id})


# =====================================================================
# 3. FASE 2: RENDER VIDEO FINAL BERDASARKAN HASIL EDITAN
# =====================================================================
def generate_ass_from_words(words_data, ass_path):
    ass_header = """[Script Info]
ScriptType: v4.00+
PlayResX: 720
PlayResY: 1280

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: OpusStyle,Arial,48,&H0000FFFF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,3,1,2,10,10,150,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    def format_time_ass(seconds):
        h = int(seconds // 3600); m = int((seconds % 3600) // 60); s = int(seconds % 60); cs = int(round((seconds - int(seconds)) * 100))
        if cs == 100: s += 1; cs = 0
        return f"{h}:{m:02d}:{s:02d}.{cs:02d}"

    events = []
    line_words = []
    # Gabungkan maksimal 5 kata per baris agar rapi di TikTok
    for i, w in enumerate(words_data):
        line_words.append(w)
        if len(line_words) >= 5 or i == len(words_data) - 1:
            start_time = format_time_ass(line_words[0]['start'])
            end_time = format_time_ass(line_words[-1]['end'])
            text_line = ""
            for lw in line_words:
                dur_cs = int((lw['end'] - lw['start']) * 100)
                text_line += f"{{\\k{dur_cs}}}{lw['word']} "
            events.append(f"Dialogue: 0,{start_time},{end_time},OpusStyle,,0,0,0,,{text_line.strip()}")
            line_words = []

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass_header)
        for e in events: f.write(e + "\n")

def render_video_task(job_id, aspect_ratio, words_data):
    try:
        raw_path = os.path.join(OUTPUT_DIR, f"raw_{job_id}.mp4")
        output_path = os.path.join(OUTPUT_DIR, f"clip_{job_id}.mp4")
        ass_path = os.path.join(OUTPUT_DIR, f"clip_{job_id}.ass")

        # Buat file Subtitle .ass
        generate_ass_from_words(words_data, ass_path)
        safe_ass_path = ass_path.replace('\\', '/')
        subtitle_filter = f"ass='{safe_ass_path}'"

        # Tentukan perintah render berdasarkan format
        if aspect_ratio == '9:16_STACK' or aspect_ratio == '9:16_PODCAST':
            if aspect_ratio == '9:16_STACK':
                base_filter = get_gaming_stack_filter(raw_path)
            else:
                base_filter = get_podcast_stack_filter(raw_path)
            
            # Jika AI berhasil menumpuk video (menghasilkan output [stacked])
            if "[stacked]" in base_filter:
                # Susunan FFmpeg yang benar: Lanjutkan [stacked] ke subtitle filter
                final_filter = f"{base_filter}; [stacked]{subtitle_filter}[output]"
                command = ['ffmpeg', '-i', raw_path, '-filter_complex', final_filter, '-map', '[output]', '-map', '0:a', '-c:v', 'libx264', '-c:a', 'aac', '-y', output_path]
            else:
                # Fallback: Jika wajah kurang dari 2, balik pakai -vf biasa
                final_filter = f"{base_filter},{subtitle_filter}"
                command = ['ffmpeg', '-i', raw_path, '-vf', final_filter, '-c:v', 'libx264', '-c:a', 'aac', '-y', output_path]
        
        elif aspect_ratio == '9:16':
            base_filter = get_smart_crop_filter(raw_path)
            final_filter = f"{base_filter},{subtitle_filter}"
            command = ['ffmpeg', '-i', raw_path, '-vf', final_filter, '-c:v', 'libx264', '-c:a', 'aac', '-y', output_path]
        
        else: # 16:9 Landscape
            command = ['ffmpeg', '-i', raw_path, '-vf', subtitle_filter, '-c:v', 'libx264', '-c:a', 'aac', '-y', output_path]

        print(f"Menjalankan FFmpeg: {' '.join(command)}")
        # Tangkap output error spesifik dari FFmpeg jika gagal
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        # Pembersihan
        if os.path.exists(raw_path): os.remove(raw_path)
        if os.path.exists(ass_path): os.remove(ass_path)

        tasks[job_id]["status"] = "completed"
        tasks[job_id]["file_path"] = output_path
        
    except subprocess.CalledProcessError as e:
        tasks[job_id]["status"] = "failed"
        # Extract error asli dari FFmpeg biar gampang di-debug
        tasks[job_id]["error"] = f"FFmpeg CRASH: {e.stderr.decode('utf-8')}"
    except Exception as e:
        tasks[job_id]["status"] = "failed"
        tasks[job_id]["error"] = str(e)

@app.route('/api/render', methods=['POST'])
def render_clip():
    data = request.json
    if not data:
        return jsonify({"error": "Request body is required"}), 400
    
    job_id = data.get('job_id')
    if not job_id or job_id not in tasks:
        return jsonify({"error": "Invalid or missing job_id"}), 400

    aspect_ratio = data.get('aspect_ratio', '9:16')
    if aspect_ratio not in ('9:16', '9:16_STACK', '9:16_PODCAST', '16:9'):
        return jsonify({"error": "Invalid aspect ratio"}), 400
    
    words_data = data.get('words', [])

    tasks[job_id]["status"] = "rendering"
    threading.Thread(target=render_video_task, args=(job_id, aspect_ratio, words_data)).start()
    return jsonify({"message": "Rendering started"})


# =====================================================================
# 4. STATUS & DOWNLOAD API
# =====================================================================
@app.route('/api/clip', methods=['POST'])
def direct_clip():
    data = request.json
    if not data:
        return jsonify({"error": "Request body is required"}), 400

    video_url = data.get('url')
    start_time = data.get('start')
    end_time = data.get('end')

    if not video_url or not validate_url(video_url):
        return jsonify({"error": "A valid video URL is required"}), 400
    if start_time is None or end_time is None:
        return jsonify({"error": "Start and end times are required"}), 400
    if float(end_time) <= float(start_time):
        return jsonify({"error": "End time must be greater than start time"}), 400
    if float(end_time) - float(start_time) > 600:
        return jsonify({"error": "Maximum clip duration is 10 minutes"}), 400

    job_id = uuid.uuid4().hex[:8]
    raw_path = os.path.join(OUTPUT_DIR, f"clip_{job_id}.mp4")

    try:
        format_query = 'best[ext=mp4][acodec!=none][vcodec!=none]/best[acodec!=none][vcodec!=none]/best'
        ydl_opts = {
            'format': format_query,
            'outtmpl': raw_path,
            'source_address': '0.0.0.0',
            'socket_timeout': 60,
            'retries': 3,
            'download_ranges': yt_dlp.utils.download_range_func(None, [(float(start_time), float(end_time))]),
            'force_keyframes_at_cuts': True,
        }

        print(f"Downloading clip for direct API: {start_time} to {end_time}...")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])

        if not os.path.exists(raw_path):
            return jsonify({"error": "Failed to download video segment."}), 500

        return send_file(raw_path, as_attachment=True, download_name=f"clip_{job_id}.mp4")

    except Exception as e:
        print("Error in /api/clip:")
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/status/<job_id>', methods=['GET'])
def check_status(job_id):
    task = tasks.get(job_id)
    if not task: return jsonify({"error": "Job ID tidak ditemukan"}), 404
    return jsonify(task)

@app.route('/api/download/<job_id>', methods=['GET'])
def download_clip(job_id):
    task = tasks.get(job_id)
    if task and task.get("status") == "completed":
        safe_title = task.get('video_title', 'EasyClipper_clip')
        download_name = f"{safe_title[:80]}_clip.mp4"
        return send_file(task["file_path"], as_attachment=True, download_name=download_name)
    return jsonify({"error": "File belum siap"}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)