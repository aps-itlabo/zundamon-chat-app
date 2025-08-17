from flask import Flask, request, jsonify
import requests
import base64
import threading
from queue import Queue
from datetime import datetime
import json
import re
import time
import os
from dotenv import load_dotenv

# .envファイルから環境変数を読み込む
load_dotenv()

app = Flask(__name__)

# --- 設定値 ---
# 環境変数からAPIキーを読み込む
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
VOICEVOX_URL = "http://localhost:50021"
# --- 設定値ここまで ---

def generate_voice_worker_thread(zundamon_text, speaker_id, result_queue):
    """VOICEVOXの音声生成を別スレッドで行うワーカー関数なのだ"""
    try:
        if not zundamon_text:
            result_queue.put({"audio": None})
            return

        # VOICEVOXへの接続タイムアウトを設定 (例: 5秒)
        timeout = 5.0

        audio_query_url = f'{VOICEVOX_URL}/audio_query'
        audio_query_params = {
            "text": zundamon_text,
            "speaker": speaker_id
        }
        audio_query_response = requests.post(audio_query_url, params=audio_query_params, timeout=timeout)
        audio_query_response.raise_for_status()

        synthesis_url = f'{VOICEVOX_URL}/synthesis'
        synthesis_params = {
            "speaker": speaker_id
        }
        synthesis_response = requests.post(
            synthesis_url,
            params=synthesis_params,
            json=audio_query_response.json(),
            timeout=timeout
        )
        synthesis_response.raise_for_status()

        audio_data = base64.b64encode(synthesis_response.content).decode('utf-8')
        result_queue.put({"audio": audio_data})

    except requests.exceptions.RequestException as e:
        # VOICEVOXへの接続失敗など
        print(f"音声生成ワーカーで通信エラーが発生したのだ: {e}")
        result_queue.put({"error": "ごめんなさい、うまく声が出せないのだ…VOICEVOXが起動しているか確認してほしいのだ。"})
    except Exception as e:
        print(f"音声生成ワーカーで予期せぬエラーが発生したのだ: {e}")
        result_queue.put({"error": "ごめんなさい、声の調子がおかしいのだ…"})


@app.route('/')
def index():
    return open('index.html', encoding='utf-8').read()

@app.route('/chat', methods=['POST'])
def chat():
    if not GEMINI_API_KEY:
        return jsonify({"error": "APIキーが設定されていないのだ！サーバー管理者に連絡してほしいのだ。"}), 500

    user_message = request.json.get('message')
    speaker_id = request.json.get('speaker_id', 3) # デフォルトはノーマルずんだもん
    if not user_message:
        return jsonify({"error": "メッセージが見つからないのだ！"}), 400

    try:
        prompt = f"""
        ずんだもんとして、以下のユーザーのメッセージに返答してください。語尾は「なのだ」を使って、元気で明るい口調で話してください。
        ユーザー: {user_message}
        """

        text_payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.7, "topP": 0.9}
        }

        text_url = f'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={GEMINI_API_KEY}'

        # Gemini APIへのリトライ処理
        max_retries = 3
        backoff_factor = 2
        text_response = None
        for i in range(max_retries):
            try:
                response = requests.post(text_url, json=text_payload, timeout=15.0)
                response.raise_for_status()
                text_response = response
                break
            except requests.exceptions.HTTPError as e:
                if e.response.status_code == 429 and i < max_retries - 1:
                    wait_time = backoff_factor ** i
                    print(f"429エラー。{wait_time}秒待ってから再試行するのだ。")
                    time.sleep(wait_time)
                else:
                    raise
        if not text_response:
             raise requests.exceptions.RequestException("APIへのリクエストが最大再試行回数を超えたのだ。")


        gemini_response = text_response.json()
        zundamon_text = gemini_response['candidates'][0]['content']['parts'][0]['text']

        # 音声生成を別スレッドで実行
        result_queue = Queue()
        voice_thread = threading.Thread(target=generate_voice_worker_thread, args=(zundamon_text, speaker_id, result_queue))
        voice_thread.start()

        # スレッドからの結果を待つ
        voice_result = result_queue.get()
        voice_thread.join()

        response_data = {"text": zundamon_text}
        response_data.update(voice_result) # {"audio": data} or {"error": message} を結合

        return jsonify(response_data)

    except requests.exceptions.RequestException as e:
        print(f"APIへのリクエストでエラーが発生したのだ: {e}")
        return jsonify({"error": "AIとの通信に失敗したのだ..."}), 500
    except (KeyError, IndexError) as e:
        print(f"APIレスポンスの解析に失敗したのだ: {e}")
        return jsonify({"error": "AIからの返事がうまく理解できなかったのだ..."}), 500
    except Exception as e:
        print(f"予期せぬエラーが発生したのだ: {e}")
        return jsonify({"error": "ごめんなさい、何かうまくいかなかったのだ..."}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)