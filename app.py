from flask import Flask, request, jsonify, render_template
import requests
import json

app = Flask(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "gemma3:4b"


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/suggest", methods=["POST"])
def suggest():
    data = request.get_json()
    city = data.get("city", "").strip()

    if not city:
        return jsonify({"error": "Please enter a city name."}), 400

    # Refined prompt — ensures only places are listed
    prompt = (
        f"List exactly 5 must-visit tourist attractions, landmarks, or unique local spots in {city}. "
        f"Only include the place names and one-sentence descriptions. "
        f"Do not ask questions or request additional information. "
        f"Output should be a clean numbered list of real places."
    )

    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": MODEL_NAME, "prompt": prompt, "stream": True},
            stream=True,
            timeout=120,
        )

        result_text = ""
        for line in response.iter_lines():
            if not line:
                continue
            try:
                data = json.loads(line.decode("utf-8"))
                if "response" in data:
                    result_text += data["response"]
            except json.JSONDecodeError:
                continue

        if not result_text.strip():
            return jsonify({"error": "No response from model."}), 500

        # Clean up any extra characters
        result_text = result_text.replace("*", "").strip()

        return jsonify({"suggestions": result_text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
